"""The complete coupled phase/scalar byte language model.

Persistent state is ``S1^256 x R^128``.  Every block uses two native routers,
four typed cross-writes, a retained interference ledger, and two independent
SwiGLU maps over the same observable state.  Phase writes are bounded tangent
increments; scalar writes are ordinary additive increments.

Author: Carter Schonwald
Architecture: ``coupled_phase_scalar_lm.v0``
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .byte_language_model import ByteLanguageModel
from .coupled_attention import (
    AttentionPathTreatment,
    CoupledPhaseScalarAttention,
)
from .geometry import (
    DecoderLogits,
    HybridIncrement,
    HybridResidual,
    PhaseIncrement,
    Scalar,
    ScalarIncrement,
    apply_hybrid_increment,
    derive_layout,
    observe_phase,
)
from .phase_scalar_hybrid import (
    Config,
    InitializationFlavor,
    MixedPhaseScalarDecoder,
    PhaseInputEmbedding,
)

ARCHITECTURE_KEY = "coupled_phase_scalar_lm.v0"
ARCHITECTURE_SCHEMA_VERSION = 2
LEDGER_VALUES_PER_HEAD = 6


@dataclass(frozen=True)
class CoupledConfig(Config):
    """Serious first configuration, with exactly two phase lanes per real lane."""

    steps: int = 100
    batch_size: int = 8
    sequence_length: int = 256
    layers: int = 16
    model_width: int = 384
    heads: int = 8
    warmup_steps: int = 20
    eval_interval: int = 25
    eval_batches: int = 8
    checkpoint_interval: int = 100
    timing_warmup_updates: int = 1
    intermediates_per_doubling: int = 3
    phase_hidden_dimensions: int = 576
    scalar_hidden_dimensions: int = 288


class CoupledBlockTelemetry(NamedTuple):
    phase_attention_entropy: Tensor
    real_attention_entropy: Tensor


class TypedSwiGLU(nn.Module):
    """One Euclidean computation whose target geometry is explicit at the edge."""

    def __init__(
        self,
        input_dimensions: int,
        hidden_dimensions: int,
        output_dimensions: int,
    ) -> None:
        super().__init__()
        self.gate_value = nn.Linear(input_dimensions, 2 * hidden_dimensions)
        self.output = nn.Linear(hidden_dimensions, output_dimensions, bias=False)

    def forward(self, features: Tensor) -> Tensor:
        gate, value = self.gate_value(features).chunk(2, dim=-1)
        return self.output(F.silu(gate) * value)


class CoupledPhaseScalarBlock(nn.Module):
    """Attention, then dual nonlinear writes from one shared observation."""

    def __init__(self, config: CoupledConfig) -> None:
        super().__init__()
        layout = derive_layout(config)
        phase_dimensions = layout.phase_dimensions
        scalar_dimensions = layout.scalar_dimensions
        ledger_dimensions = config.heads * LEDGER_VALUES_PER_HEAD
        observation_dimensions = (
            2 * phase_dimensions + scalar_dimensions + ledger_dimensions
        )
        self.attention = CoupledPhaseScalarAttention(
            phase_dimensions,
            scalar_dimensions,
            config.heads,
            max_phase_step=config.phase_attention_max_step,
        )
        self.scalar_observation_norm = nn.RMSNorm(scalar_dimensions)
        self.phase_mlp = TypedSwiGLU(
            observation_dimensions,
            config.phase_hidden_dimensions,
            phase_dimensions,
        )
        self.scalar_mlp = TypedSwiGLU(
            observation_dimensions,
            config.scalar_hidden_dimensions,
            scalar_dimensions,
        )
        self.phase_mlp_max_step = config.phase_mlp_max_step

    def forward(
        self, state: HybridResidual
    ) -> tuple[HybridResidual, CoupledBlockTelemetry]:
        attended = self.attention(state)
        state = apply_hybrid_increment(state, attended.increment)

        phase = observe_phase(state.phase)
        normalized_scalar = self.scalar_observation_norm(state.scalar.values)
        ledger = attended.telemetry.interference_ledger.flatten(start_dim=-2)
        features = torch.cat(
            (phase.sine, phase.cosine, normalized_scalar, ledger), dim=-1
        )
        phase_increment = self.phase_mlp_max_step * torch.tanh(
            self.phase_mlp(features).float()
        )
        scalar_increment = self.scalar_mlp(features)
        state = apply_hybrid_increment(
            state,
            HybridIncrement(
                PhaseIncrement(phase_increment),
                ScalarIncrement(scalar_increment),
            ),
        )
        telemetry = CoupledBlockTelemetry(
            attended.telemetry.phase_attention_entropy,
            attended.telemetry.real_attention_entropy,
        )
        return state, telemetry


class CoupledPhaseScalarByteLanguageModel(ByteLanguageModel):
    """Fixed phase input, coupled blocks, and mixed phase/scalar decoder."""

    def __init__(self, config: CoupledConfig, document_count: int) -> None:
        super().__init__()
        self.config = config
        self.layout = derive_layout(config)
        if self.layout.phase_dimensions != 2 * self.layout.scalar_dimensions:
            raise ValueError("coupled v0 requires exactly two phase lanes per scalar lane")
        self.input_embedding = PhaseInputEmbedding(config, self.layout, document_count)
        self.blocks = nn.ModuleList(
            CoupledPhaseScalarBlock(config) for _ in range(config.layers)
        )
        self.final_scalar_norm = nn.RMSNorm(self.layout.scalar_dimensions)
        self.decoder = MixedPhaseScalarDecoder(
            config, self.layout, self.input_embedding.token_codebook
        )
        self.apply(self._initialize_euclidean)

    def _initialize_euclidean(self, module: nn.Module) -> None:
        if not isinstance(module, nn.Linear):
            return
        if self.config.initialization == InitializationFlavor.BASELINE.value:
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif self.config.initialization == InitializationFlavor.WILD.value:
            nn.init.xavier_normal_(module.weight, gain=math.sqrt(2.0))
        else:
            raise ValueError(
                f"unknown initialization flavor {self.config.initialization!r}"
            )
        bias = cast(nn.Parameter | None, module.bias)
        if bias is not None:
            nn.init.zeros_(bias)

    def embed(
        self, tokens: Tensor, position: Tensor, document: Tensor
    ) -> HybridResidual:
        return self.input_embedding(tokens, position, document)

    def set_attention_path_treatment(
        self, treatment: AttentionPathTreatment
    ) -> None:
        """Apply one inference lesion uniformly without changing checkpoint state."""
        self.set_attention_path_schedule((treatment,) * len(self.blocks))

    def set_attention_path_schedule(
        self, treatments: Sequence[AttentionPathTreatment]
    ) -> None:
        """Apply one explicitly-sized inference treatment per block."""
        if len(treatments) != len(self.blocks):
            raise ValueError("attention treatment count must equal block count")
        for index, module in enumerate(self.blocks):
            block = cast(CoupledPhaseScalarBlock, module)
            block.attention.path_treatment = treatments[index]

    def forward(
        self, tokens: Tensor, position: Tensor, document: Tensor
    ) -> DecoderLogits:
        state = self.embed(tokens, position, document)
        for block in self.blocks:
            state, _ = block(state)
        state = HybridResidual(
            state.phase,
            Scalar(self.final_scalar_norm(state.scalar.values)),
        )
        return self.decoder(state)

    @torch.no_grad()
    def retract_phase_parameters_(self) -> None:
        self.decoder.retract_parameters_()
