"""Four-layer pure-phase treatment of the coupled phase-router design.

The persistent residual is ``S1^256``. Real tensors occur only as transient
coordinates used to evaluate phase observations, routing, and tangent writes.

Author: Carter Schonwald
Architecture: ``pure_phase_coupled_lm.v0``
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple, cast

import torch
from torch import Tensor, nn

from .byte_language_model import ByteLanguageModel
from .coupled_language_model import LEDGER_VALUES_PER_HEAD, CoupledConfig, TypedSwiGLU
from .geometry import (
    DecoderLogits,
    HybridResidual,
    InputBankLayout,
    Phase,
    ResidualLayout,
    Scalar,
    observe_phase,
    retract_phase,
)
from .phase_scalar_hybrid import (
    InitializationFlavor,
    MixedPhaseScalarDecoder,
    PhaseInputEmbedding,
)

ARCHITECTURE_KEY = "pure_phase_coupled_lm.v0"
ARCHITECTURE_SCHEMA_VERSION = 1


class TokenPhaseEncoding(str, Enum):
    MAXIMIN = "maximin"
    COPRIME_RESIDUES = "coprime_residues"


@dataclass(frozen=True)
class PurePhaseConfig(CoupledConfig):
    steps: int = 10_000
    batch_size: int = 32
    sequence_length: int = 256
    layers: int = 4
    model_width: int = 256
    heads: int = 8
    warmup_steps: int = 500
    eval_batches: int = 16
    phase_hidden_dimensions: int = 576
    scalar_hidden_dimensions: int = 0
    initialization: str = InitializationFlavor.WILD.value
    token_encoding: str = TokenPhaseEncoding.MAXIMIN.value
    token_input_dimensions: int = 8


def coprime_residue_byte_codebook() -> Tensor:
    """Inject bytes into eight phase circles using pairwise-coprime orders."""
    moduli = torch.tensor((5, 7, 11, 13, 17, 19, 23, 29), dtype=torch.float32)
    byte = torch.arange(256, dtype=torch.float32)[:, None]
    angles = math.tau * torch.remainder(byte, moduli[None, :]) / moduli[None, :]
    return retract_phase(Phase(angles)).radians


class PurePhaseAttentionTelemetry(NamedTuple):
    entropy: Tensor
    interference_ledger: Tensor


class PurePhaseAttentionResult(NamedTuple):
    increment: Tensor
    telemetry: PurePhaseAttentionTelemetry


class PurePhaseAttention(nn.Module):
    """The current phase router with no persistent scalar input or output."""

    def __init__(
        self,
        phase_dimensions: int,
        heads: int,
        *,
        max_phase_step: float,
    ) -> None:
        super().__init__()
        if phase_dimensions < 1 or phase_dimensions % heads:
            raise ValueError("phase dimensions must divide positive head count")
        self.phase_dimensions = phase_dimensions
        self.heads = heads
        self.head_dimensions = phase_dimensions // heads
        self.max_phase_step = max_phase_step
        observation_dimensions = 2 * phase_dimensions
        self.qkv_turn = nn.Linear(observation_dimensions, 3 * phase_dimensions)
        self.oriented_real_value = nn.Linear(
            observation_dimensions, phase_dimensions, bias=False
        )
        self.output = nn.Linear(2 * phase_dimensions, phase_dimensions, bias=False)

    def _heads(self, values: Tensor) -> Tensor:
        batch, length, _ = values.shape
        return values.view(batch, length, self.heads, self.head_dimensions).transpose(
            1, 2
        )

    @staticmethod
    def _weights(scores: Tensor) -> Tensor:
        query_length = scores.shape[-2]
        key_length = scores.shape[-1]
        mask = torch.ones(
            query_length, key_length, dtype=torch.bool, device=scores.device
        ).tril()
        return torch.softmax(scores.masked_fill(~mask, float("-inf")).float(), dim=-1)

    def forward(self, phase: Phase) -> PurePhaseAttentionResult:
        observation = observe_phase(phase)
        features = observation.features()
        q_turn, k_turn, v_turn = self.qkv_turn(features).chunk(3, dim=-1)
        base = phase.radians.float()
        query = base + math.pi * torch.tanh(q_turn.float())
        key = base + math.pi * torch.tanh(k_turn.float())
        value = base + math.pi * torch.tanh(v_turn.float())

        query_cosine = self._heads(torch.cos(query))
        query_sine = self._heads(torch.sin(query))
        key_cosine = self._heads(torch.cos(key))
        key_sine = self._heads(torch.sin(key))
        value_cosine = self._heads(torch.cos(value))
        value_sine = self._heads(torch.sin(value))
        payload = self._heads(self.oriented_real_value(features))
        scores = (
            torch.matmul(query_cosine, key_cosine.transpose(-2, -1))
            + torch.matmul(query_sine, key_sine.transpose(-2, -1))
        ) / math.sqrt(self.head_dimensions)
        weights = self._weights(scores)
        attended_real = torch.matmul(weights, payload * value_cosine)
        attended_imaginary = torch.matmul(weights, payload * value_sine)
        parallel = query_cosine * attended_real + query_sine * attended_imaginary
        transverse = query_cosine * attended_imaginary - query_sine * attended_real

        batch, _, length, _ = parallel.shape

        def join(values: Tensor) -> Tensor:
            return values.transpose(1, 2).reshape(batch, length, self.phase_dimensions)

        source = torch.cat((join(parallel), join(transverse)), dim=-1)
        increment = self.max_phase_step * torch.tanh(self.output(source).float())

        payload_mass = torch.matmul(weights, payload.abs()).mean(dim=-1)
        magnitude_floor = 1.0e-6
        resultant = (
            torch.sqrt(
                attended_real.float().square()
                + attended_imaginary.float().square()
                + magnitude_floor**2
            )
            - magnitude_floor
        ).mean(dim=-1)
        canceled_mass = (payload_mass - resultant).clamp_min(0.0)
        coherence = resultant / payload_mass.clamp_min(1.0e-6)
        entropy = -(weights * torch.log(weights.clamp_min(1.0e-9))).sum(dim=-1)
        valid_keys = torch.arange(
            1, scores.shape[-2] + 1, device=scores.device, dtype=torch.float32
        )
        masked_scores = scores.masked_fill(
            ~torch.ones_like(scores, dtype=torch.bool).tril(), float("-inf")
        )
        log_mean_exp = torch.logsumexp(masked_scores.float(), dim=-1)
        log_mean_exp = log_mean_exp - torch.log(valid_keys)[None, None, :]
        ledger = torch.stack(
            (payload_mass, resultant, canceled_mass, coherence, entropy, log_mean_exp),
            dim=-1,
        ).transpose(1, 2)
        return PurePhaseAttentionResult(
            increment,
            PurePhaseAttentionTelemetry(entropy.mean(), ledger),
        )


class PurePhaseBlock(nn.Module):
    def __init__(self, config: PurePhaseConfig) -> None:
        super().__init__()
        phase_dimensions = config.model_width
        self.attention = PurePhaseAttention(
            phase_dimensions,
            config.heads,
            max_phase_step=config.phase_attention_max_step,
        )
        features = 2 * phase_dimensions + config.heads * LEDGER_VALUES_PER_HEAD
        self.mlp = TypedSwiGLU(
            features, config.phase_hidden_dimensions, phase_dimensions
        )
        self.max_mlp_step = config.phase_mlp_max_step

    def forward(self, phase: Phase) -> Phase:
        attended = self.attention(phase)
        phase = retract_phase(Phase(phase.radians + attended.increment))
        observation = observe_phase(phase)
        ledger = attended.telemetry.interference_ledger.flatten(start_dim=-2)
        features = torch.cat((observation.sine, observation.cosine, ledger), dim=-1)
        increment = self.max_mlp_step * torch.tanh(self.mlp(features).float())
        return retract_phase(Phase(phase.radians + increment))


class PurePhaseDecoder(MixedPhaseScalarDecoder):
    """Phase prototypes only; subclassing preserves parameter classification."""

    def __init__(
        self, config: PurePhaseConfig, layout: ResidualLayout, token_codebook: Tensor
    ) -> None:
        nn.Module.__init__(self)
        if config.initialization == InitializationFlavor.BASELINE.value:
            prototypes = torch.zeros(256, layout.phase_dimensions)
            prototypes[:, layout.banks.token_slice] = token_codebook
        elif config.initialization == InitializationFlavor.WILD.value:
            prototypes = torch.empty(256, layout.phase_dimensions).uniform_(
                -math.pi, math.pi
            )
        else:
            raise ValueError(f"unknown initialization {config.initialization!r}")
        self.phase_prototypes = nn.Parameter(prototypes.float())
        self.phase_logit_scale = nn.Parameter(torch.tensor(0.01, dtype=torch.float32))
        self.phase_dimensions = layout.phase_dimensions

    def forward(self, state: HybridResidual) -> DecoderLogits:
        observation = observe_phase(state.phase)
        prototype_cosine = torch.cos(self.phase_prototypes.float())
        prototype_sine = torch.sin(self.phase_prototypes.float())
        phase_logits = (
            self.phase_logit_scale
            * (
                torch.matmul(observation.cosine, prototype_cosine.T)
                + torch.matmul(observation.sine, prototype_sine.T)
            )
            / math.sqrt(self.phase_dimensions)
        )
        scalar_logits = torch.zeros_like(phase_logits)
        return DecoderLogits(phase_logits, phase_logits, scalar_logits)


class PurePhaseByteLanguageModel(ByteLanguageModel):
    def __init__(self, config: PurePhaseConfig, document_count: int) -> None:
        super().__init__()
        self.config = config
        banks = InputBankLayout(config.token_input_dimensions, 24, 24, 8)
        self.layout = ResidualLayout(config.model_width, 0, banks)
        if banks.phase_dimensions > config.model_width:
            raise ValueError("pure-phase input banks exceed the hidden residual")
        self.latent_phase_dimensions = config.model_width - banks.phase_dimensions
        encoding = TokenPhaseEncoding(config.token_encoding)
        supplied_codebook = (
            coprime_residue_byte_codebook()
            if encoding is TokenPhaseEncoding.COPRIME_RESIDUES
            else None
        )
        self.input_embedding = PhaseInputEmbedding(
            config,
            self.layout,
            document_count,
            token_codebook=supplied_codebook,
        )
        self.blocks = nn.ModuleList(PurePhaseBlock(config) for _ in range(config.layers))
        self.decoder = PurePhaseDecoder(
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
            raise ValueError(f"unknown initialization {self.config.initialization!r}")
        bias = cast(nn.Parameter | None, module.bias)
        if bias is not None:
            nn.init.zeros_(bias)

    def forward(self, tokens: Tensor, position: Tensor, document: Tensor) -> DecoderLogits:
        phase = self.input_embedding(tokens, position, document).phase
        if self.latent_phase_dimensions:
            latent = torch.zeros(
                (*tokens.shape, self.latent_phase_dimensions),
                device=tokens.device,
                dtype=phase.radians.dtype,
            )
            phase = Phase(torch.cat((phase.radians, latent), dim=-1))
        for module in self.blocks:
            block = cast(PurePhaseBlock, module)
            phase = block(phase)
        empty_scalar = Scalar(
            torch.empty((*tokens.shape, 0), device=tokens.device, dtype=torch.float32)
        )
        return self.decoder(HybridResidual(phase, empty_scalar))

    @torch.no_grad()
    def retract_phase_parameters_(self) -> None:
        self.decoder.retract_parameters_()
