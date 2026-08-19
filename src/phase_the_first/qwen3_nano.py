"""Parameter-matched Qwen3-nano models with explicit input parameterizations.

The Transformer backbone is intentionally identical between variants.  Only the
map from byte/document coordinates into the real residual stream changes:

* ``vanilla`` uses an ordinary learned byte embedding table.
* ``phase`` uses four explicitly named angle banks, lifts them through
  ``(cos(theta), sin(theta))``, and learns only the token-identity angles and a
  scalar input gain.

Author: Carter Schonwald
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .geometry import (
    FlagPhase,
    InputPhaseBanks,
    Phase,
    ProvenancePhase,
    SequencePhase,
    TokenIdentityPhase,
    retract_phase,
)
from .packing import (
    centered_modular_arc,
    centered_radix_document_codebook,
    gauge_hemisphere_maximin_codebook,
    minimum_off_diagonal_distance,
    tensor_content_hash,
)

ARCHITECTURE_KEY = "qwen3_nano.embedding_ablation.v0"
ARCHITECTURE_SCHEMA_VERSION = 1
BYTE_VOCABULARY_SIZE = 256


class EmbeddingFlavor(str, Enum):
    VANILLA = "vanilla"
    PHASE = "phase"


@dataclass(frozen=True)
class PhaseBankDimensions:
    token_identity: int = 96
    sequence: int = 12
    provenance: int = 12
    flags: int = 8

    @property
    def total(self) -> int:
        return self.token_identity + self.sequence + self.provenance + self.flags


@dataclass(frozen=True)
class Config:
    seed: int = 20260805
    layers: int = 8
    model_width: int = 256
    query_heads: int = 8
    key_value_heads: int = 2
    vanilla_intermediate_size: int = 832
    phase_intermediate_size: int = 840
    rope_theta: float = 1_000_000.0
    rms_norm_epsilon: float = 1.0e-6
    embedding_flavor: str = EmbeddingFlavor.VANILLA.value
    packing_candidate_factor: int = 4
    packing_hemisphere_margin: float = 0.01
    coordinate_arc_width: float = 0.5 * math.pi

    @property
    def head_dimension(self) -> int:
        if self.model_width % self.query_heads:
            raise ValueError("model width must divide evenly across query heads")
        return self.model_width // self.query_heads

    @property
    def intermediate_size(self) -> int:
        if self.embedding_flavor == EmbeddingFlavor.VANILLA.value:
            return self.vanilla_intermediate_size
        if self.embedding_flavor == EmbeddingFlavor.PHASE.value:
            return self.phase_intermediate_size
        raise ValueError(f"unknown embedding flavor {self.embedding_flavor!r}")

    def validate(self) -> None:
        if self.query_heads % self.key_value_heads:
            raise ValueError("query heads must be a multiple of key/value heads")
        if self.head_dimension % 2:
            raise ValueError("RoPE requires an even head dimension")
        if self.embedding_flavor == EmbeddingFlavor.PHASE.value:
            banks = PhaseBankDimensions()
            if 2 * banks.total != self.model_width:
                raise ValueError("phase sine/cosine lift must equal model width")


class LanguageModelLogits(NamedTuple):
    total: Tensor


class VanillaByteEmbedding(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.table = nn.Embedding(BYTE_VOCABULARY_SIZE, width)

    def forward(self, tokens: Tensor, position: Tensor, document: Tensor) -> Tensor:
        del position, document
        return self.table(tokens)


class TypedPhaseByteEmbedding(nn.Module):
    """A typed 128-torus input lifted without mixing its coordinate banks."""

    token_angles: nn.Parameter
    document_codebook: Tensor
    sequence_periods: Tensor
    provenance_periods: Tensor

    def __init__(self, config: Config, document_count: int) -> None:
        super().__init__()
        self.config = config
        self.dimensions = PhaseBankDimensions()
        token_angles = gauge_hemisphere_maximin_codebook(
            BYTE_VOCABULARY_SIZE,
            self.dimensions.token_identity,
            config.seed + 101,
            config.packing_candidate_factor,
            config.packing_hemisphere_margin,
        )
        self.token_angles = nn.Parameter(token_angles)
        self.initial_codebook_hash = tensor_content_hash(token_angles)
        self.initial_minimum_chordal_distance = minimum_off_diagonal_distance(
            token_angles
        )

        document_dimensions = max(1, self.dimensions.provenance // 2)
        self.provenance_document_dimensions = document_dimensions
        self.provenance_position_dimensions = (
            self.dimensions.provenance - document_dimensions
        )
        document_codebook = centered_radix_document_codebook(
            document_count,
            document_dimensions,
            config.coordinate_arc_width,
        )
        self.register_buffer("document_codebook", document_codebook)

        sequence_clocks = torch.tensor((16.0, 64.0, 256.0, 1024.0))
        self.register_buffer(
            "sequence_periods",
            sequence_clocks[
                torch.arange(self.dimensions.sequence) % sequence_clocks.numel()
            ],
        )
        provenance_clocks = torch.tensor((127.0, 1021.0, 8191.0, 65521.0))
        self.register_buffer(
            "provenance_periods",
            provenance_clocks[
                torch.arange(self.provenance_position_dimensions)
                % provenance_clocks.numel()
            ],
        )
        self.input_gain = nn.Parameter(torch.tensor(0.02 * math.sqrt(2.0)))

    def token_bank(self, tokens: Tensor) -> TokenIdentityPhase:
        return TokenIdentityPhase(Phase(self.token_angles[tokens]))

    def sequence_bank(self, tokens: Tensor) -> SequencePhase:
        relative = torch.arange(
            tokens.shape[1], device=tokens.device, dtype=torch.float32
        )
        angles = centered_modular_arc(
            relative, self.sequence_periods, self.config.coordinate_arc_width
        )
        return SequencePhase(Phase(angles[None].expand(tokens.shape[0], -1, -1)))

    def provenance_bank(self, position: Tensor, document: Tensor) -> ProvenancePhase:
        document_angles = self.document_codebook[document][:, None, :].expand(
            -1, position.shape[1], -1
        )
        position_angles = centered_modular_arc(
            position.float(),
            self.provenance_periods,
            self.config.coordinate_arc_width,
        )
        return ProvenancePhase(Phase(torch.cat((document_angles, position_angles), -1)))

    def flag_bank(self, tokens: Tensor) -> FlagPhase:
        letter = ((tokens >= 65) & (tokens <= 90)) | ((tokens >= 97) & (tokens <= 122))
        digit = (tokens >= 48) & (tokens <= 57)
        whitespace = (tokens == 32) | (tokens == 9) | (tokens == 10) | (tokens == 13)
        line_break = (tokens == 10) | (tokens == 13)
        flags = torch.stack((letter, digit, whitespace, line_break), dim=-1)
        assignment = (
            torch.arange(self.dimensions.flags, device=tokens.device) % flags.shape[-1]
        )
        selected = flags[..., assignment]
        half_flag_arc = 0.25 * self.config.coordinate_arc_width
        return FlagPhase(
            Phase(torch.where(selected, half_flag_arc, -half_flag_arc).float())
        )

    def banks(
        self, tokens: Tensor, position: Tensor, document: Tensor
    ) -> InputPhaseBanks:
        return InputPhaseBanks(
            self.token_bank(tokens),
            self.sequence_bank(tokens),
            self.provenance_bank(position, document),
            self.flag_bank(tokens),
        )

    def forward(self, tokens: Tensor, position: Tensor, document: Tensor) -> Tensor:
        angles = self.banks(tokens, position, document).concatenate().radians.float()
        lifted = torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)
        return self.input_gain * lifted

    @torch.no_grad()
    def retract_parameters_(self) -> None:
        self.token_angles.copy_(retract_phase(Phase(self.token_angles)).radians)


class RotaryEmbedding(nn.Module):
    inverse_frequency: Tensor

    def __init__(self, head_dimension: int, theta: float) -> None:
        super().__init__()
        exponent = torch.arange(0, head_dimension, 2, dtype=torch.float32)
        self.register_buffer(
            "inverse_frequency", 1.0 / (theta ** (exponent / head_dimension))
        )

    def forward(self, positions: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        frequency = positions.float()[..., None] * self.inverse_frequency
        return frequency.cos().to(dtype), frequency.sin().to(dtype)


def apply_rotary(x: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
    even = x[..., 0::2]
    odd = x[..., 1::2]
    cosine = cosine[:, None]
    sine = sine[:, None]
    rotated_even = even * cosine - odd * sine
    rotated_odd = even * sine + odd * cosine
    return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)


class Qwen3Attention(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.query_heads = config.query_heads
        self.key_value_heads = config.key_value_heads
        self.head_dimension = config.head_dimension
        key_value_width = self.key_value_heads * self.head_dimension
        self.query = nn.Linear(config.model_width, config.model_width, bias=False)
        self.key = nn.Linear(config.model_width, key_value_width, bias=False)
        self.value = nn.Linear(config.model_width, key_value_width, bias=False)
        self.output = nn.Linear(config.model_width, config.model_width, bias=False)
        self.query_norm = nn.RMSNorm(self.head_dimension, eps=config.rms_norm_epsilon)
        self.key_norm = nn.RMSNorm(self.head_dimension, eps=config.rms_norm_epsilon)
        self.rotary = RotaryEmbedding(config.head_dimension, config.rope_theta)

    def forward(self, hidden: Tensor, positions: Tensor) -> Tensor:
        batch, length, _ = hidden.shape
        query = self.query(hidden).view(
            batch, length, self.query_heads, self.head_dimension
        )
        key = self.key(hidden).view(
            batch, length, self.key_value_heads, self.head_dimension
        )
        value = self.value(hidden).view(
            batch, length, self.key_value_heads, self.head_dimension
        )
        query = self.query_norm(query).transpose(1, 2)
        key = self.key_norm(key).transpose(1, 2)
        value = value.transpose(1, 2)
        cosine, sine = self.rotary(positions, query.dtype)
        query = apply_rotary(query, cosine, sine)
        key = apply_rotary(key, cosine, sine)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            is_causal=True,
            enable_gqa=self.query_heads != self.key_value_heads,
        )
        joined = attended.transpose(1, 2).reshape(batch, length, -1)
        return self.output(joined)


class SwiGLU(nn.Module):
    def __init__(self, width: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate = nn.Linear(width, intermediate_size, bias=False)
        self.up = nn.Linear(width, intermediate_size, bias=False)
        self.down = nn.Linear(intermediate_size, width, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(hidden)) * self.up(hidden))


class Qwen3Block(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.attention_norm = nn.RMSNorm(
            config.model_width, eps=config.rms_norm_epsilon
        )
        self.attention = Qwen3Attention(config)
        self.mlp_norm = nn.RMSNorm(config.model_width, eps=config.rms_norm_epsilon)
        self.mlp = SwiGLU(config.model_width, config.intermediate_size)

    def forward(self, hidden: Tensor, positions: Tensor) -> Tensor:
        hidden = hidden + self.attention(self.attention_norm(hidden), positions)
        return hidden + self.mlp(self.mlp_norm(hidden))


def initialize_qwen3_module(module: nn.Module) -> None:
    """Apply the Qwen-style normal distribution to trainable dense coefficients."""
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)


class Qwen3NanoBackbone(nn.Module):
    """The token-alphabet-independent Qwen3-style residual transform."""

    def __init__(self, config: Config) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.blocks = nn.ModuleList(Qwen3Block(config) for _ in range(config.layers))
        self.final_norm = nn.RMSNorm(config.model_width, eps=config.rms_norm_epsilon)

    def forward(self, hidden: Tensor) -> Tensor:
        relative_position = torch.arange(
            hidden.shape[1], device=hidden.device, dtype=torch.float32
        )[None].expand(hidden.shape[0], -1)
        for block_module in self.blocks:
            block = cast(Qwen3Block, block_module)
            hidden = block(hidden, relative_position)
        return self.final_norm(hidden)


class Qwen3NanoByteLanguageModel(nn.Module):
    def __init__(self, config: Config, document_count: int) -> None:
        super().__init__()
        config.validate()
        self.config = config
        if config.embedding_flavor == EmbeddingFlavor.VANILLA.value:
            self.input_embedding: nn.Module = VanillaByteEmbedding(config.model_width)
        elif config.embedding_flavor == EmbeddingFlavor.PHASE.value:
            self.input_embedding = TypedPhaseByteEmbedding(config, document_count)
        else:
            raise ValueError(f"unknown embedding flavor {config.embedding_flavor!r}")
        self.backbone = Qwen3NanoBackbone(config)
        self.decoder = nn.Linear(config.model_width, BYTE_VOCABULARY_SIZE, bias=False)
        self.apply(initialize_qwen3_module)
        if isinstance(self.input_embedding, VanillaByteEmbedding):
            nn.init.normal_(self.input_embedding.table.weight, mean=0.0, std=0.02)

    def embed(self, tokens: Tensor, position: Tensor, document: Tensor) -> Tensor:
        embedding = cast(
            VanillaByteEmbedding | TypedPhaseByteEmbedding, self.input_embedding
        )
        return embedding(tokens, position, document)

    def forward(
        self, tokens: Tensor, position: Tensor, document: Tensor
    ) -> LanguageModelLogits:
        hidden = self.embed(tokens, position, document)
        return LanguageModelLogits(self.decoder(self.backbone(hidden)))

    @torch.no_grad()
    def retract_phase_parameters_(self) -> None:
        if isinstance(self.input_embedding, TypedPhaseByteEmbedding):
            self.input_embedding.retract_parameters_()


class Qwen3NanoPretrainedEmbeddingLanguageModel(nn.Module):
    """A nano backbone reading a selected frozen Qwen token-embedding table.

    Token IDs are compact corpus-local classes. Row ``i`` of
    ``pretrained_embeddings`` must correspond to row ``i`` of the recorded
    active-vocabulary map. The output decoder is intentionally fresh and
    352-wide: the treatment tests pretrained input geometry without turning the
    1,024-wide source table into the dominant output matrix multiplication.
    """

    def __init__(self, config: Config, pretrained_embeddings: Tensor) -> None:
        super().__init__()
        config.validate()
        if pretrained_embeddings.ndim != 2:
            raise ValueError("pretrained embeddings must be a matrix")
        if pretrained_embeddings.shape[0] < 2:
            raise ValueError("the active token vocabulary must contain two classes")
        if not pretrained_embeddings.is_floating_point():
            raise TypeError("pretrained embeddings must have a floating dtype")
        self.config = config
        self.input_embedding = nn.Embedding.from_pretrained(
            pretrained_embeddings, freeze=True
        )
        source_width = pretrained_embeddings.shape[1]
        self.input_projection = nn.Linear(source_width, config.model_width, bias=False)
        self.backbone = Qwen3NanoBackbone(config)
        self.decoder = nn.Linear(
            config.model_width, pretrained_embeddings.shape[0], bias=False
        )
        self.apply(initialize_qwen3_module)

    def forward(
        self, tokens: Tensor, position: Tensor, document: Tensor
    ) -> LanguageModelLogits:
        del position, document
        hidden = self.input_projection(self.input_embedding(tokens))
        return LanguageModelLogits(self.decoder(self.backbone(hidden)))


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
