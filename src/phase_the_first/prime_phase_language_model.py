"""Prime-width phase-native blocks with explicit input-fact lifetimes.

This module intentionally does not inherit the legacy divisible-width attention.
Its attention workspace is a direct-plus-character carrier with independent width.

Author: Carter Schonwald
Architecture: ``prime_phase_coordinate_lm.v0``
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple, cast

import torch
from torch import Tensor, nn

from .byte_language_model import projective_ray_distance
from .character_convolution import (
    ATTENTION_HEADS,
    ATTENTION_PHASES,
    MODEL_LAYERS,
    PHASES_PER_HEAD,
    RESIDUAL_PHASES,
    DirectCharacterConvolutionCarrier,
)
from .compact_matrix import (
    CompactPhaseLinear,
    MatrixParameterization,
    replace_linear_matrices_,
)
from .geometry import Phase, retract_phase
from .parameter_geometry import (
    CircularPhaseOffsets,
    CompactSignedAmplitudes,
    LogPositiveScalarGainParameterModule,
)
from .phase_codebooks import (
    centered_orthogonal_bit_byte_codebook,
    root257_complete_character_byte_codebook,
    root257_ordered_byte_codebook,
    root257_shuffled_marginal_byte_codebook,
)
from .phase_layers import LEDGER_VALUES_PER_HEAD, TypedSwiGLU
from .semantic_coordinates import (
    LayerSequencePosition,
    TokenInputFacts,
    require_device_predicate,
)

ARCHITECTURE_KEY = "prime_phase_coordinate_lm.v0"
ARCHITECTURE_SCHEMA_VERSION = 1
PHASE_HIDDEN_DIMENSIONS = 577
BYTE_INPUT_PHASES = 8
BYTE_OUTPUT_PHASES = 8
TOKEN_INPUT_FACT_PHASES = 3
BYTE_DISTANCE_LOGITS_PER_RADIAN = 4.0
ROOT257_REPEATED_BYTE_PHASES = RESIDUAL_PHASES - TOKEN_INPUT_FACT_PHASES


class PrimePhaseByteInput(str, Enum):
    """Named byte-identity initialization treatments."""

    CENTERED_ORTHOGONAL_BITS = "centered_orthogonal_bits"
    REPEATED_ROOT257 = "repeated_root257"
    COMPLETE_ROOT257_CHARACTER_BANK = "complete_root257_character_bank"
    SHUFFLED_ROOT257_MARGINALS = "shuffled_root257_marginals"


class PrimePhaseByteOutput(str, Enum):
    """Named byte categorical readout treatments."""

    PROJECTIVE_BITS = "projective_bits"
    SUMMED_ROOT257_CIRCULAR_LOGITS = "summed_root257_circular_logits"
    ACCUMULATED_POSITIVE_ROOT257_CIRCULAR_VOTES = (
        "accumulated_positive_root257_circular_votes"
    )


class PrimePhaseProjectiveReadoutInitialization(str, Enum):
    """Named initialization distributions for the learned projective byte observer."""

    UNIFORM_LOGITS_ZERO = "uniform_logits_zero"
    HISTORICAL_XAVIER_NORMAL_SQRT2 = "historical_xavier_normal_sqrt2"
    SMALL_NONZERO_NORMAL_STD_1E3 = "small_nonzero_normal_std_1e3"


class PrimePhaseRoot257ScaleParameterization(str, Enum):
    """Named scale parameterizations for root-257 circular candidate logits."""

    LEARNED_RAW_INVERSE_RESIDUAL = "learned_raw_inverse_residual"
    LEARNED_UNIT_CONCENTRATION = "learned_unit_concentration"


@dataclass(frozen=True)
class ByteCategoricalLogits:
    values: Tensor


class PrimePhaseReadoutTelemetry(NamedTuple):
    resultant_magnitude: Tensor
    normalized_coherence: Tensor
    effective_concentration: Tensor
    logit_rms: Tensor
    entropy: Tensor
    logit_scale: Tensor


@dataclass(frozen=True)
class PrimePhasePrediction:
    byte: ByteCategoricalLogits
    readout: PrimePhaseReadoutTelemetry


class PrimePhaseAttentionTelemetry(NamedTuple):
    entropy: Tensor
    interference_ledger: Tensor


class PrimePhaseAttentionResult(NamedTuple):
    increment: Tensor
    telemetry: PrimePhaseAttentionTelemetry


class PrimePhaseAttention(nn.Module):
    """Phase agreement over direct state and small integer characters."""

    def __init__(self, layer_index: int) -> None:
        super().__init__()
        residual_observations = 2 * RESIDUAL_PHASES
        self.carrier = DirectCharacterConvolutionCarrier(layer_index)
        self.content_turns = nn.Linear(residual_observations, 3 * ATTENTION_PHASES)
        self.oriented_real_value = nn.Linear(
            residual_observations, ATTENTION_PHASES, bias=False
        )
        self.output = nn.Linear(2 * ATTENTION_PHASES, RESIDUAL_PHASES, bias=False)
        self.harmonic_amplitude = CompactSignedAmplitudes((ATTENTION_HEADS, 1))
        self.harmonic_offset = CircularPhaseOffsets((ATTENTION_HEADS, 1))

    @staticmethod
    def _causal_weights(scores: Tensor) -> Tensor:
        query_length = scores.shape[-2]
        key_length = scores.shape[-1]
        mask = torch.ones(
            query_length, key_length, dtype=torch.bool, device=scores.device
        ).tril()
        return torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)

    @staticmethod
    def _heads(values: Tensor) -> Tensor:
        batch, length, dimensions = values.shape
        if dimensions != ATTENTION_PHASES:
            raise ValueError("attention tensor does not contain 481 phase lanes")
        return values.view(batch, length, ATTENTION_HEADS, PHASES_PER_HEAD).transpose(
            1, 2
        )

    @staticmethod
    def _flat_heads(values: Tensor) -> Tensor:
        batch, heads, length, dimensions = values.shape
        if (heads, dimensions) != (ATTENTION_HEADS, PHASES_PER_HEAD):
            raise ValueError("head tensor does not match 13 by 37 geometry")
        return values.transpose(1, 2).reshape(batch, length, ATTENTION_PHASES)

    def forward(
        self, residual: Phase, sequence_position: LayerSequencePosition
    ) -> PrimePhaseAttentionResult:
        residual_radians = residual.radians
        if residual_radians.shape[-1] != RESIDUAL_PHASES:
            raise ValueError("prime phase attention requires a 263-phase residual")
        residual_features = torch.cat(
            (torch.sin(residual_radians), torch.cos(residual_radians)), dim=-1
        )
        sequence_radians = sequence_position.radians()
        if sequence_radians.shape[:-1] != residual_radians.shape[:-1]:
            raise ValueError("sequence position and residual token axes must align")

        carrier = self.carrier(residual).radians
        content_q, content_k, content_v = self.content_turns(residual_features).chunk(
            3, dim=-1
        )
        sequence_turn = sequence_radians.to(dtype=residual_radians.dtype).unsqueeze(-1)
        query = carrier + self._heads(content_q).transpose(1, 2) + sequence_turn
        key = carrier + self._heads(content_k).transpose(1, 2) + sequence_turn
        value = carrier + self._heads(content_v).transpose(1, 2)

        query_cosine = torch.cos(query).transpose(1, 2)
        query_sine = torch.sin(query).transpose(1, 2)
        key_cosine = torch.cos(key).transpose(1, 2)
        key_sine = torch.sin(key).transpose(1, 2)
        value_cosine = torch.cos(value).transpose(1, 2)
        value_sine = torch.sin(value).transpose(1, 2)
        payload = self._heads(self.oriented_real_value(residual_features))

        first_harmonic_query = torch.cat((query_cosine, query_sine), dim=-1)
        first_harmonic_key = torch.cat((key_cosine, key_sine), dim=-1)
        # The packed axis is one complex phase observation, so normalization
        # remains the phase-lane count rather than its two-channel real width.
        first_harmonic = torch.matmul(
            first_harmonic_query,
            first_harmonic_key.transpose(-2, -1),
        ) / math.sqrt(PHASES_PER_HEAD)

        query_double = 2.0 * query
        key_double = 2.0 * key
        query_double_cosine = torch.cos(query_double).transpose(1, 2)
        query_double_sine = torch.sin(query_double).transpose(1, 2)
        key_double_cosine = torch.cos(key_double).transpose(1, 2)
        key_double_sine = torch.sin(key_double).transpose(1, 2)
        double_harmonic_key = torch.cat((key_double_cosine, key_double_sine), dim=-1)
        double_harmonic_query = torch.cat(
            (
                torch.cat((query_double_cosine, query_double_sine), dim=-1),
                torch.cat((query_double_sine, -query_double_cosine), dim=-1),
            ),
            dim=-2,
        )
        # Stacking query rows obtains cosine and sine differences in one BMM.
        double_harmonic = torch.matmul(
            double_harmonic_query,
            double_harmonic_key.transpose(-2, -1),
        ) / math.sqrt(PHASES_PER_HEAD)
        double_cosine, double_sine = double_harmonic.chunk(2, dim=-2)
        amplitude = self.harmonic_amplitude.values[:, 0][None, :, None, None]
        offset = self.harmonic_offset.values[:, 0][None, :, None, None]
        shifted_double = double_cosine * torch.cos(offset)
        shifted_double = shifted_double + double_sine * torch.sin(offset)
        scores = (first_harmonic + amplitude * shifted_double) / torch.sqrt(
            1.0 + amplitude.square()
        )
        weights = self._causal_weights(scores)

        oriented_payload = torch.cat(
            (payload * value_cosine, payload * value_sine, payload.abs()),
            dim=-1,
        )
        # All three ledgers share attention weights; apply those weights once.
        attended_real, attended_imaginary, attended_payload_mass = torch.matmul(
            weights, oriented_payload
        ).chunk(3, dim=-1)
        parallel = query_cosine * attended_real + query_sine * attended_imaginary
        transverse = query_cosine * attended_imaginary - query_sine * attended_real
        source = torch.cat(
            (self._flat_heads(parallel), self._flat_heads(transverse)), dim=-1
        )
        increment = self.output(source)

        payload_mass = attended_payload_mass.mean(dim=-1)
        magnitude_floor = torch.finfo(attended_real.dtype).eps
        resultant = (
            torch.sqrt(
                attended_real.square()
                + attended_imaginary.square()
                + magnitude_floor**2
            )
            - magnitude_floor
        ).mean(dim=-1)
        canceled_mass = (payload_mass - resultant).clamp_min(0.0)
        coherence = resultant / payload_mass.clamp_min(1.0e-6)
        probability_epsilon = torch.finfo(weights.dtype).eps
        interior_weights = (
            probability_epsilon + (1.0 - 2.0 * probability_epsilon) * weights
        )
        entropy = (
            -(weights.float() * torch.log(interior_weights.float()))
            .sum(dim=-1)
            .to(dtype=weights.dtype)
        )
        valid_keys = torch.arange(
            1, scores.shape[-2] + 1, device=scores.device, dtype=torch.float32
        )
        masked_scores = scores.masked_fill(
            ~torch.ones_like(scores, dtype=torch.bool).tril(), float("-inf")
        )
        log_mean_exp = torch.logsumexp(masked_scores.float(), dim=-1)
        log_mean_exp = log_mean_exp - torch.log(valid_keys)[None, None, :]
        log_mean_exp = log_mean_exp.to(dtype=scores.dtype)
        ledger = torch.stack(
            (payload_mass, resultant, canceled_mass, coherence, entropy, log_mean_exp),
            dim=-1,
        ).transpose(1, 2)
        return PrimePhaseAttentionResult(
            increment,
            PrimePhaseAttentionTelemetry(entropy.mean(), ledger),
        )


class PrimePhaseBlock(nn.Module):
    """One carrier-attention write followed by a sequence-aware phase SwiGLU."""

    def __init__(self, layer_index: int) -> None:
        super().__init__()
        self.attention = PrimePhaseAttention(layer_index)
        mlp_features = 2 * RESIDUAL_PHASES + ATTENTION_HEADS * LEDGER_VALUES_PER_HEAD
        self.mlp = TypedSwiGLU(mlp_features, PHASE_HIDDEN_DIMENSIONS, RESIDUAL_PHASES)

    def forward(
        self, residual: Phase, sequence_position: LayerSequencePosition
    ) -> Phase:
        attended = self.attention(residual, sequence_position)
        residual = retract_phase(Phase(residual.radians + attended.increment))
        radians = residual.radians
        ledger = attended.telemetry.interference_ledger.flatten(start_dim=-2)
        features = torch.cat(
            (
                torch.sin(radians),
                torch.cos(radians),
                ledger,
            ),
            dim=-1,
        )
        increment = self.mlp(features)
        return retract_phase(Phase(radians + increment))


class PrimePhaseOutputHead(nn.Module):
    """Read mutable phase state into one joint distribution over 256 bytes."""

    byte_arrangements: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.phase_readout = nn.Linear(2 * RESIDUAL_PHASES, BYTE_OUTPUT_PHASES)
        self.register_buffer(
            "byte_arrangements",
            centered_orthogonal_bit_byte_codebook(),
            persistent=True,
        )

    def forward(self, residual: Phase) -> PrimePhasePrediction:
        radians = residual.radians
        observations = torch.cat((torch.sin(radians), torch.cos(radians)), dim=-1)
        byte_phase = retract_phase(Phase(self.phase_readout(observations))).radians
        byte_distance = projective_ray_distance(
            byte_phase[..., None, :], self.byte_arrangements
        )
        joint_distance = cast(Tensor, torch.linalg.vector_norm(byte_distance, dim=-1))
        byte_logits = -BYTE_DISTANCE_LOGITS_PER_RADIAN * joint_distance
        probabilities = torch.softmax(byte_logits.float(), dim=-1)
        entropy = -(probabilities * torch.log(probabilities.clamp_min(1.0e-30))).sum(
            dim=-1
        )
        zero = byte_logits.new_zeros(())
        telemetry = PrimePhaseReadoutTelemetry(
            zero,
            zero,
            zero,
            byte_logits.float().square().mean().sqrt(),
            entropy.mean(),
            zero,
        )
        return PrimePhasePrediction(ByteCategoricalLogits(byte_logits), telemetry)


@torch.no_grad()
def initialize_projective_readout_(
    output: PrimePhaseOutputHead,
    initialization: PrimePhaseProjectiveReadoutInitialization,
) -> None:
    """Initialize the learned observer under one explicit treatment definition."""
    if (
        initialization
        is PrimePhaseProjectiveReadoutInitialization.HISTORICAL_XAVIER_NORMAL_SQRT2
    ):
        nn.init.xavier_normal_(output.phase_readout.weight, gain=math.sqrt(2.0))
    elif (
        initialization
        is PrimePhaseProjectiveReadoutInitialization.SMALL_NONZERO_NORMAL_STD_1E3
    ):
        nn.init.normal_(output.phase_readout.weight, std=1.0e-3)
    elif (
        initialization is PrimePhaseProjectiveReadoutInitialization.UNIFORM_LOGITS_ZERO
    ):
        nn.init.zeros_(output.phase_readout.weight)
    else:
        raise ValueError(f"unhandled readout initialization {initialization!r}")
    nn.init.zeros_(output.phase_readout.bias)


class Root257SummedCircularOutputHead(LogPositiveScalarGainParameterModule):
    """Use every residual phase as a root-257 circular logit voter."""

    candidate_angles: Tensor
    candidate_cosine: Tensor
    candidate_sine: Tensor

    def __init__(
        self,
        scale_parameterization: PrimePhaseRoot257ScaleParameterization = (
            PrimePhaseRoot257ScaleParameterization.LEARNED_RAW_INVERSE_RESIDUAL
        ),
    ) -> None:
        super().__init__()
        if (
            scale_parameterization
            is not PrimePhaseRoot257ScaleParameterization.LEARNED_RAW_INVERSE_RESIDUAL
        ):
            raise ValueError("summed root-257 logits require inverse-residual scale")
        self.scale_parameterization = scale_parameterization
        angles = root257_ordered_byte_codebook().squeeze(-1)
        self.register_buffer("candidate_angles", angles, persistent=True)
        self.register_buffer("candidate_cosine", torch.cos(angles), persistent=True)
        self.register_buffer("candidate_sine", torch.sin(angles), persistent=True)
        self.logit_log_scale = nn.Parameter(
            torch.tensor(-math.log(RESIDUAL_PHASES), dtype=torch.float32)
        )

    def forward(self, residual: Phase) -> PrimePhasePrediction:
        radians = residual.radians
        if radians.shape[-1] != RESIDUAL_PHASES:
            raise ValueError("root-257 readout requires all 263 residual phases")
        cosine_sum = torch.cos(radians).sum(dim=-1)
        sine_sum = torch.sin(radians).sum(dim=-1)
        scale = torch.exp(self.logit_log_scale).to(dtype=radians.dtype)
        byte_logits = scale * (
            cosine_sum[..., None] * self.candidate_cosine
            + sine_sum[..., None] * self.candidate_sine
        )
        magnitude = torch.sqrt(cosine_sum.float().square() + sine_sum.float().square())
        coherence = magnitude / RESIDUAL_PHASES
        probabilities = torch.softmax(byte_logits.float(), dim=-1)
        entropy = -(probabilities * torch.log(probabilities.clamp_min(1.0e-30))).sum(
            dim=-1
        )
        telemetry = PrimePhaseReadoutTelemetry(
            magnitude.mean(),
            coherence.mean(),
            (scale.float() * magnitude).mean(),
            byte_logits.float().square().mean().sqrt(),
            entropy.mean(),
            scale.float(),
        )
        return PrimePhasePrediction(ByteCategoricalLogits(byte_logits), telemetry)


def accumulated_positive_vote_logits(
    candidate_affinity: Tensor, concentration: Tensor
) -> Tensor:
    """Return stable logits for globally normalized positive voter mass."""
    if candidate_affinity.shape[-2:] != (RESIDUAL_PHASES, 256):
        raise ValueError("positive vote affinities must have shape [..., 263, 256]")
    log_mean_mass = torch.logsumexp(
        (concentration * candidate_affinity).float(), dim=-2
    ) - math.log(RESIDUAL_PHASES)
    return log_mean_mass - log_mean_mass.mean(dim=-1, keepdim=True)


class Root257AccumulatedPositiveCircularVoteOutputHead(
    LogPositiveScalarGainParameterModule
):
    """Accumulate full-support positive mass from every residual phase."""

    candidate_angles: Tensor
    candidate_cosine: Tensor
    candidate_sine: Tensor

    def __init__(
        self,
        scale_parameterization: PrimePhaseRoot257ScaleParameterization = (
            PrimePhaseRoot257ScaleParameterization.LEARNED_UNIT_CONCENTRATION
        ),
    ) -> None:
        super().__init__()
        if (
            scale_parameterization
            is not PrimePhaseRoot257ScaleParameterization.LEARNED_UNIT_CONCENTRATION
        ):
            raise ValueError(
                "positive root-257 votes require learned unit concentration"
            )
        self.scale_parameterization = scale_parameterization
        angles = root257_ordered_byte_codebook().squeeze(-1)
        self.register_buffer("candidate_angles", angles, persistent=True)
        self.register_buffer("candidate_cosine", torch.cos(angles), persistent=True)
        self.register_buffer("candidate_sine", torch.sin(angles), persistent=True)
        self.logit_log_scale = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def forward(self, residual: Phase) -> PrimePhasePrediction:
        radians = residual.radians
        if radians.shape[-1] != RESIDUAL_PHASES:
            raise ValueError("root-257 readout requires all 263 residual phases")
        residual_cosine = torch.cos(radians)
        residual_sine = torch.sin(radians)
        scale = torch.exp(self.logit_log_scale).to(dtype=radians.dtype)
        candidate_affinity = (
            residual_cosine[..., :, None] * self.candidate_cosine
            + residual_sine[..., :, None] * self.candidate_sine
        )
        # The stable log-mean-exp retains full support: cross-entropy supplies
        # target attraction and non-target repulsion to every voter/candidate
        # affinity. Centering preserves the distribution and makes RMS useful.
        byte_logits = accumulated_positive_vote_logits(candidate_affinity, scale)

        cosine_sum = residual_cosine.float().sum(dim=-1)
        sine_sum = residual_sine.float().sum(dim=-1)
        magnitude = torch.sqrt(cosine_sum.square() + sine_sum.square())
        coherence = magnitude / RESIDUAL_PHASES
        probabilities = torch.softmax(byte_logits, dim=-1)
        entropy = -(probabilities * torch.log(probabilities.clamp_min(1.0e-30))).sum(
            dim=-1
        )
        telemetry = PrimePhaseReadoutTelemetry(
            magnitude.mean(),
            coherence.mean(),
            scale.float(),
            byte_logits.square().mean().sqrt(),
            entropy.mean(),
            scale.float(),
        )
        return PrimePhasePrediction(ByteCategoricalLogits(byte_logits), telemetry)


class PrimePhaseLanguageModel(nn.Module):
    """Fresh byte-initialized model; no byte lanes are protected through depth."""

    token_codebook: Tensor

    def __init__(
        self,
        matrix_parameterization: MatrixParameterization = MatrixParameterization.EUCLIDEAN,
        byte_input: PrimePhaseByteInput = PrimePhaseByteInput.CENTERED_ORTHOGONAL_BITS,
        byte_output: PrimePhaseByteOutput = PrimePhaseByteOutput.PROJECTIVE_BITS,
        root257_scale_parameterization: PrimePhaseRoot257ScaleParameterization = (
            PrimePhaseRoot257ScaleParameterization.LEARNED_RAW_INVERSE_RESIDUAL
        ),
        projective_readout_initialization: PrimePhaseProjectiveReadoutInitialization = (
            PrimePhaseProjectiveReadoutInitialization.HISTORICAL_XAVIER_NORMAL_SQRT2
        ),
    ) -> None:
        super().__init__()
        self.byte_input = byte_input
        self.byte_output = byte_output
        self.root257_scale_parameterization = root257_scale_parameterization
        self.projective_readout_initialization = projective_readout_initialization
        if byte_input is PrimePhaseByteInput.CENTERED_ORTHOGONAL_BITS:
            token_codebook = centered_orthogonal_bit_byte_codebook()
        elif byte_input is PrimePhaseByteInput.REPEATED_ROOT257:
            token_codebook = root257_ordered_byte_codebook()
        elif byte_input is PrimePhaseByteInput.COMPLETE_ROOT257_CHARACTER_BANK:
            token_codebook = root257_complete_character_byte_codebook()
        else:
            token_codebook = root257_shuffled_marginal_byte_codebook()
        self.register_buffer(
            "token_codebook",
            token_codebook,
            persistent=True,
        )
        self.blocks = nn.ModuleList(
            PrimePhaseBlock(index) for index in range(MODEL_LAYERS)
        )
        self.output: (
            PrimePhaseOutputHead
            | Root257SummedCircularOutputHead
            | Root257AccumulatedPositiveCircularVoteOutputHead
        )
        if byte_output is PrimePhaseByteOutput.PROJECTIVE_BITS:
            self.output = PrimePhaseOutputHead()
        elif byte_output is PrimePhaseByteOutput.SUMMED_ROOT257_CIRCULAR_LOGITS:
            self.output = Root257SummedCircularOutputHead(
                root257_scale_parameterization
            )
        else:
            self.output = Root257AccumulatedPositiveCircularVoteOutputHead(
                root257_scale_parameterization
            )
        for module in self.blocks:
            if not isinstance(module, PrimePhaseBlock):
                raise TypeError("prime model contains a non-prime block")
            initialize_prime_phase_block(module)
        if isinstance(self.output, PrimePhaseOutputHead):
            initialize_projective_readout_(
                self.output, projective_readout_initialization
            )
        replace_linear_matrices_(self, matrix_parameterization)
        self.matrix_parameterization = matrix_parameterization

    def embed(self, tokens: Tensor, input_facts: TokenInputFacts) -> Phase:
        if (
            tokens.dtype == torch.bool
            or tokens.is_floating_point()
            or tokens.is_complex()
        ):
            raise TypeError("byte tokens must use a non-boolean integer dtype")
        require_device_predicate(
            ((tokens >= 0) & (tokens <= 255)).all(),
            "byte tokens must lie in 0..255",
        )
        byte_code = self.token_codebook[tokens.to(torch.int64)]
        facts = input_facts.phase_lanes().radians.to(
            device=byte_code.device, dtype=byte_code.dtype
        )
        if (
            facts.shape[:-1] != tokens.shape
            or facts.shape[-1] != TOKEN_INPUT_FACT_PHASES
        ):
            raise ValueError("token input facts must provide three aligned phase lanes")
        if self.byte_input is PrimePhaseByteInput.REPEATED_ROOT257:
            repeated = byte_code.expand(*tokens.shape, ROOT257_REPEATED_BYTE_PHASES)
            return Phase(torch.cat((repeated, facts), dim=-1))
        workspace_width = (
            RESIDUAL_PHASES - byte_code.shape[-1] - TOKEN_INPUT_FACT_PHASES
        )
        if workspace_width < 0:
            raise ValueError("byte codebook and input facts exceed the residual width")
        workspace = torch.zeros(
            (
                *tokens.shape,
                workspace_width,
            ),
            device=tokens.device,
            dtype=byte_code.dtype,
        )
        return Phase(torch.cat((byte_code, facts, workspace), dim=-1))

    def forward(
        self,
        tokens: Tensor,
        input_facts: TokenInputFacts,
        sequence_position: LayerSequencePosition,
    ) -> PrimePhasePrediction:
        phase = self.embed(tokens, input_facts)
        for module in self.blocks:
            if not isinstance(module, PrimePhaseBlock):
                raise TypeError("prime model contains a non-prime block")
            phase = module(phase, sequence_position)
        return self.output(phase)

    @torch.no_grad()
    def project_parameters_(self) -> None:
        project_prime_phase_parameters_(self)


@torch.no_grad()
def initialize_prime_phase_block(block: PrimePhaseBlock) -> None:
    """Apply wild Euclidean initialization with depth-scaled residual outputs."""
    for module in block.modules():
        if not isinstance(module, nn.Linear):
            continue
        nn.init.xavier_normal_(module.weight, gain=math.sqrt(2.0))
        bias = cast(nn.Parameter | None, module.bias)
        if bias is not None:
            nn.init.zeros_(bias)
    residual_scale = 1.0 / math.sqrt(2.0 * MODEL_LAYERS)
    block.attention.output.weight.mul_(residual_scale)
    block.mlp.output.weight.mul_(residual_scale)


@torch.no_grad()
def project_prime_phase_parameters_(module: nn.Module) -> None:
    """Return every declared circular or compact parameter to its support."""
    for child in module.modules():
        if isinstance(child, CircularPhaseOffsets):
            child.retract_parameters_()
        elif isinstance(child, CompactSignedAmplitudes):
            child.project_parameters_()
        elif isinstance(child, CompactPhaseLinear):
            child.retract_parameters_()
