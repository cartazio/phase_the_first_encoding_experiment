"""Pure-phase treatments of the coupled phase-router design.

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

from .byte_language_model import (
    ByteLanguageModel,
    BytePrediction,
    FixedBitPhaseCoordinates,
    OrthogonalRayBitCoordinates,
    binary_phase_targets,
    fixed_bit_targets,
    projective_ray_distance,
    shortest_arc_distance,
)
from .coupled_language_model import LEDGER_VALUES_PER_HEAD, CoupledConfig, TypedSwiGLU
from .geometry import (
    DecoderLogits,
    HybridResidual,
    InputBankLayout,
    Phase,
    PhaseObservation,
    ResidualLayout,
    Scalar,
    observe_phase,
    retract_phase,
)
from .phase_scalar_hybrid import (
    CompactIntervalParameterModule,
    InitializationFlavor,
    MixedPhaseScalarDecoder,
    PhaseAngleParameterModule,
    PhaseInputEmbedding,
)

ARCHITECTURE_KEY = "pure_phase_coupled_lm.v0"
ARCHITECTURE_SCHEMA_VERSION = 1
FIXED_BIT_ARCHITECTURE_KEY = "pure_phase_coupled_fixed_bit_coordinates.v0"
FIXED_BIT_ARCHITECTURE_SCHEMA_VERSION = 1
ORTHOGONAL_RAY_ARCHITECTURE_KEY = "pure_phase_coupled_orthogonal_ray_bits.v0"
ORTHOGONAL_RAY_ARCHITECTURE_SCHEMA_VERSION = 1
JOINT_BYTE_DISTANCE_ARCHITECTURE_KEY = (
    "pure_phase_coupled_joint_byte_arrangement_distance.v0"
)
JOINT_BYTE_DISTANCE_ARCHITECTURE_SCHEMA_VERSION = 1
SEQUENCE_HARMONIC_ARCHITECTURE_KEY = (
    "pure_phase_per_layer_sequence_harmonic_spectral_orthogonal_ray_bits.v0"
)
SEQUENCE_HARMONIC_ARCHITECTURE_SCHEMA_VERSION = 1
SEQUENCE_HARMONIC_JOINT_BYTE_DISTANCE_ARCHITECTURE_KEY = (
    "pure_phase_per_layer_sequence_harmonic_spectral_joint_byte_arrangement_distance.v0"
)
SEQUENCE_HARMONIC_JOINT_BYTE_DISTANCE_ARCHITECTURE_SCHEMA_VERSION = 1
JOINT_BYTE_DISTANCE_LOGIT_SCALE_PER_RADIAN = 4.0


class TokenPhaseEncoding(str, Enum):
    BINARY_BITS = "binary_bits"
    CENTERED_ORTHOGONAL_BITS = "centered_orthogonal_bits"
    PRIME_BINARY_BITS = "prime_binary_bits"
    MAXIMIN = "maximin"
    COPRIME_RESIDUES = "coprime_residues"


class PhaseReadoutFlavor(str, Enum):
    """Output laws kept explicit because they answer different questions."""

    LEARNED_PROTOTYPES = "learned_prototypes"
    FIXED_BIT_COORDINATES = "fixed_bit_coordinates"
    JOINT_BYTE_ARRANGEMENT_DISTANCE = "joint_byte_arrangement_distance"


class ResidualOutputInitialization(str, Enum):
    """Initialization law for the two phase-residual writes in every block."""

    UNSCALED_XAVIER = "unscaled_xavier"
    DEPTH_SCALED_XAVIER = "depth_scaled_xavier"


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
    readout_flavor: str = PhaseReadoutFlavor.LEARNED_PROTOTYPES.value
    residual_output_initialization: str = (
        ResidualOutputInitialization.UNSCALED_XAVIER.value
    )
    orthogonal_output_neutral_initialization: bool = True
    per_layer_sequence_phase: bool = False
    sequence_phase_periods: tuple[int, ...] = (17, 67, 257, 1021)
    sequence_phase_max_adjustment: float = 0.5 * math.pi
    attention_score_harmonics: tuple[int, ...] = ()


PRIME_BINARY_BIT_ORDERS = (5, 7, 11, 13, 17, 19, 23, 29)


def quarter_turn_set_bit_phases() -> Tensor:
    """The homogeneous quarter-turn representative for all eight set bits."""
    return torch.full((8,), 0.5 * math.pi, dtype=torch.float32)


def prime_binary_set_bit_phases() -> Tensor:
    """A different prime fraction of one turn for each binary-bit slot."""
    orders = torch.tensor(PRIME_BINARY_BIT_ORDERS, dtype=torch.float32)
    return math.tau / orders


def centered_orthogonal_bit_phases() -> tuple[Tensor, Tensor]:
    """Return symmetric representatives of two orthogonal projective rays."""
    zero = torch.full((8,), -0.25 * math.pi, dtype=torch.float32)
    one = torch.full((8,), 0.25 * math.pi, dtype=torch.float32)
    return zero, one


def bit_phase_byte_codebook(set_bit_radians: Tensor) -> Tensor:
    """Construct all 256 vectors from one independently encoded slot per bit."""
    return fixed_bit_targets(torch.arange(256, dtype=torch.int64), set_bit_radians)


def binary_bit_byte_codebook() -> Tensor:
    """Encode one byte bit per phase slot as orthogonal real-plane directions.

    Lane zero is the least-significant bit.  A zero bit is angle zero and a
    one bit is the quarter turn, pi/2.
    """
    return bit_phase_byte_codebook(quarter_turn_set_bit_phases())


def prime_binary_bit_byte_codebook() -> Tensor:
    """Encode each byte bit in its own slot using a distinct prime fraction."""
    return bit_phase_byte_codebook(prime_binary_set_bit_phases())


def centered_orthogonal_bit_byte_codebook() -> Tensor:
    """Encode byte bits as the symmetric rays at minus/plus one eighth turn."""
    zero, one = centered_orthogonal_bit_phases()
    return binary_phase_targets(torch.arange(256, dtype=torch.int64), zero, one)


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


class CircularPhaseOffsets(PhaseAngleParameterModule):
    """A tensor of learned offsets on a product of circles."""

    values: nn.Parameter

    def __init__(self, shape: tuple[int, ...]) -> None:
        super().__init__()
        if not shape or any(dimension < 1 for dimension in shape):
            raise ValueError("circular phase offsets need nonempty axes")
        self.values = nn.Parameter(torch.empty(shape).uniform_(-math.pi, math.pi))

    @torch.no_grad()
    def retract_parameters_(self) -> None:
        self.values.copy_(
            torch.remainder(self.values.float() + math.pi, math.tau) - math.pi
        )


class CompactSignedAmplitudes(CompactIntervalParameterModule):
    """Learned signed amplitudes with literal closed-interval support."""

    values: nn.Parameter

    def __init__(self, shape: tuple[int, ...], initial: float = 0.0) -> None:
        super().__init__()
        if not shape or any(dimension < 1 for dimension in shape):
            raise ValueError("compact amplitudes need nonempty axes")
        if not -1.0 <= initial <= 1.0:
            raise ValueError("initial compact amplitude must be in [-1, 1]")
        self.values = nn.Parameter(torch.full(shape, initial, dtype=torch.float32))

    @torch.no_grad()
    def project_parameters_(self) -> None:
        self.values.clamp_(-1.0, 1.0)


class PhaseWeightedSequenceAdjustment(nn.Module):
    """Finite spectral synthesis over fixed sequence characters."""

    def __init__(
        self,
        sequence_phase_dimensions: int,
        output_dimensions: int,
        max_adjustment: float,
    ) -> None:
        super().__init__()
        if sequence_phase_dimensions < 1 or output_dimensions < 1:
            raise ValueError("phase-weighted sequence adjustment needs nonempty axes")
        if not 0.0 < max_adjustment <= math.pi:
            raise ValueError("maximum sequence adjustment must be in (0, pi]")
        shape = (output_dimensions, sequence_phase_dimensions)
        self.phase_offsets = CircularPhaseOffsets(shape)
        self.amplitudes = CompactSignedAmplitudes(shape, initial=1.0)
        self.max_adjustment = max_adjustment
        self.sequence_phase_dimensions = sequence_phase_dimensions

    def forward(self, observation: PhaseObservation) -> Tensor:
        phase_offset = self.phase_offsets.values.float()
        amplitude = self.amplitudes.values.float()
        sine_weight = amplitude * torch.cos(phase_offset)
        cosine_weight = amplitude * torch.sin(phase_offset)
        synthesis = torch.matmul(observation.sine, sine_weight.T)
        synthesis = synthesis + torch.matmul(observation.cosine, cosine_weight.T)
        return self.max_adjustment * synthesis / self.sequence_phase_dimensions

    @torch.no_grad()
    def project_parameters_(self) -> None:
        self.phase_offsets.retract_parameters_()
        self.amplitudes.project_parameters_()


class HarmonicScoreAtoms(nn.Module):
    """Per-head compact amplitudes and circular offsets for fixed modes."""

    def __init__(self, heads: int, modes: tuple[int, ...]) -> None:
        super().__init__()
        shape = (heads, len(modes))
        self.amplitudes = CompactSignedAmplitudes(shape)
        self.phase_offsets = CircularPhaseOffsets(shape)

    @torch.no_grad()
    def project_parameters_(self) -> None:
        self.amplitudes.project_parameters_()
        self.phase_offsets.retract_parameters_()


class PurePhaseAttention(nn.Module):
    """The current phase router with no persistent scalar input or output."""

    def __init__(
        self,
        phase_dimensions: int,
        heads: int,
        sequence_phase_dimensions: int = 0,
        score_harmonics: tuple[int, ...] = (),
        sequence_phase_max_adjustment: float = 0.5 * math.pi,
    ) -> None:
        super().__init__()
        if phase_dimensions < 1 or phase_dimensions % heads:
            raise ValueError("phase dimensions must divide positive head count")
        self.phase_dimensions = phase_dimensions
        self.heads = heads
        self.head_dimensions = phase_dimensions // heads
        observation_dimensions = 2 * phase_dimensions
        self.qkv_turn = nn.Linear(observation_dimensions, 3 * phase_dimensions)
        self.oriented_real_value = nn.Linear(
            observation_dimensions, phase_dimensions, bias=False
        )
        self.output = nn.Linear(2 * phase_dimensions, phase_dimensions, bias=False)
        self.sequence_phase_adapter = (
            PhaseWeightedSequenceAdjustment(
                sequence_phase_dimensions,
                phase_dimensions,
                sequence_phase_max_adjustment,
            )
            if sequence_phase_dimensions
            else None
        )
        self.score_harmonics = score_harmonics
        self.harmonic_score_atoms = (
            HarmonicScoreAtoms(heads, score_harmonics) if score_harmonics else None
        )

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

    def forward(
        self,
        phase: Phase,
        sequence_observation: PhaseObservation | None = None,
    ) -> PurePhaseAttentionResult:
        observation = observe_phase(phase)
        features = observation.features()
        q_turn, k_turn, v_turn = self.qkv_turn(features).chunk(3, dim=-1)
        if self.sequence_phase_adapter is None:
            if sequence_observation is not None:
                raise ValueError("sequence observation supplied without an adapter")
            sequence_turn: Tensor | float = 0.0
        else:
            if sequence_observation is None:
                raise ValueError("per-layer sequence adapter requires sequence phases")
            sequence_turn = self.sequence_phase_adapter(sequence_observation).float()
        base = phase.radians.float()
        # These are angles, not Euclidean residual coordinates. Their sine/cosine
        # observations already quotient by full turns, so no interval cap belongs
        # in the learned layer law.
        query = base + q_turn.float() + sequence_turn
        key = base + k_turn.float() + sequence_turn
        value = base + v_turn.float()

        query_cosine = self._heads(torch.cos(query))
        query_sine = self._heads(torch.sin(query))
        key_cosine = self._heads(torch.cos(key))
        key_sine = self._heads(torch.sin(key))
        value_cosine = self._heads(torch.cos(value))
        value_sine = self._heads(torch.sin(value))
        payload = self._heads(self.oriented_real_value(features))
        first_harmonic_score = (
            torch.matmul(query_cosine, key_cosine.transpose(-2, -1))
            + torch.matmul(query_sine, key_sine.transpose(-2, -1))
        ) / math.sqrt(self.head_dimensions)
        scores = first_harmonic_score
        if self.harmonic_score_atoms is not None:
            amplitudes = self.harmonic_score_atoms.amplitudes.values.float()
            phase_offsets = self.harmonic_score_atoms.phase_offsets.values.float()
            coefficient_norm = torch.sqrt(1.0 + amplitudes.square().sum(dim=-1))[
                None, :, None, None
            ]
            for harmonic_index, harmonic in enumerate(self.score_harmonics):
                query_harmonic = harmonic * query
                key_harmonic = harmonic * key
                cosine_difference = (
                    torch.matmul(
                        self._heads(torch.cos(query_harmonic)),
                        self._heads(torch.cos(key_harmonic)).transpose(-2, -1),
                    )
                    + torch.matmul(
                        self._heads(torch.sin(query_harmonic)),
                        self._heads(torch.sin(key_harmonic)).transpose(-2, -1),
                    )
                ) / math.sqrt(self.head_dimensions)
                sine_difference = (
                    torch.matmul(
                        self._heads(torch.sin(query_harmonic)),
                        self._heads(torch.cos(key_harmonic)).transpose(-2, -1),
                    )
                    - torch.matmul(
                        self._heads(torch.cos(query_harmonic)),
                        self._heads(torch.sin(key_harmonic)).transpose(-2, -1),
                    )
                ) / math.sqrt(self.head_dimensions)
                amplitude = amplitudes[:, harmonic_index][None, :, None, None]
                offset = phase_offsets[:, harmonic_index][None, :, None, None]
                shifted_score = cosine_difference * torch.cos(offset)
                shifted_score = shifted_score + sine_difference * torch.sin(offset)
                scores = scores + amplitude * shifted_score
            scores = scores / coefficient_norm
        weights = self._weights(scores)
        attended_real = torch.matmul(weights, payload * value_cosine)
        attended_imaginary = torch.matmul(weights, payload * value_sine)
        parallel = query_cosine * attended_real + query_sine * attended_imaginary
        transverse = query_cosine * attended_imaginary - query_sine * attended_real

        batch, _, length, _ = parallel.shape

        def join(values: Tensor) -> Tensor:
            return values.transpose(1, 2).reshape(batch, length, self.phase_dimensions)

        source = torch.cat((join(parallel), join(transverse)), dim=-1)
        increment = self.output(source).float()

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
            (
                len(config.sequence_phase_periods)
                if config.per_layer_sequence_phase
                else 0
            ),
            config.attention_score_harmonics,
            config.sequence_phase_max_adjustment,
        )
        features = 2 * phase_dimensions + config.heads * LEDGER_VALUES_PER_HEAD
        self.mlp = TypedSwiGLU(
            features, config.phase_hidden_dimensions, phase_dimensions
        )

    def forward(
        self,
        phase: Phase,
        sequence_observation: PhaseObservation | None = None,
    ) -> Phase:
        attended = self.attention(phase, sequence_observation)
        phase = retract_phase(Phase(phase.radians + attended.increment))
        observation = observe_phase(phase)
        ledger = attended.telemetry.interference_ledger.flatten(start_dim=-2)
        features = torch.cat((observation.sine, observation.cosine, ledger), dim=-1)
        increment = self.mlp(features).float()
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


class FixedBitPhaseReadout(nn.Module):
    """Expose the eight token lanes directly, without learned parameters."""

    def __init__(self, set_bit_radians: Tensor) -> None:
        super().__init__()
        phases = set_bit_radians.detach().clone().float()
        if phases.shape != (8,):
            raise ValueError("fixed bit readout requires exactly eight phase slots")
        if not bool(torch.isfinite(phases).all()):
            raise ValueError("fixed bit readout phases must be finite")
        separation = shortest_arc_distance(torch.zeros_like(phases), phases)
        if not bool((separation > 0.0).all()):
            raise ValueError("zero and set-bit phases must be distinct in every slot")
        self.set_bit_radians: Tensor
        self.register_buffer("set_bit_radians", phases, persistent=False)

    def forward(self, state: HybridResidual) -> FixedBitPhaseCoordinates:
        return FixedBitPhaseCoordinates(
            state.phase.radians[..., :8].float(), self.set_bit_radians
        )


class OrthogonalRayBitReadout(nn.Module):
    """Decode the first eight phases by projection onto orthogonal bit rays."""

    def __init__(
        self,
        zero_ray_radians: Tensor,
        one_ray_radians: Tensor,
        phase_offset: int,
    ) -> None:
        super().__init__()
        if zero_ray_radians.shape != (8,) or one_ray_radians.shape != (8,):
            raise ValueError("orthogonal ray readout requires exactly eight slots")
        separation = shortest_arc_distance(zero_ray_radians, one_ray_radians)
        if not bool(
            torch.allclose(separation, torch.full_like(separation, 0.5 * math.pi))
        ):
            raise ValueError("bit rays must be orthogonal in every slot")
        if phase_offset < 0:
            raise ValueError("orthogonal output phase offset must be nonnegative")
        self.phase_offset = phase_offset
        self.zero_ray_radians: Tensor
        self.one_ray_radians: Tensor
        self.register_buffer(
            "zero_ray_radians", zero_ray_radians.detach().clone(), persistent=False
        )
        self.register_buffer(
            "one_ray_radians", one_ray_radians.detach().clone(), persistent=False
        )

    def forward(self, state: HybridResidual) -> OrthogonalRayBitCoordinates:
        output = state.phase.radians[
            ..., self.phase_offset : self.phase_offset + 8
        ].float()
        if output.shape[-1] != 8:
            raise ValueError("orthogonal output bank is outside the phase residual")
        return OrthogonalRayBitCoordinates(
            output,
            self.zero_ray_radians,
            self.one_ray_radians,
        )


class JointByteArrangementDistanceReadout(nn.Module):
    """Score every literal byte by one nonseparable eight-ray distance."""

    def __init__(
        self,
        zero_ray_radians: Tensor,
        one_ray_radians: Tensor,
        phase_offset: int,
    ) -> None:
        super().__init__()
        if zero_ray_radians.shape != (8,) or one_ray_radians.shape != (8,):
            raise ValueError("joint byte readout requires exactly eight ray slots")
        separation = shortest_arc_distance(zero_ray_radians, one_ray_radians)
        if not bool(
            torch.allclose(separation, torch.full_like(separation, 0.5 * math.pi))
        ):
            raise ValueError("joint byte arrangements require orthogonal bit rays")
        if phase_offset < 0:
            raise ValueError("joint byte output phase offset must be nonnegative")
        arrangements = binary_phase_targets(
            torch.arange(256, dtype=torch.int64),
            zero_ray_radians,
            one_ray_radians,
        )
        self.phase_offset = phase_offset
        self.arrangements: Tensor
        self.register_buffer("arrangements", arrangements, persistent=False)

    def forward(self, state: HybridResidual) -> DecoderLogits:
        output = state.phase.radians[
            ..., self.phase_offset : self.phase_offset + 8
        ].float()
        if output.shape[-1] != 8:
            raise ValueError("joint byte output bank is outside the phase residual")
        lane_distance = projective_ray_distance(output[..., None, :], self.arrangements)
        # The unsquared norm couples lanes. Squared distance here would produce
        # additive logits and silently recover the factorized Bernoulli law.
        joint_distance = cast(Tensor, torch.linalg.vector_norm(lane_distance, dim=-1))
        logits = -JOINT_BYTE_DISTANCE_LOGIT_SCALE_PER_RADIAN * joint_distance
        return DecoderLogits(logits, logits, torch.zeros_like(logits))


class PurePhaseByteLanguageModel(ByteLanguageModel):
    def __init__(self, config: PurePhaseConfig, document_count: int) -> None:
        super().__init__()
        if config.layers < 1:
            raise ValueError("pure-phase models require at least one layer")
        if config.per_layer_sequence_phase:
            if not config.sequence_phase_periods:
                raise ValueError(
                    "per-layer sequence phase requires at least one period"
                )
            if any(period <= 1 for period in config.sequence_phase_periods):
                raise ValueError("sequence phase periods must exceed one")
            for index, period in enumerate(config.sequence_phase_periods):
                for earlier in config.sequence_phase_periods[:index]:
                    if math.gcd(period, earlier) != 1:
                        raise ValueError(
                            "per-layer sequence phase periods must be pairwise coprime"
                        )
        if any(harmonic <= 1 for harmonic in config.attention_score_harmonics):
            raise ValueError("additional score harmonics must exceed one")
        if tuple(sorted(set(config.attention_score_harmonics))) != (
            config.attention_score_harmonics
        ):
            raise ValueError("score harmonics must be sorted and unique")
        self.config = config
        banks = InputBankLayout(config.token_input_dimensions, 24, 24, 8)
        self.layout = ResidualLayout(config.model_width, 0, banks)
        if banks.phase_dimensions > config.model_width:
            raise ValueError("pure-phase input banks exceed the hidden residual")
        self.latent_phase_dimensions = config.model_width - banks.phase_dimensions
        self.output_bit_offset = config.model_width - 8
        if self.output_bit_offset < banks.phase_dimensions:
            raise ValueError("pure-phase model has no disjoint eight-phase output bank")
        encoding = TokenPhaseEncoding(config.token_encoding)
        orthogonal_ray_phases: tuple[Tensor, Tensor] | None = None
        if encoding is TokenPhaseEncoding.BINARY_BITS:
            set_bit_radians: Tensor | None = quarter_turn_set_bit_phases()
            supplied_codebook = bit_phase_byte_codebook(set_bit_radians)
        elif encoding is TokenPhaseEncoding.PRIME_BINARY_BITS:
            set_bit_radians = prime_binary_set_bit_phases()
            supplied_codebook = bit_phase_byte_codebook(set_bit_radians)
        elif encoding is TokenPhaseEncoding.CENTERED_ORTHOGONAL_BITS:
            set_bit_radians = None
            orthogonal_ray_phases = centered_orthogonal_bit_phases()
            supplied_codebook = binary_phase_targets(
                torch.arange(256, dtype=torch.int64), *orthogonal_ray_phases
            )
        elif encoding is TokenPhaseEncoding.COPRIME_RESIDUES:
            set_bit_radians = None
            supplied_codebook = coprime_residue_byte_codebook()
        else:
            set_bit_radians = None
            supplied_codebook = None
        self.input_embedding = PhaseInputEmbedding(
            config,
            self.layout,
            document_count,
            token_codebook=supplied_codebook,
        )
        self.blocks = nn.ModuleList(
            PurePhaseBlock(config) for _ in range(config.layers)
        )
        self.sequence_phase_periods: Tensor
        self.register_buffer(
            "sequence_phase_periods",
            torch.tensor(config.sequence_phase_periods, dtype=torch.float32),
            persistent=config.per_layer_sequence_phase,
        )
        readout_flavor = PhaseReadoutFlavor(config.readout_flavor)
        if readout_flavor is PhaseReadoutFlavor.FIXED_BIT_COORDINATES:
            if orthogonal_ray_phases is not None:
                self.decoder: (
                    PurePhaseDecoder
                    | FixedBitPhaseReadout
                    | OrthogonalRayBitReadout
                    | JointByteArrangementDistanceReadout
                ) = OrthogonalRayBitReadout(
                    *orthogonal_ray_phases, self.output_bit_offset
                )
            elif set_bit_radians is not None:
                self.decoder = FixedBitPhaseReadout(set_bit_radians)
            else:
                raise ValueError("fixed bit coordinates require a bit-slot encoding")
        elif readout_flavor is PhaseReadoutFlavor.JOINT_BYTE_ARRANGEMENT_DISTANCE:
            if orthogonal_ray_phases is None:
                raise ValueError(
                    "joint byte arrangement distance requires orthogonal bit rays"
                )
            self.decoder = JointByteArrangementDistanceReadout(
                *orthogonal_ray_phases, self.output_bit_offset
            )
        else:
            self.decoder = PurePhaseDecoder(
                config, self.layout, self.input_embedding.token_codebook
            )
        self.apply(self._initialize_euclidean)
        self._zero_initialize_new_attention_paths()
        residual_initialization = ResidualOutputInitialization(
            config.residual_output_initialization
        )
        if residual_initialization is ResidualOutputInitialization.DEPTH_SCALED_XAVIER:
            self._scale_residual_output_initialization(
                1.0 / math.sqrt(2 * config.layers)
            )
        if (
            orthogonal_ray_phases is not None
            and config.orthogonal_output_neutral_initialization
        ):
            self._zero_initialize_output_bank_writes()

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

    @torch.no_grad()
    def _zero_initialize_new_attention_paths(self) -> None:
        """Start the treatment at the established first-harmonic attention law."""
        for module in self.blocks:
            block = cast(PurePhaseBlock, module)
            atoms = block.attention.harmonic_score_atoms
            if atoms is not None:
                atoms.amplitudes.values.zero_()

    def _sequence_observation(self, tokens: Tensor) -> PhaseObservation | None:
        if not self.config.per_layer_sequence_phase:
            return None
        local_position = torch.arange(
            tokens.shape[1], device=tokens.device, dtype=torch.float32
        )
        phase = math.tau * (
            local_position[:, None].remainder(self.sequence_phase_periods)
            / self.sequence_phase_periods
        )
        expanded = phase[None, :, :].expand(tokens.shape[0], -1, -1)
        return observe_phase(Phase(expanded))

    @torch.no_grad()
    def _scale_residual_output_initialization(self, scale: float) -> None:
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("residual output initialization scale must be positive")
        for module in self.blocks:
            block = cast(PurePhaseBlock, module)
            block.attention.output.weight.mul_(scale)
            block.mlp.output.weight.mul_(scale)

    @torch.no_grad()
    def _zero_initialize_output_bank_writes(self) -> None:
        """Start the probabilistic output bank at the neutral zero angle."""
        output_rows = slice(self.output_bit_offset, self.output_bit_offset + 8)
        for module in self.blocks:
            block = cast(PurePhaseBlock, module)
            block.attention.output.weight[output_rows].zero_()
            block.mlp.output.weight[output_rows].zero_()

    def forward(
        self, tokens: Tensor, position: Tensor, document: Tensor
    ) -> BytePrediction:
        phase = self.input_embedding(tokens, position, document).phase
        sequence_observation = self._sequence_observation(tokens)
        if self.latent_phase_dimensions:
            latent = torch.zeros(
                (*tokens.shape, self.latent_phase_dimensions),
                device=tokens.device,
                dtype=phase.radians.dtype,
            )
            phase = Phase(torch.cat((phase.radians, latent), dim=-1))
        for module in self.blocks:
            block = cast(PurePhaseBlock, module)
            phase = block(phase, sequence_observation)
        empty_scalar = Scalar(
            torch.empty((*tokens.shape, 0), device=tokens.device, dtype=torch.float32)
        )
        return self.decoder(HybridResidual(phase, empty_scalar))

    @torch.no_grad()
    def project_parameters_(self) -> None:
        for module in self.blocks:
            block = cast(PurePhaseBlock, module)
            adapter = block.attention.sequence_phase_adapter
            if adapter is not None:
                adapter.project_parameters_()
            atoms = block.attention.harmonic_score_atoms
            if atoms is not None:
                atoms.project_parameters_()
        if isinstance(self.decoder, PurePhaseDecoder):
            self.decoder.retract_parameters_()

    @torch.no_grad()
    def retract_phase_parameters_(self) -> None:
        """Compatibility alias for callers predating compact amplitudes."""
        self.project_parameters_()

    @torch.no_grad()
    def diagnostic_metrics(self) -> dict[str, float]:
        metrics: dict[str, float] = {}
        for layer, module in enumerate(self.blocks):
            block = cast(PurePhaseBlock, module)
            adapter = block.attention.sequence_phase_adapter
            if adapter is not None:
                phase_offset = adapter.phase_offsets.values.float()
                cosine_mean = torch.cos(phase_offset).mean()
                sine_mean = torch.sin(phase_offset).mean()
                metrics[f"mechanism/sequence_phase_offset_resultant/layer_{layer}"] = (
                    torch.sqrt(cosine_mean.square() + sine_mean.square()).item()
                )
                metrics[f"mechanism/sequence_amplitude_rms/layer_{layer}"] = (
                    adapter.amplitudes.values.float().square().mean().sqrt().item()
                )
            atoms = block.attention.harmonic_score_atoms
            if atoms is not None:
                for head in range(self.config.heads):
                    for harmonic_index, harmonic in enumerate(
                        self.config.attention_score_harmonics
                    ):
                        metrics[
                            f"mechanism/harmonic_m{harmonic}_amplitude/"
                            f"layer_{layer}_head_{head}"
                        ] = atoms.amplitudes.values[head, harmonic_index].item()
                        metrics[
                            f"mechanism/harmonic_m{harmonic}_phase_offset/"
                            f"layer_{layer}_head_{head}"
                        ] = atoms.phase_offsets.values[head, harmonic_index].item()
        return metrics
