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

from .byte_language_model import (
    ByteLanguageModel,
    BytePrediction,
    FixedBitPhaseCoordinates,
    OrthogonalRayBitCoordinates,
    binary_phase_targets,
    fixed_bit_targets,
    shortest_arc_distance,
)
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
FIXED_BIT_ARCHITECTURE_KEY = "pure_phase_coupled_fixed_bit_coordinates.v0"
FIXED_BIT_ARCHITECTURE_SCHEMA_VERSION = 1
ORTHOGONAL_RAY_ARCHITECTURE_KEY = "pure_phase_coupled_orthogonal_ray_bits.v0"
ORTHOGONAL_RAY_ARCHITECTURE_SCHEMA_VERSION = 1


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


class PurePhaseAttention(nn.Module):
    """The current phase router with no persistent scalar input or output."""

    def __init__(
        self,
        phase_dimensions: int,
        heads: int,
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
        # These are angles, not Euclidean residual coordinates. Their sine/cosine
        # observations already quotient by full turns, so no interval cap belongs
        # in the learned layer law.
        query = base + q_turn.float()
        key = base + k_turn.float()
        value = base + v_turn.float()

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
        )
        features = 2 * phase_dimensions + config.heads * LEDGER_VALUES_PER_HEAD
        self.mlp = TypedSwiGLU(
            features, config.phase_hidden_dimensions, phase_dimensions
        )

    def forward(self, phase: Phase) -> Phase:
        attended = self.attention(phase)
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


class PurePhaseByteLanguageModel(ByteLanguageModel):
    def __init__(self, config: PurePhaseConfig, document_count: int) -> None:
        super().__init__()
        if config.layers < 1:
            raise ValueError("pure-phase models require at least one layer")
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
        readout_flavor = PhaseReadoutFlavor(config.readout_flavor)
        if readout_flavor is PhaseReadoutFlavor.FIXED_BIT_COORDINATES:
            if orthogonal_ray_phases is not None:
                self.decoder: (
                    PurePhaseDecoder | FixedBitPhaseReadout | OrthogonalRayBitReadout
                ) = OrthogonalRayBitReadout(
                    *orthogonal_ray_phases, self.output_bit_offset
                )
            elif set_bit_radians is not None:
                self.decoder = FixedBitPhaseReadout(set_bit_radians)
            else:
                raise ValueError("fixed bit coordinates require a bit-slot encoding")
        else:
            self.decoder = PurePhaseDecoder(
                config, self.layout, self.input_embedding.token_codebook
            )
        self.apply(self._initialize_euclidean)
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
        if isinstance(self.decoder, PurePhaseDecoder):
            self.decoder.retract_parameters_()
