"""Twenty-million-parameter half-prime projective Fourier language model.

The residual is the exact 257-real-dimensional C257 Fourier frame: one real DC
coefficient plus 128 complex doubled-projective observations.  DC is a mutable
per-token signal sink, not a padded complex phase.  Sequence rotary is built
only from exact C257 characters, and no first-harmonic projective chart
coordinate enters the model.

Author: Carter Schonwald
Architecture: ``projective_fourier_c257_lm.v0``
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .prime_phase_language_model import (
    ByteCategoricalLogits,
    PrimePhaseReadoutTelemetry,
)
from .projective_fourier_basis import (
    ROOT257_MODULUS,
    ROOT257_POSITIVE_FREQUENCIES,
    projective_doubled_observations,
    root257_restricted_projective_character_phases,
)
from .semantic_coordinates import (
    LayerSequencePosition,
    TokenInputFacts,
    require_device_predicate,
)

ARCHITECTURE_KEY = "projective_fourier_c257_lm.v0"
ARCHITECTURE_SCHEMA_VERSION = 2
PROJECTIVE_FOURIER_BINS = 1 + ROOT257_POSITIVE_FREQUENCIES
PROJECTIVE_FOURIER_REAL_DIMENSIONS = ROOT257_MODULUS


@dataclass(frozen=True)
class ProjectiveFourierConfig:
    """Exact state dimension plus an approximately twenty-million-parameter body."""

    real_dimensions: int = PROJECTIVE_FOURIER_REAL_DIMENSIONS
    attention_bins: int = 132
    attention_heads: int = 12
    hidden_bins: int = 407
    layers: int = 17
    two_back_skip: bool = False
    initial_two_back_mass: float = 0.05
    block_attn_res: bool = False
    attn_res_block_size: int = 4

    def __post_init__(self) -> None:
        if self.real_dimensions != PROJECTIVE_FOURIER_REAL_DIMENSIONS:
            raise ValueError("the C257 real Fourier frame requires 257 dimensions")
        if self.attention_bins <= 0 or self.attention_heads <= 0:
            raise ValueError("attention widths must be positive")
        if self.attention_bins % self.attention_heads:
            raise ValueError("attention bins must divide evenly across heads")
        if self.hidden_bins <= 0 or self.layers <= 0:
            raise ValueError("hidden width and layer count must be positive")
        if self.two_back_skip and self.block_attn_res:
            raise ValueError(
                "two-back skip and Block AttnRes are distinct experimental arms"
            )
        if self.attn_res_block_size < 2 or self.attn_res_block_size % 2:
            raise ValueError(
                "AttnRes block size must be a positive even sublayer count"
            )
        if (
            not math.isfinite(self.initial_two_back_mass)
            or self.initial_two_back_mass <= 0.0
            or self.initial_two_back_mass >= 1.0
        ):
            raise ValueError("initial two-back mass must lie strictly in (0, 1)")


DEFAULT_PROJECTIVE_FOURIER_CONFIG = ProjectiveFourierConfig()


@dataclass(frozen=True)
class ProjectiveFourierPrediction:
    byte: ByteCategoricalLogits
    readout: PrimePhaseReadoutTelemetry
    radial_group_l1: Tensor
    depth_query_l1: Tensor


class ProjectiveFourierAttentionTelemetry(NamedTuple):
    entropy: Tensor


def _require_state(value: Tensor, name: str) -> None:
    if torch.is_complex(value):
        raise TypeError(f"{name} must use the exact real Fourier coordinates")
    if value.ndim < 1 or value.shape[-1] != PROJECTIVE_FOURIER_REAL_DIMENSIONS:
        raise ValueError(f"{name} must end in 257 real Fourier coordinates")


def _require_paired(value: Tensor, width: int, name: str) -> None:
    if torch.is_complex(value):
        raise TypeError(f"{name} must use paired real coordinates")
    if value.ndim < 2 or value.shape[-2:] != (width, 2):
        raise ValueError(f"{name} must end in [{width}, 2]")


def projective_spectrum(value: Tensor) -> Tensor:
    """View k=1..128 as complex pairs, excluding the scalar DC coordinate."""

    _require_state(value, "projective Fourier state")
    return value[..., 1:].reshape(*value.shape[:-1], ROOT257_POSITIVE_FREQUENCIES, 2)


def paired_radius(value: Tensor) -> Tensor:
    """Return one Euclidean radius per paired-real projective bin."""

    if torch.is_complex(value) or value.ndim < 2 or value.shape[-1] != 2:
        raise ValueError("paired radius requires a final real-imaginary axis")
    return cast(Tensor, torch.linalg.vector_norm(value, dim=-1))


def informative_radial_group_l1(value: Tensor) -> Tensor:
    """Mean radial L1 over k=1..128, excluding the designated DC sink."""

    return paired_radius(projective_spectrum(value)).mean()


def paired_multiply(left: Tensor, right: Tensor) -> Tensor:
    """Complex multiplication expressed entirely in paired real coordinates."""

    if (
        left.ndim < 1
        or right.ndim < 1
        or left.shape[-1] != 2
        or right.shape[-1] != 2
        or torch.is_complex(left)
        or torch.is_complex(right)
    ):
        raise ValueError("paired multiplication requires real [..., 2] tensors")
    try:
        real = left[..., 0] * right[..., 0] - left[..., 1] * right[..., 1]
        imaginary = left[..., 0] * right[..., 1] + left[..., 1] * right[..., 0]
    except RuntimeError as error:
        raise ValueError("paired multiplication shapes do not broadcast") from error
    return torch.stack((real, imaginary), dim=-1)


def paired_rotate(value: Tensor, angle: Tensor) -> Tensor:
    """Rotate paired values by a broadcast-compatible real angle."""

    if value.shape[-1] != 2 or torch.is_complex(value) or torch.is_complex(angle):
        raise ValueError("paired rotation requires real paired values and angles")
    rotor = torch.stack((torch.cos(angle), torch.sin(angle)), dim=-1)
    return paired_multiply(value, rotor)


def paired_phase_evidence(value: Tensor) -> Tensor:
    """Unit paired direction outside a dtype-relative phase-inert apex."""

    radius = paired_radius(value)
    threshold = math.sqrt(torch.finfo(value.dtype).eps)
    safe_radius = radius.clamp_min(torch.finfo(value.dtype).tiny)
    unit = value / safe_radius[..., None]
    return torch.where((radius > threshold)[..., None], unit, torch.zeros_like(unit))


def root257_half_spectrum_projective_codebook(
    *,
    include_null: bool,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> Tensor:
    """Return one real DC plus 128 doubled half-prime complex observations."""

    phases = root257_restricted_projective_character_phases(
        include_null=include_null, dtype=dtype, device=device
    )
    amplitude = torch.full_like(phases, math.sqrt(2.0))
    characters = projective_doubled_observations(amplitude, phases).flatten(
        start_dim=-2
    )
    dc = torch.ones((phases.shape[0], 1), dtype=dtype, device=device)
    return torch.cat((dc, characters), dim=-1)


def root257_position_rotors(
    length: int,
    width: int,
    *,
    dtype: torch.dtype,
    device: torch.device | str,
) -> Tensor:
    """Return exact C257 character rotors for positions and workspace lanes."""

    if length < 1 or length > ROOT257_MODULUS:
        raise ValueError("sequence length must lie in 1..257")
    if width < 1 or width >= ROOT257_MODULUS:
        raise ValueError("rotary width must lie in 1..256")
    if not dtype.is_floating_point:
        raise TypeError("position rotors require a floating dtype")
    positions = torch.arange(length, dtype=torch.int64, device=device)[:, None]
    characters = torch.arange(1, width + 1, dtype=torch.int64, device=device)[None, :]
    residues = torch.remainder(positions * characters, ROOT257_MODULUS)
    angle = math.tau * residues.to(dtype=dtype) / ROOT257_MODULUS
    return torch.stack((torch.cos(angle), torch.sin(angle)), dim=-1)


class PairedComplexLinear(nn.Module):
    """Bias-free complex-linear map over paired real tensors."""

    weight_real: nn.Parameter
    weight_imaginary: nn.Parameter

    def __init__(self, in_bins: int, out_bins: int) -> None:
        super().__init__()
        if in_bins <= 0 or out_bins <= 0:
            raise ValueError("complex-linear widths must be positive")
        self.in_bins = in_bins
        self.out_bins = out_bins
        self.weight_real = nn.Parameter(torch.empty(out_bins, in_bins))
        self.weight_imaginary = nn.Parameter(torch.empty(out_bins, in_bins))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        standard_deviation = 1.0 / math.sqrt(2.0 * self.in_bins)
        nn.init.normal_(self.weight_real, std=standard_deviation)
        nn.init.normal_(self.weight_imaginary, std=standard_deviation)

    def forward(self, value: Tensor) -> Tensor:
        _require_paired(value, self.in_bins, "complex-linear input")
        real = F.linear(value[..., 0], self.weight_real) - F.linear(
            value[..., 1], self.weight_imaginary
        )
        imaginary = F.linear(value[..., 0], self.weight_imaginary) + F.linear(
            value[..., 1], self.weight_real
        )
        return torch.stack((real, imaginary), dim=-1)


class ProjectiveHybridRMSNorm(nn.Module):
    """RMS norm with one real DC gain and one shared gain per complex bin."""

    gain: nn.Parameter

    def __init__(self) -> None:
        super().__init__()
        self.gain = nn.Parameter(torch.ones(PROJECTIVE_FOURIER_BINS))

    def forward(self, value: Tensor) -> Tensor:
        _require_state(value, "projective hybrid RMS input")
        inverse_rms = torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + 1.0e-8)
        dc = value[..., :1] * inverse_rms * self.gain[0]
        spectrum = projective_spectrum(value)
        spectrum = spectrum * inverse_rms[..., None] * self.gain[1:, None]
        return torch.cat((dc, spectrum.flatten(start_dim=-2)), dim=-1)


class ProjectiveFourierFinalNorm(nn.Module):
    """Normalize informative bins without coupling the decoder-null DC sink."""

    gain: nn.Parameter

    def __init__(self) -> None:
        super().__init__()
        self.gain = nn.Parameter(torch.ones(ROOT257_POSITIVE_FREQUENCIES))

    def forward(self, value: Tensor) -> Tensor:
        _require_state(value, "projective final norm input")
        spectrum = projective_spectrum(value)
        inverse_rms = torch.rsqrt(
            spectrum.square().mean(dim=(-2, -1), keepdim=True) + 1.0e-8
        )
        normalized = spectrum * inverse_rms * self.gain[..., None]
        return torch.cat((value[..., :1], normalized.flatten(start_dim=-2)), dim=-1)


class ProjectivePhaseCoupling(nn.Module):
    """Rotate doubled-phase bins using a field that may read the real DC sink."""

    def __init__(self) -> None:
        super().__init__()
        self.field = nn.Linear(
            PROJECTIVE_FOURIER_REAL_DIMENSIONS,
            2 * ROOT257_POSITIVE_FREQUENCIES,
            bias=False,
        )
        self.log_strength = nn.Parameter(
            torch.full((ROOT257_POSITIVE_FREQUENCIES,), -1.5)
        )
        self.max_turn = nn.Parameter(torch.full((ROOT257_POSITIVE_FREQUENCIES,), 0.25))

    def forward(self, value: Tensor) -> Tensor:
        _require_state(value, "projective coupling input")
        spectrum = projective_spectrum(value)
        phase = paired_phase_evidence(spectrum)
        field = self.field(value).reshape(
            *value.shape[:-1], ROOT257_POSITIVE_FREQUENCIES, 2
        )
        torque = phase[..., 0] * field[..., 1] - phase[..., 1] * field[..., 0]
        delta = (
            math.pi
            * torch.tanh(self.max_turn)
            * torch.sigmoid(self.log_strength)
            * torch.tanh(torque)
        )
        rotated = paired_rotate(spectrum, delta)
        return torch.cat((value[..., :1], rotated.flatten(start_dim=-2)), dim=-1)


class ProjectiveFourierAttention(nn.Module):
    """Causal Hermitian attention with exact C257 relative-position rotary."""

    def __init__(self, config: ProjectiveFourierConfig) -> None:
        super().__init__()
        self.config = config
        self.head_bins = config.attention_bins // config.attention_heads
        self.qkv = nn.Linear(
            config.real_dimensions, 6 * config.attention_bins, bias=False
        )
        self.output = nn.Linear(
            2 * config.attention_bins, config.real_dimensions, bias=False
        )

    def forward(
        self, value: Tensor
    ) -> tuple[Tensor, ProjectiveFourierAttentionTelemetry]:
        config = self.config
        _require_state(value, "projective attention input")
        batch, length = value.shape[:2]
        qkv = self.qkv(value).reshape(
            batch,
            length,
            3,
            config.attention_heads,
            self.head_bins,
            2,
        )
        query, key, transported = qkv.unbind(dim=2)
        rotor = root257_position_rotors(
            length,
            config.attention_bins,
            dtype=value.dtype,
            device=value.device,
        ).reshape(
            1,
            length,
            config.attention_heads,
            self.head_bins,
            2,
        )
        query = paired_multiply(query, rotor).transpose(1, 2)
        key = paired_multiply(key, rotor).transpose(1, 2)
        transported = transported.transpose(1, 2)
        score = torch.einsum("bhidc,bhjdc->bhij", query, key) / math.sqrt(
            2.0 * self.head_bins
        )
        forbidden = torch.ones(
            length, length, dtype=torch.bool, device=value.device
        ).triu(diagonal=1)
        score = score.masked_fill(forbidden[None, None], float("-inf"))
        weights = torch.softmax(score.float(), dim=-1).to(dtype=value.dtype)
        attended = torch.einsum("bhij,bhjdc->bhidc", weights, transported)
        joined = attended.transpose(1, 2).reshape(
            batch, length, 2 * config.attention_bins
        )
        probability_floor = torch.finfo(weights.dtype).tiny
        entropy = -(
            weights.float() * torch.log(weights.float().clamp_min(probability_floor))
        ).sum(dim=-1)
        return self.output(joined), ProjectiveFourierAttentionTelemetry(entropy.mean())


class ProjectiveRadialPhaseFeedForward(nn.Module):
    """Hybrid feed-forward map with radial gates and doubled-phase torque."""

    def __init__(self, config: ProjectiveFourierConfig) -> None:
        super().__init__()
        dimensions = config.real_dimensions
        hidden = config.hidden_bins
        self.content = nn.Linear(dimensions, 2 * hidden, bias=False)
        self.phase_field = nn.Linear(dimensions, 2 * hidden, bias=False)
        self.radius_gate = nn.Linear(PROJECTIVE_FOURIER_BINS, hidden)
        self.radius_turn_gate = nn.Linear(PROJECTIVE_FOURIER_BINS, hidden)
        self.reference_phase_gate = nn.Linear(dimensions, hidden, bias=False)
        self.max_turn = nn.Parameter(torch.full((hidden,), 0.25))
        self.output = nn.Linear(2 * hidden, dimensions, bias=False)
        self.hidden_bins = hidden

    def forward(self, value: Tensor) -> Tensor:
        _require_state(value, "projective feed-forward input")
        content = self.content(value).reshape(*value.shape[:-1], self.hidden_bins, 2)
        content_phase = paired_phase_evidence(content)
        field = self.phase_field(value).reshape(*value.shape[:-1], self.hidden_bins, 2)
        torque = (
            content_phase[..., 0] * field[..., 1]
            - content_phase[..., 1] * field[..., 0]
        )
        spectrum_radius = paired_radius(projective_spectrum(value))
        radial_features = torch.log1p(
            torch.cat((value[..., :1].abs(), spectrum_radius), dim=-1)
        )
        radius_turn = torch.sigmoid(self.radius_turn_gate(radial_features))
        delta = math.pi * torch.tanh(self.max_turn) * radius_turn * torch.tanh(torque)
        radial_gate = torch.sigmoid(
            self.radius_gate(radial_features) + self.reference_phase_gate(value)
        )
        activated = paired_rotate(content * radial_gate[..., None], delta)
        return self.output(activated.flatten(start_dim=-2))


class ProjectiveFourierBlock(nn.Module):
    """One fully doubled-projective block over the exact hybrid Fourier state."""

    def __init__(self, config: ProjectiveFourierConfig) -> None:
        super().__init__()
        self.phase_coupling = ProjectivePhaseCoupling()
        self.norm1 = ProjectiveHybridRMSNorm()
        self.attention = ProjectiveFourierAttention(config)
        self.norm2 = ProjectiveHybridRMSNorm()
        self.feed_forward = ProjectiveRadialPhaseFeedForward(config)

    def forward(self, value: Tensor) -> Tensor:
        value = self.phase_coupling(value)
        attended, _ = self.attention(self.norm1(value))
        value = value + attended
        return value + self.feed_forward(self.norm2(value))

    def attention_residual_output(self, value: Tensor) -> Tensor:
        """Return this block's attention-layer output f_l(h_l) for AttnRes."""

        transformed = self.phase_coupling(value)
        attended, _ = self.attention(self.norm1(transformed))
        return transformed - value + attended

    def feed_forward_output(self, value: Tensor) -> Tensor:
        """Return this block's feed-forward-layer output f_l(h_l)."""

        return self.feed_forward(self.norm2(value))


class TwoBackConvexSkip(nn.Module):
    """Two free logits define current, one-back, and two-back convex weights."""

    back_logits: nn.Parameter

    def __init__(self, initial_mass: float) -> None:
        super().__init__()
        if not math.isfinite(initial_mass) or not 0.0 < initial_mass < 1.0:
            raise ValueError("two-back skip mass must lie strictly in (0, 1)")
        initial_back_weight = 0.5 * initial_mass
        back_logit = math.log(initial_back_weight / (1.0 - initial_mass))
        self.back_logits = nn.Parameter(
            torch.full((2,), back_logit, dtype=torch.float32)
        )

    def weights(self) -> Tensor:
        reference = torch.zeros(1, device=self.back_logits.device)
        return torch.softmax(torch.cat((reference, self.back_logits)), dim=0)

    def forward(self, current: Tensor, one_back: Tensor, two_back: Tensor) -> Tensor:
        _require_state(current, "current residual")
        if current.shape != one_back.shape or current.shape != two_back.shape:
            raise ValueError("two-back residual states must have identical shapes")
        weights = self.weights()
        return weights[0] * current + weights[1] * one_back + weights[2] * two_back


class ProjectiveBlockAttnRes(nn.Module):
    """One content-dependent softmax mixer over the residual depth axis."""

    query: nn.Parameter

    def __init__(self) -> None:
        super().__init__()
        self.norm = ProjectiveHybridRMSNorm()
        self.query = nn.Parameter(torch.zeros(PROJECTIVE_FOURIER_REAL_DIMENSIONS))

    def forward(
        self, completed: tuple[Tensor, ...], partial: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        if not completed:
            raise ValueError("Block AttnRes requires the token embedding source")
        sources = (*completed, partial) if partial is not None else completed
        reference_shape = sources[0].shape
        if any(source.shape != reference_shape for source in sources):
            raise ValueError("Block AttnRes sources must have identical shapes")
        if len(reference_shape) != 3:
            raise ValueError(
                "Block AttnRes sources must have shape [batch, token, 257]"
            )
        values = torch.stack(sources, dim=0)
        keys = self.norm(values)
        logits = torch.einsum("d,nbtd->nbt", self.query, keys)
        weights = torch.softmax(logits.float(), dim=0).to(dtype=values.dtype)
        mixed = torch.einsum("nbt,nbtd->btd", weights, values)
        return mixed, weights

    def query_l1(self) -> Tensor:
        """Mean absolute pressure on the learned real depth covector."""

        return self.query.abs().mean()


class ProjectiveBlockAttnResStack(nn.Module):
    """Paper-style Block AttnRes mixers for every sublayer and final output."""

    def __init__(self, layers: int, block_size: int) -> None:
        super().__init__()
        sublayers = 2 * layers
        self.block_size = block_size
        self.completed_block_count = math.ceil(sublayers / block_size)
        self.sublayer_mixers = nn.ModuleList(
            ProjectiveBlockAttnRes() for _ in range(sublayers)
        )
        self.final_mixer = ProjectiveBlockAttnRes()

    def query_l1(self) -> Tensor:
        mixers = tuple(
            cast(ProjectiveBlockAttnRes, mixer) for mixer in self.sublayer_mixers
        )
        queries = tuple(mixer.query for mixer in (*mixers, self.final_mixer))
        return torch.cat(cast(tuple[Tensor, ...], queries)).abs().mean()


class ProjectiveFourierReadout(nn.Module):
    """Tied non-DC Fourier decoder leaving k=0 as an exact signal sink."""

    prototype_codebook: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.query = PairedComplexLinear(
            ROOT257_POSITIVE_FREQUENCIES, ROOT257_POSITIVE_FREQUENCIES
        )
        nn.init.normal_(self.query.weight_real, std=1.0e-3)
        nn.init.normal_(self.query.weight_imaginary, std=1.0e-3)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(4.0)))
        self.register_buffer(
            "prototype_codebook",
            root257_half_spectrum_projective_codebook(
                include_null=False, dtype=torch.float32
            )[:, 1:].reshape(256, ROOT257_POSITIVE_FREQUENCIES, 2),
            persistent=True,
        )

    def forward(
        self, value: Tensor
    ) -> tuple[ByteCategoricalLogits, PrimePhaseReadoutTelemetry]:
        query = self.query(projective_spectrum(value))
        prototype = self.prototype_codebook.to(dtype=value.dtype)
        correlation = torch.einsum("...dc,vdc->...v", query, prototype)
        scale = self.logit_scale.exp().clamp(max=100.0)
        logits = scale * correlation / math.sqrt(ROOT257_MODULUS - 1)
        probabilities = torch.softmax(logits.float(), dim=-1)
        entropy = -(probabilities * torch.log(probabilities.clamp_min(1.0e-30))).sum(
            dim=-1
        )
        radii = paired_radius(query)
        zero = logits.new_zeros(())
        telemetry = PrimePhaseReadoutTelemetry(
            radii.mean(),
            zero,
            scale,
            logits.float().square().mean().sqrt(),
            entropy.mean(),
            scale,
        )
        return ByteCategoricalLogits(logits), telemetry


class ProjectiveFourierLanguageModel(nn.Module):
    """Strict half-prime C257 byte model with a real DC residual sink."""

    token_codebook: Tensor

    def __init__(
        self, config: ProjectiveFourierConfig = DEFAULT_PROJECTIVE_FOURIER_CONFIG
    ) -> None:
        super().__init__()
        self.config = config
        self.register_buffer(
            "token_codebook",
            root257_half_spectrum_projective_codebook(
                include_null=False, dtype=torch.float32
            ),
            persistent=True,
        )
        self.blocks = nn.ModuleList(
            ProjectiveFourierBlock(config) for _ in range(config.layers)
        )
        self.two_back_skip: TwoBackConvexSkip | None = (
            TwoBackConvexSkip(config.initial_two_back_mass)
            if config.two_back_skip
            else None
        )
        self.block_attn_res: ProjectiveBlockAttnResStack | None = (
            ProjectiveBlockAttnResStack(config.layers, config.attn_res_block_size)
            if config.block_attn_res
            else None
        )
        self.final_norm = ProjectiveFourierFinalNorm()
        self.output = ProjectiveFourierReadout()

    def embed(self, tokens: Tensor) -> Tensor:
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
        return self.token_codebook[tokens.to(torch.int64)]

    def forward(
        self,
        tokens: Tensor,
        input_facts: TokenInputFacts,
        sequence_position: LayerSequencePosition,
    ) -> ProjectiveFourierPrediction:
        # The strict candidate deliberately excludes inherited non-prime
        # semantic/open-arc embeddings.  The common signature permits reuse of
        # source-matched corpus batches without granting those facts a lane.
        del input_facts, sequence_position
        return self.forward_bytes(tokens)

    def forward_bytes(self, tokens: Tensor) -> ProjectiveFourierPrediction:
        """Evaluate the strict candidate without constructing ignored side facts."""

        state = self.embed(tokens)
        if self.block_attn_res is not None:
            return self._forward_bytes_block_attn_res(state)
        radial_penalty = state.new_zeros(())
        one_back: Tensor | None = None
        two_back: Tensor | None = None
        for module in self.blocks:
            if not isinstance(module, ProjectiveFourierBlock):
                raise TypeError("projective model contains a non-projective block")
            current = state
            if (
                self.two_back_skip is not None
                and one_back is not None
                and two_back is not None
            ):
                state = self.two_back_skip(state, one_back, two_back)
            state = module(state)
            radial_penalty = radial_penalty + informative_radial_group_l1(state)
            two_back = one_back
            one_back = current
        radial_penalty = radial_penalty / len(self.blocks)
        byte, telemetry = self.output(self.final_norm(state))
        return ProjectiveFourierPrediction(
            byte, telemetry, radial_penalty, state.new_zeros(())
        )

    def _forward_bytes_block_attn_res(
        self, embedding: Tensor
    ) -> ProjectiveFourierPrediction:
        controller = self.block_attn_res
        if controller is None:
            raise RuntimeError("Block AttnRes controller is absent")
        completed: tuple[Tensor, ...] = (embedding,)
        partial: Tensor | None = None
        sublayers_in_block = 0
        radial_penalty = embedding.new_zeros(())
        mixer_index = 0

        for module in self.blocks:
            if not isinstance(module, ProjectiveFourierBlock):
                raise TypeError("projective model contains a non-projective block")

            attention_mixer = cast(
                ProjectiveBlockAttnRes, controller.sublayer_mixers[mixer_index]
            )
            attention_input, _ = attention_mixer(completed, partial)
            mixer_index += 1
            attention_output = module.attention_residual_output(attention_input)
            partial = (
                attention_output if partial is None else partial + attention_output
            )
            sublayers_in_block += 1

            feed_forward_mixer = cast(
                ProjectiveBlockAttnRes, controller.sublayer_mixers[mixer_index]
            )
            feed_forward_input, _ = feed_forward_mixer(completed, partial)
            mixer_index += 1
            feed_forward_output = module.feed_forward_output(feed_forward_input)
            partial = partial + feed_forward_output
            sublayers_in_block += 1

            if sublayers_in_block == controller.block_size:
                completed = (*completed, cast(Tensor, partial))
                partial = None
                sublayers_in_block = 0
                radial_source = completed[-1]
            else:
                radial_source = partial
            radial_penalty = radial_penalty + informative_radial_group_l1(radial_source)

        if partial is not None:
            completed = (*completed, partial)
        state, _ = controller.final_mixer(completed, None)
        radial_penalty = radial_penalty / len(self.blocks)
        byte, telemetry = self.output(self.final_norm(state))
        return ProjectiveFourierPrediction(
            byte, telemetry, radial_penalty, controller.query_l1()
        )
