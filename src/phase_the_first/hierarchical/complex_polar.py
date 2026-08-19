# pyright: strict

"""Native complex/polar state operations and gauge-aware neural operators.

Author: Carter Schonwald
Provenance: extracted without numerical changes from ``hierarchical/suite.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Establish deterministic CUDA environment policy before importing Torch.
# isort: off
from .runtime import (
    complex_to_paired_real,
    floored_sqrt_from_squared_norm,
    paired_real_to_complex,
    unit_complex_from_angle,
)
# isort: on

import torch
from torch import Tensor, nn
from torch.nn import functional as F

__all__ = (
    "DEFAULT_PHASE_APEX_POLICY",
    "TAU",
    "ComplexLinear",
    "ComplexPolarTensor",
    "DiagonalUnitaryGauge",
    "PhaseApexPolicy",
    "PolarHiddenState",
    "PolarPhaseCoupling",
    "PolarRMSNorm",
    "ProjectiveTokenState",
    "ReferenceGaugeReadout",
    "TensorDistribution",
    "TokenReadoutState",
    "fubini_study_affinity",
)

TAU = 2.0 * math.pi


@dataclass(frozen=True)
class TokenReadoutState:
    normalized_hidden: Tensor
    log_rms_magnitude: Tensor

    @classmethod
    def from_hidden(
        cls, raw_hidden: Tensor, normalized_hidden: Tensor
    ) -> TokenReadoutState:
        if raw_hidden.shape != normalized_hidden.shape:
            raise ValueError(
                f"readout shape mismatch: {raw_hidden.shape} != "
                f"{normalized_hidden.shape}"
            )
        rms = floored_sqrt_from_squared_norm(
            raw_hidden.square().mean(dim=-1, keepdim=True)
        )
        return cls(normalized_hidden, rms.log())


@dataclass(frozen=True)
class ProjectiveTokenState:
    """A unit complex ray representative with an attached common magnitude."""

    ray: Tensor
    log_magnitude: Tensor

    @classmethod
    def from_paired_real(
        cls, paired_real: Tensor, log_magnitude: Tensor | None = None
    ) -> ProjectiveTokenState:
        z = paired_real_to_complex(paired_real)
        magnitude = floored_sqrt_from_squared_norm(
            z.abs().square().sum(dim=-1, keepdim=True)
        )
        attached = magnitude.log() if log_magnitude is None else log_magnitude
        expected_shape = (*z.shape[:-1], 1)
        if attached.shape != expected_shape:
            raise ValueError(
                f"attached magnitude shape {attached.shape} != {expected_shape}"
            )
        return cls(z / magnitude, attached)

    def to_paired_real(self) -> Tensor:
        return complex_to_paired_real(self.ray * self.log_magnitude.exp())


@dataclass(frozen=True)
class PolarHiddenState:
    """Unit complex direction plus enough attached magnitude to reconstruct x."""

    ray: Tensor
    log_rms_magnitude: Tensor

    @classmethod
    def from_paired_real(cls, paired_real: Tensor) -> PolarHiddenState:
        z = paired_real_to_complex(paired_real)
        safe_l2_magnitude = floored_sqrt_from_squared_norm(
            z.abs().square().sum(dim=-1, keepdim=True)
        )
        real_width = paired_real.shape[-1]
        log_rms_magnitude = (safe_l2_magnitude / math.sqrt(real_width)).log()
        return cls(z / safe_l2_magnitude, log_rms_magnitude)

    def to_paired_real(self) -> Tensor:
        real_width = 2 * self.ray.shape[-1]
        l2_magnitude = self.log_rms_magnitude.exp() * math.sqrt(real_width)
        return complex_to_paired_real(self.ray * l2_magnitude)


@dataclass(frozen=True)
class TensorDistribution:
    mean: float
    standard_deviation: float
    minimum: float
    maximum: float

    @classmethod
    def from_tensor(cls, value: Tensor) -> TensorDistribution:
        detached = value.detach().float()
        return cls(
            float(detached.mean()),
            float(detached.std(unbiased=False)),
            float(detached.min()),
            float(detached.max()),
        )

    def payload(self) -> dict[str, float]:
        return {
            "mean": self.mean,
            "standard_deviation": self.standard_deviation,
            "minimum": self.minimum,
            "maximum": self.maximum,
        }


def fubini_study_affinity(
    hidden: ProjectiveTokenState, prototypes: ProjectiveTokenState
) -> Tensor:
    """Squared Hermitian affinity, invariant to either ray's global phase."""
    if prototypes.ray.ndim != 2:
        raise ValueError("prototype rays must have shape [vocab, complex_width]")
    if hidden.ray.shape[-1] != prototypes.ray.shape[-1]:
        raise ValueError("hidden and prototype complex widths differ")
    inner = torch.einsum("...d,vd->...v", hidden.ray.conj(), prototypes.ray)
    return inner.abs().square()


@dataclass(frozen=True, slots=True)
class PhaseApexPolicy:
    """Dtype-relative phase-inert core and smooth evidence annulus."""

    inner_epsilon_power: float = 1.0
    outer_epsilon_power: float = 0.5

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.inner_epsilon_power)
            or not math.isfinite(self.outer_epsilon_power)
            or self.inner_epsilon_power <= self.outer_epsilon_power
            or self.outer_epsilon_power <= 0
        ):
            raise ValueError("phase-evidence powers require inner > outer > zero")


DEFAULT_PHASE_APEX_POLICY = PhaseApexPolicy()


@dataclass(frozen=True, slots=True)
class ComplexPolarTensor:
    """Lossless complex value plus an additive phase-reliability envelope."""

    value: Tensor
    variation_radius: Tensor

    def __post_init__(self) -> None:
        if not torch.is_complex(self.value):
            raise TypeError("complex-polar state requires a complex tensor")
        if torch.is_complex(self.variation_radius):
            raise TypeError("complex-polar variation radius must be real")
        if self.value.shape != self.variation_radius.shape:
            raise ValueError(
                "complex-polar value/variation shape mismatch: "
                f"{self.value.shape} != {self.variation_radius.shape}"
            )

    @classmethod
    def from_complex(cls, value: Tensor) -> ComplexPolarTensor:
        if not torch.is_complex(value):
            raise TypeError("complex-polar state requires a complex tensor")
        return cls(value, value.abs())

    @classmethod
    def from_polar(cls, radius: Tensor, phase: Tensor) -> ComplexPolarTensor:
        if radius.shape != phase.shape:
            raise ValueError(f"polar shape mismatch: {radius.shape} != {phase.shape}")
        if torch.is_complex(radius) or torch.is_complex(phase):
            raise TypeError("polar radius and phase must be real tensors")
        return cls(torch.polar(radius, phase), radius)

    @classmethod
    def from_paired_real(cls, value: Tensor) -> ComplexPolarTensor:
        return cls.from_complex(paired_real_to_complex(value))

    @property
    def radius(self) -> Tensor:
        return self.value.abs()

    def diagnostic_phase(self) -> Tensor:
        """Return a detached chart angle; model code must use `phase_evidence`."""
        return torch.angle(self.value.detach())

    def to_complex(self) -> Tensor:
        return self.value

    def to_paired_real(self) -> Tensor:
        return complex_to_paired_real(self.value)

    def rotate(self, angle: Tensor) -> ComplexPolarTensor:
        try:
            return ComplexPolarTensor(
                self.value * unit_complex_from_angle(angle), self.variation_radius
            )
        except RuntimeError as error:
            raise ValueError("phase rotation does not broadcast over lanes") from error

    def scale(self, factor: Tensor) -> ComplexPolarTensor:
        """Real lane scaling; negative factors perform the exact half-turn."""
        try:
            return ComplexPolarTensor(
                self.value * factor, self.variation_radius * factor.abs()
            )
        except RuntimeError as error:
            raise ValueError("polar scale does not broadcast over lanes") from error

    def add(
        self,
        other: ComplexPolarTensor,
    ) -> ComplexPolarTensor:
        """Associative value/envelope addition without modifying the complex sum."""
        if self.value.shape != other.value.shape:
            raise ValueError(
                f"polar add shape mismatch: {self.value.shape} != {other.value.shape}"
            )
        return ComplexPolarTensor(
            self.value + other.value,
            self.variation_radius + other.variation_radius,
        )

    def phase_evidence(self, policy: PhaseApexPolicy | None = None) -> Tensor:
        """Equivariant evidence gated by cancellation reliability and lane radius."""
        if policy is None:
            inner_epsilon_power = 1.0
            outer_epsilon_power = 0.5
        else:
            inner_epsilon_power = policy.inner_epsilon_power
            outer_epsilon_power = policy.outer_epsilon_power
        radius = self.radius
        epsilon = torch.finfo(radius.dtype).eps
        inner_ratio = epsilon**inner_epsilon_power
        outer_ratio = epsilon**outer_epsilon_power
        reliability_ratio = torch.where(
            self.variation_radius > 0,
            radius / self.variation_radius.clamp_min(torch.finfo(radius.dtype).tiny),
            torch.zeros_like(radius),
        )
        envelope_mean_square = self.variation_radius.square().mean(dim=-1, keepdim=True)
        token_envelope_scale = torch.where(
            envelope_mean_square > 0,
            torch.sqrt(envelope_mean_square.clamp_min(torch.finfo(radius.dtype).tiny)),
            torch.zeros_like(envelope_mean_square),
        )
        radial_ratio = torch.where(
            token_envelope_scale > 0,
            radius / token_envelope_scale.clamp_min(torch.finfo(radius.dtype).tiny),
            torch.zeros_like(radius),
        )
        reliability_transition = (
            (reliability_ratio - inner_ratio) / (outer_ratio - inner_ratio)
        ).clamp(0.0, 1.0)
        radial_transition = (
            (radial_ratio - inner_ratio) / (outer_ratio - inner_ratio)
        ).clamp(0.0, 1.0)
        reliability_confidence = reliability_transition.pow(3) * (
            reliability_transition * (reliability_transition * 6.0 - 15.0) + 10.0
        )
        radial_confidence = radial_transition.pow(3) * (
            radial_transition * (radial_transition * 6.0 - 15.0) + 10.0
        )
        safe_evidence_scale = torch.where(
            token_envelope_scale > 0,
            token_envelope_scale,
            torch.ones_like(token_envelope_scale),
        )
        return (
            reliability_confidence
            * radial_confidence
            * self.value
            / safe_evidence_scale
        )


class ComplexLinear(nn.Module):
    """Bias-free complex-linear map; unlike paired-real Linear, it preserves i."""

    weight_real: nn.Parameter
    weight_imag: nn.Parameter

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.weight_real = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_imag = nn.Parameter(torch.empty(out_features, in_features))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight_real, std=0.02)
        nn.init.normal_(self.weight_imag, std=0.02)

    def forward(self, value: Tensor) -> Tensor:
        if not torch.is_complex(value):
            raise TypeError("ComplexLinear requires a complex tensor")
        return torch.complex(
            F.linear(value.real, self.weight_real)
            - F.linear(value.imag, self.weight_imag),
            F.linear(value.real, self.weight_imag)
            + F.linear(value.imag, self.weight_real),
        )

    def forward_state(self, state: ComplexPolarTensor) -> ComplexPolarTensor:
        """Apply the map and propagate a triangle-inequality magnitude envelope."""
        value = self(state.value)
        weight_magnitude = torch.complex(self.weight_real, self.weight_imag).abs()
        envelope = F.linear(state.variation_radius, weight_magnitude)
        return ComplexPolarTensor(value, envelope)


class PolarRMSNorm(nn.Module):
    """RMS normalization with one signed gain per complex lane."""

    gain: nn.Parameter

    def __init__(self, complex_width: int) -> None:
        super().__init__()
        self.gain = nn.Parameter(torch.ones(complex_width))

    def forward(self, state: ComplexPolarTensor) -> ComplexPolarTensor:
        real_rms = torch.sqrt(
            state.radius.square().sum(dim=-1, keepdim=True)
            / (2 * state.radius.shape[-1])
            + 1e-8
        )
        return state.scale(self.gain / real_rms)


class DiagonalUnitaryGauge(nn.Module):
    """Learned per-lane phase calibration with exact radius preservation."""

    phase_offset: nn.Parameter

    def __init__(self, complex_width: int) -> None:
        super().__init__()
        self.phase_offset = nn.Parameter(torch.zeros(complex_width))

    def forward(self, state: ComplexPolarTensor) -> ComplexPolarTensor:
        return state.rotate(self.phase_offset)


class PolarPhaseCoupling(nn.Module):
    """Gauge-equivariant nonlinear phase interaction retaining every radius."""

    def __init__(self, complex_width: int) -> None:
        super().__init__()
        self.field = ComplexLinear(complex_width, complex_width)
        self.log_strength = nn.Parameter(torch.full((complex_width,), -1.5))
        self.max_turn = nn.Parameter(torch.full((complex_width,), 0.25))

    def forward(self, state: ComplexPolarTensor) -> ComplexPolarTensor:
        phase_signal = state.phase_evidence()
        field = self.field(phase_signal)
        torque = (phase_signal.conj() * field).imag
        delta = (
            math.pi
            * torch.tanh(self.max_turn)
            * torch.sigmoid(self.log_strength)
            * torch.tanh(torque)
        )
        return state.rotate(delta)


class ReferenceGaugeReadout(nn.Module):
    """Real features measured in the explicitly chosen complex coordinate frame."""

    def __init__(self, complex_width: int, out_features: int) -> None:
        super().__init__()
        self.weight_real = nn.Parameter(torch.empty(out_features, complex_width))
        self.weight_imag = nn.Parameter(torch.empty(out_features, complex_width))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight_real, std=0.02)
        nn.init.normal_(self.weight_imag, std=0.02)

    def forward(self, state: ComplexPolarTensor) -> Tensor:
        value = state.to_complex()
        return F.linear(value.real, self.weight_real) + F.linear(
            value.imag, self.weight_imag
        )

    def forward_phase(self, state: ComplexPolarTensor) -> Tensor:
        """Read phase relative to the distinguished all-zero angle tuple."""
        phase_signal = state.phase_evidence()
        return F.linear(phase_signal.real, self.weight_real) + F.linear(
            phase_signal.imag, self.weight_imag
        )
