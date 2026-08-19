# pyright: strict

"""Globally unit-normalized complex vectors and shared unitary rotations.

Author: Carter Schonwald
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

__all__ = (
    "ComplexLinearRetraction",
    "FixedUnitaryRotation",
    "LogScaledComplexVector",
    "NativeComplexLinear",
    "UnitComplexVector",
    "random_unitary_matrix",
    "sigmoid_from_log_scaled_real",
)


def sigmoid_from_log_scaled_real(significand: Tensor, log_scale: Tensor) -> Tensor:
    """Evaluate ``sigmoid(exp(log_scale) * significand)`` without overflow."""
    if torch.is_complex(significand) or torch.is_complex(log_scale):
        raise TypeError("log-scaled sigmoid requires real tensors")
    if significand.shape != log_scale.shape:
        raise ValueError("log-scaled sigmoid shapes differ")
    log_absolute = log_scale + torch.log(significand.abs())
    saturation_magnitude = torch.full_like(log_absolute, 80.0)
    bounded_magnitude = torch.exp(
        torch.minimum(log_absolute, torch.log(saturation_magnitude))
    )
    signed_value = torch.sign(significand) * bounded_magnitude
    return torch.sigmoid(signed_value)


def _canonical_complex_direction(value: Tensor, axis: int) -> Tensor:
    basis = torch.zeros(value.shape[axis], dtype=value.dtype, device=value.device)
    basis[0] = 1.0
    shape = [1] * value.ndim
    shape[axis] = value.shape[axis]
    return basis.reshape(shape).expand_as(value)


@dataclass(frozen=True, slots=True, init=False)
class LogScaledComplexVector:
    """A complex vector encoded as unit direction plus a real log norm.

    Zero has ``log_scale == -inf`` and the canonical first-basis direction.
    The direction is semantically ignored for zero but canonicalized so the
    representation itself has one stable value.
    """

    direction: Tensor
    log_scale: Tensor
    axis: int

    @classmethod
    def _from_canonical(
        cls, direction: Tensor, log_scale: Tensor, axis: int
    ) -> LogScaledComplexVector:
        instance = object.__new__(cls)
        object.__setattr__(instance, "direction", direction)
        object.__setattr__(instance, "log_scale", log_scale)
        object.__setattr__(instance, "axis", axis)
        return instance

    @classmethod
    def from_complex(cls, value: Tensor, *, axis: int = -1) -> LogScaledComplexVector:
        """Factor an ordinary complex vector into direction and log norm."""
        if not torch.is_complex(value):
            raise TypeError("log-scaled complex vector requires a complex tensor")
        if value.ndim == 0:
            raise ValueError("log-scaled complex vector requires at least one axis")
        canonical_axis = axis % value.ndim
        norm = cast(
            Tensor,
            torch.linalg.vector_norm(  # pyright: ignore[reportUnknownMemberType]
                value, dim=canonical_axis, keepdim=True
            ),
        )
        torch._assert_async(  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
            torch.all(torch.isfinite(norm)),
            "log-scaled complex input norm must be finite",
        )
        is_zero = norm == 0
        safe_norm = torch.where(is_zero, torch.ones_like(norm), norm)
        ordinary_direction = value / safe_norm
        canonical_direction = _canonical_complex_direction(value, canonical_axis)
        direction = torch.where(is_zero, canonical_direction, ordinary_direction)
        log_scale = torch.where(
            is_zero,
            torch.full_like(norm, float("-inf")),
            torch.log(safe_norm),
        )
        return cls._from_canonical(direction, log_scale, canonical_axis)

    @classmethod
    def from_unit_direction_and_log_scale(
        cls,
        direction: Tensor,
        log_scale: Tensor,
        *,
        axis: int = -1,
    ) -> LogScaledComplexVector:
        """Construct from an already-unit direction and finite or -inf scale."""
        if not torch.is_complex(direction):
            raise TypeError("log-scaled direction must be complex")
        if torch.is_complex(log_scale):
            raise TypeError("log scale must be real")
        canonical_axis = axis % direction.ndim
        expected_shape = list(direction.shape)
        expected_shape[canonical_axis] = 1
        if list(log_scale.shape) != expected_shape:
            raise ValueError(
                f"log-scale shape mismatch: {list(log_scale.shape)} != {expected_shape}"
            )
        valid_scale = torch.isfinite(log_scale) | torch.isneginf(log_scale)
        norm = cast(
            Tensor,
            torch.linalg.vector_norm(  # pyright: ignore[reportUnknownMemberType]
                direction, dim=canonical_axis, keepdim=True
            ),
        )
        torch._assert_async(  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
            torch.all(valid_scale & torch.isclose(norm, torch.ones_like(norm))),
            "log-scaled direction must be unit and scale finite or -inf",
        )
        is_zero = torch.isneginf(log_scale)
        canonical_direction = _canonical_complex_direction(direction, canonical_axis)
        return cls._from_canonical(
            torch.where(is_zero, canonical_direction, direction),
            log_scale,
            canonical_axis,
        )

    def to_complex(self) -> Tensor:
        """Materialize the Cartesian value when its scale is representable."""
        scale = torch.where(
            torch.isneginf(self.log_scale),
            torch.zeros_like(self.log_scale),
            torch.exp(self.log_scale),
        )
        return scale * self.direction

    def add(self, other: LogScaledComplexVector) -> LogScaledComplexVector:
        """Add with max-factored scales, without exponentiating absolute norms."""
        if self.axis != other.axis:
            raise ValueError("log-scaled addition axes differ")
        if self.direction.shape != other.direction.shape:
            raise ValueError("log-scaled addition direction shapes differ")
        if self.log_scale.shape != other.log_scale.shape:
            raise ValueError("log-scaled addition scale shapes differ")
        maximum = torch.maximum(self.log_scale, other.log_scale)
        finite_maximum = torch.isfinite(maximum)
        safe_maximum = torch.where(finite_maximum, maximum, torch.zeros_like(maximum))
        first_weight = torch.where(
            torch.isneginf(self.log_scale),
            torch.zeros_like(self.log_scale),
            torch.exp(self.log_scale - safe_maximum),
        )
        second_weight = torch.where(
            torch.isneginf(other.log_scale),
            torch.zeros_like(other.log_scale),
            torch.exp(other.log_scale - safe_maximum),
        )
        combined = first_weight * self.direction + second_weight * other.direction
        combined_norm = cast(
            Tensor,
            torch.linalg.vector_norm(  # pyright: ignore[reportUnknownMemberType]
                combined, dim=self.axis, keepdim=True
            ),
        )
        is_zero = combined_norm == 0
        safe_norm = torch.where(is_zero, torch.ones_like(combined_norm), combined_norm)
        direction = combined / safe_norm
        canonical_direction = _canonical_complex_direction(direction, self.axis)
        direction = torch.where(is_zero, canonical_direction, direction)
        log_scale = torch.where(
            is_zero,
            torch.full_like(maximum, float("-inf")),
            safe_maximum + torch.log(safe_norm),
        )
        return LogScaledComplexVector._from_canonical(direction, log_scale, self.axis)

    def linear(self, weight: Tensor) -> LogScaledComplexVector:
        """Apply a complex-linear map while retaining the coefficient in log space."""
        if not torch.is_complex(weight):
            raise TypeError("log-scaled complex linear weight must be complex")
        if weight.ndim != 2:
            raise ValueError("log-scaled complex linear weight must be a matrix")
        if self.direction.shape[self.axis] != weight.shape[1]:
            raise ValueError("log-scaled complex linear input width mismatch")
        direction_last = self.direction.movedim(self.axis, -1)
        mapped_last = F.linear(direction_last, weight)
        mapped = mapped_last.movedim(-1, self.axis)
        mapped_norm = cast(
            Tensor,
            torch.linalg.vector_norm(  # pyright: ignore[reportUnknownMemberType]
                mapped, dim=self.axis, keepdim=True
            ),
        )
        torch._assert_async(  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
            torch.all(torch.isfinite(mapped_norm)),
            "log-scaled complex linear direction norm must be finite",
        )
        is_zero = torch.isneginf(self.log_scale) | (mapped_norm == 0)
        safe_norm = torch.where(is_zero, torch.ones_like(mapped_norm), mapped_norm)
        output_direction = mapped / safe_norm
        canonical_direction = _canonical_complex_direction(output_direction, self.axis)
        output_direction = torch.where(is_zero, canonical_direction, output_direction)
        output_log_scale = torch.where(
            is_zero,
            torch.full_like(self.log_scale, float("-inf")),
            self.log_scale + torch.log(safe_norm),
        )
        return LogScaledComplexVector._from_canonical(
            output_direction, output_log_scale, self.axis
        )


@dataclass(frozen=True, slots=True, init=False)
class UnitComplexVector:
    """A native-complex tensor with unit L2 norm along one vector axis.

    Positive radial scale is absent from this state. Global complex phase is
    retained: ``u`` and ``exp(i theta) * u`` are different values.
    """

    value: Tensor
    axis: int

    @classmethod
    def _from_normalized(cls, value: Tensor, axis: int) -> UnitComplexVector:
        instance = object.__new__(cls)
        object.__setattr__(instance, "value", value)
        object.__setattr__(instance, "axis", axis)
        return instance

    @classmethod
    def from_complex(cls, value: Tensor, *, axis: int = -1) -> UnitComplexVector:
        """Discard positive scale and retain the unit direction of each vector."""
        if not torch.is_complex(value):
            raise TypeError("unit complex vector requires a complex tensor")
        if value.ndim == 0:
            raise ValueError("unit complex vector requires at least one axis")
        canonical_axis = axis % value.ndim
        squared_norm = value.abs().square().sum(dim=canonical_axis, keepdim=True)
        torch._assert_async(  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
            torch.all(torch.isfinite(squared_norm) & (squared_norm > 0)),
            "unit complex vector norm must be finite and nonzero",
        )
        normalized = value / torch.sqrt(squared_norm)
        return cls._from_normalized(normalized, canonical_axis)

    def add_and_retract(self, update: Tensor) -> UnitComplexVector:
        """Add in ambient complex space, then discard the sum's radial scale."""
        if not torch.is_complex(update):
            raise TypeError("unit complex residual update must be complex")
        if update.shape != self.value.shape:
            raise ValueError(
                f"unit complex residual shape mismatch: {update.shape} != "
                f"{self.value.shape}"
            )
        return UnitComplexVector.from_complex(self.value + update, axis=self.axis)


def random_unitary_matrix(
    complex_width: int,
    *,
    generator: torch.Generator,
    dtype: torch.dtype = torch.complex64,
    device: torch.device | str | None = None,
) -> Tensor:
    """Sample a Haar unitary by complex-Gaussian QR and phase correction.

    This is the complex analogue of TurboQuant v1's real Gaussian QR rotation.
    The caller owns the generator so one sampled matrix can be recorded and
    shared across every vector in a treatment.
    """
    if complex_width <= 0:
        raise ValueError("complex width must be positive")
    if dtype not in (torch.complex64, torch.complex128):
        raise TypeError("unitary matrix dtype must be complex64 or complex128")
    gaussian = torch.randn(
        complex_width,
        complex_width,
        dtype=dtype,
        device=device,
        generator=generator,
    )
    q, r = cast(
        tuple[Tensor, Tensor],
        torch.linalg.qr(gaussian),  # pyright: ignore[reportUnknownMemberType]
    )
    diagonal = torch.diagonal(r)
    diagonal_magnitude = diagonal.abs()
    if bool(torch.any(diagonal_magnitude == 0)):
        raise RuntimeError("Gaussian QR produced a singular matrix")
    diagonal_phase = diagonal / diagonal_magnitude
    return q * diagonal_phase.unsqueeze(0)


class FixedUnitaryRotation(nn.Module):
    """Apply one shared matrix as ``u' = Q u`` along the state's vector axis."""

    matrix: Tensor

    def __init__(self, matrix: Tensor) -> None:
        super().__init__()
        if not torch.is_complex(matrix):
            raise TypeError("unitary rotation requires a complex matrix")
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("unitary rotation matrix must be square")
        identity = torch.eye(matrix.shape[0], dtype=matrix.dtype, device=matrix.device)
        tolerance = 2e-5 if matrix.dtype == torch.complex64 else 1e-12
        if not torch.allclose(
            matrix.mH @ matrix,
            identity,
            rtol=tolerance,
            atol=tolerance,
        ):
            raise ValueError("matrix is not unitary")
        self.register_buffer("matrix", matrix.detach().clone())

    def rotate_tensor(self, value: Tensor, *, axis: int = -1) -> Tensor:
        """Rotate a complex tensor without changing or inventing a scale policy."""
        if not torch.is_complex(value):
            raise TypeError("unitary rotation requires a complex tensor")
        canonical_axis = axis % value.ndim
        if value.shape[canonical_axis] != self.matrix.shape[1]:
            raise ValueError(
                "unitary width does not match vector axis: "
                f"{self.matrix.shape[1]} != {value.shape[canonical_axis]}"
            )
        vector_last = value.movedim(canonical_axis, -1)
        rotated_last = F.linear(vector_last, self.matrix)
        return rotated_last.movedim(-1, canonical_axis)

    def forward(self, state: UnitComplexVector) -> UnitComplexVector:
        rotated = self.rotate_tensor(state.value, axis=state.axis)
        return UnitComplexVector.from_complex(rotated, axis=state.axis)


class NativeComplexLinear(nn.Module):
    """Bias-free native-complex map with output-row weight storage."""

    weight: nn.Parameter

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("native complex linear widths must be positive")
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, dtype=torch.complex64)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        standard_deviation = 1.0 / math.sqrt(2.0 * self.in_features)
        nn.init.normal_(self.weight.real, std=standard_deviation)
        nn.init.normal_(self.weight.imag, std=standard_deviation)

    def forward(self, value: Tensor) -> Tensor:
        if not torch.is_complex(value):
            raise TypeError("NativeComplexLinear requires a complex tensor")
        if value.shape[-1] != self.in_features:
            raise ValueError(
                "native complex linear input width mismatch: "
                f"{value.shape[-1]} != {self.in_features}"
            )
        return F.linear(value, self.weight)


class ComplexLinearRetraction(nn.Module):
    """Compute ``W u`` in complex space and retract each result to unit norm."""

    weight: nn.Parameter

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("complex linear widths must be positive")
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, dtype=torch.complex64)
        )
        standard_deviation = 1.0 / math.sqrt(2.0 * in_features)
        nn.init.normal_(self.weight.real, std=standard_deviation)
        nn.init.normal_(self.weight.imag, std=standard_deviation)

    def forward(self, state: UnitComplexVector) -> UnitComplexVector:
        if state.value.shape[state.axis] != self.weight.shape[1]:
            raise ValueError(
                "complex linear width does not match vector axis: "
                f"{self.weight.shape[1]} != {state.value.shape[state.axis]}"
            )
        vector_last = state.value.movedim(state.axis, -1)
        mapped_last = F.linear(vector_last, self.weight)
        mapped = mapped_last.movedim(-1, state.axis)
        return UnitComplexVector.from_complex(mapped, axis=state.axis)
