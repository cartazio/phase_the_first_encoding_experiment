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
    if not significand.is_floating_point() or not log_scale.is_floating_point():
        raise TypeError("log-scaled sigmoid requires floating-point tensors")
    finfo = torch.finfo(significand.dtype)
    log_absolute = torch.log(significand.abs().clamp_min(finfo.tiny))
    saturation_scale_limit = math.log(80.0) - log_absolute
    finite_scale_limit = torch.full_like(log_scale, math.log(finfo.max) - 1.0)
    bounded_log_scale = torch.minimum(
        log_scale, torch.minimum(saturation_scale_limit, finite_scale_limit)
    )
    return torch.sigmoid(significand * torch.exp(bounded_log_scale))


def _canonical_complex_direction(value: Tensor, axis: int) -> Tensor:
    basis = torch.zeros(value.shape[axis], dtype=value.dtype, device=value.device)
    basis[0] = 1.0
    shape = [1] * value.ndim
    shape[axis] = value.shape[axis]
    return basis.reshape(shape).expand_as(value)


@dataclass(frozen=True, slots=True, init=False)
class LogScaledComplexVector:
    """A complex vector encoded as unit direction plus a real log norm.

    Zero is ``log_scale == -inf`` with a canonical first-basis direction.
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
        direction = value / safe_norm
        direction = torch.where(
            is_zero, _canonical_complex_direction(value, canonical_axis), direction
        )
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
        norm = cast(
            Tensor,
            torch.linalg.vector_norm(  # pyright: ignore[reportUnknownMemberType]
                direction, dim=canonical_axis, keepdim=True
            ),
        )
        valid_scale = torch.isfinite(log_scale) | torch.isneginf(log_scale)
        torch._assert_async(  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
            torch.all(valid_scale & torch.isclose(norm, torch.ones_like(norm))),
            "log-scaled direction must be unit and scale finite or -inf",
        )
        is_zero = torch.isneginf(log_scale)
        return cls._from_canonical(
            torch.where(
                is_zero,
                _canonical_complex_direction(direction, canonical_axis),
                direction,
            ),
            log_scale,
            canonical_axis,
        )

    def to_complex(self) -> Tensor:
        scale = torch.where(
            torch.isneginf(self.log_scale),
            torch.zeros_like(self.log_scale),
            torch.exp(self.log_scale),
        )
        return scale * self.direction

    def add(self, other: LogScaledComplexVector) -> LogScaledComplexVector:
        if self.axis != other.axis:
            raise ValueError("log-scaled addition axes differ")
        if self.direction.shape != other.direction.shape:
            raise ValueError("log-scaled addition direction shapes differ")
        maximum = torch.maximum(self.log_scale, other.log_scale)
        safe_maximum = torch.where(
            torch.isfinite(maximum), maximum, torch.zeros_like(maximum)
        )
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
        direction = torch.where(
            is_zero,
            _canonical_complex_direction(combined, self.axis),
            combined / safe_norm,
        )
        log_scale = torch.where(
            is_zero,
            torch.full_like(maximum, float("-inf")),
            safe_maximum + torch.log(safe_norm),
        )
        return LogScaledComplexVector._from_canonical(direction, log_scale, self.axis)

    def linear(self, weight: Tensor) -> LogScaledComplexVector:
        if not torch.is_complex(weight) or weight.ndim != 2:
            raise TypeError("log-scaled complex linear weight must be a matrix")
        if self.direction.shape[self.axis] != weight.shape[1]:
            raise ValueError("log-scaled complex linear input width mismatch")
        direction_last = self.direction.movedim(self.axis, -1)
        mapped = F.linear(direction_last, weight).movedim(-1, self.axis)
        local = LogScaledComplexVector.from_complex(mapped, axis=self.axis)
        output_scale = local.log_scale + self.log_scale
        output_scale = torch.where(
            torch.isneginf(local.log_scale) | torch.isneginf(self.log_scale),
            torch.full_like(output_scale, float("-inf")),
            output_scale,
        )
        return LogScaledComplexVector.from_unit_direction_and_log_scale(
            local.direction, output_scale, axis=self.axis
        )

    def scale(self, gain: float) -> LogScaledComplexVector:
        if not math.isfinite(gain) or gain <= 0:
            raise ValueError("log-scaled gain must be finite and positive")
        return LogScaledComplexVector._from_canonical(
            self.direction, self.log_scale + math.log(gain), self.axis
        )

    def scale_nonnegative(self, gain: Tensor) -> LogScaledComplexVector:
        if torch.is_complex(gain):
            raise TypeError("log-scaled gain tensor must be real")
        output_scale = torch.where(
            gain > 0,
            self.log_scale + torch.log(gain),
            torch.full_like(self.log_scale + gain, float("-inf")),
        )
        return LogScaledComplexVector.from_unit_direction_and_log_scale(
            self.direction, output_scale, axis=self.axis
        )


@dataclass(frozen=True, slots=True, init=False)
class UnitComplexVector:
    """A native-complex tensor with unit L2 norm along one vector axis.

    Positive radial scale is absent. Global complex phase remains observable:
    ``u`` and ``exp(i theta) * u`` are distinct states.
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
        """Erase positive scale while retaining the complex direction."""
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
        return cls._from_normalized(value / torch.sqrt(squared_norm), canonical_axis)

    def add_and_retract(self, update: Tensor) -> UnitComplexVector:
        """Add in ambient complex space, then erase the sum's radial scale."""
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
    """Sample a Haar unitary by complex-Gaussian QR and phase correction."""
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
    """Apply one shared column-vector map ``u' = Q u`` along a vector axis."""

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
        """Rotate without imposing an additional scale policy."""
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
