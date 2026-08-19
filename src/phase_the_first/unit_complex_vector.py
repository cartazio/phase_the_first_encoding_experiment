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
    "NativeComplexLinear",
    "UnitComplexVector",
    "random_unitary_matrix",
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

    def forward(self, state: UnitComplexVector) -> UnitComplexVector:
        if state.value.shape[state.axis] != self.matrix.shape[1]:
            raise ValueError(
                "unitary width does not match vector axis: "
                f"{self.matrix.shape[1]} != {state.value.shape[state.axis]}"
            )
        vector_last = state.value.movedim(state.axis, -1)
        rotated_last = F.linear(vector_last, self.matrix)
        rotated = rotated_last.movedim(-1, state.axis)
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
