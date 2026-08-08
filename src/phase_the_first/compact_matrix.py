"""Compact phase-coordinate parameterizations of real linear maps.

Author: Carter Schonwald
"""

from __future__ import annotations

import math
from enum import Enum
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .parameter_geometry import CircularMatrixParameterModule


class MatrixParameterization(str, Enum):
    """Coordinate law used for learned real matrix coefficients."""

    EUCLIDEAN = "euclidean"
    COSINE = "cosine"
    WRAPPED_LINEAR = "wrapped_linear"


class CompactPhaseLinear(CircularMatrixParameterModule):
    """A real linear map whose matrix lives in a product of circles."""

    angles: nn.Parameter
    bias: nn.Parameter | None

    def __init__(
        self,
        angles: Tensor,
        bias: Tensor | None,
        parameterization: MatrixParameterization,
    ) -> None:
        super().__init__()
        if parameterization is MatrixParameterization.EUCLIDEAN:
            raise ValueError("compact phase linear requires a circular map")
        self.parameterization = parameterization
        self.angles = nn.Parameter(angles)
        self.bias = None if bias is None else nn.Parameter(bias)

    @classmethod
    def from_linear(
        cls, linear: nn.Linear, parameterization: MatrixParameterization
    ) -> CompactPhaseLinear:
        """Encode an existing effective matrix exactly before dtype rounding."""
        weight = linear.weight.detach()
        if bool((weight.abs() > 1.0).any()):
            raise ValueError("A=1 compact matrix cannot encode an effective weight")
        if parameterization is MatrixParameterization.COSINE:
            principal = torch.acos(weight)
            flat_sign = torch.where(
                torch.arange(weight.numel(), device=weight.device).remainder(2) == 0,
                1.0,
                -1.0,
            ).reshape_as(weight)
            angles = principal * flat_sign
        elif parameterization is MatrixParameterization.WRAPPED_LINEAR:
            angles = math.pi * weight
        else:
            raise ValueError("cannot convert a linear map to Euclidean coordinates")
        linear_bias = cast(nn.Parameter | None, linear.bias)
        bias = None if linear_bias is None else linear_bias.detach().clone()
        return cls(angles, bias, parameterization)

    def effective_weight(self) -> Tensor:
        """Materialize the bounded real matrix in the parameter dtype."""
        if self.parameterization is MatrixParameterization.COSINE:
            return torch.cos(self.angles)
        wrapped = torch.remainder(self.angles + math.pi, math.tau) - math.pi
        return wrapped / math.pi

    def forward(self, inputs: Tensor) -> Tensor:
        return F.linear(inputs, self.effective_weight(), self.bias)

    @torch.no_grad()
    def retract_parameters_(self) -> None:
        self.angles.copy_(
            torch.remainder(self.angles + math.pi, math.tau) - math.pi
        )


def replace_linear_matrices_(
    module: nn.Module, parameterization: MatrixParameterization
) -> None:
    """Recursively replace every ordinary linear map in one model."""
    if parameterization is MatrixParameterization.EUCLIDEAN:
        return
    for name, child in tuple(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, CompactPhaseLinear.from_linear(child, parameterization))
        else:
            replace_linear_matrices_(child, parameterization)
