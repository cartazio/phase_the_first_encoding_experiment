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
    """Coordinate parameterization used for learned real matrix coefficients."""

    EUCLIDEAN = "euclidean"
    SINE_CENTERED = "sine_centered"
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
        if parameterization is MatrixParameterization.SINE_CENTERED:
            angles = torch.asin(weight)
        elif parameterization is MatrixParameterization.WRAPPED_LINEAR:
            angles = math.pi * weight
        else:
            raise ValueError("cannot convert a linear map to Euclidean coordinates")
        linear_bias = cast(nn.Parameter | None, linear.bias)
        bias = None if linear_bias is None else linear_bias.detach().clone()
        return cls(angles, bias, parameterization)

    def effective_weight(self) -> Tensor:
        """Materialize the bounded real matrix in the parameter dtype."""
        if self.parameterization is MatrixParameterization.SINE_CENTERED:
            return torch.sin(self.angles)
        # WRAPPED_LINEAR stores the principal representative as an invariant:
        # construction produces angles in [-pi, pi], and every optimizer step
        # is followed by ``retract_parameters_``.  Re-wrapping here used to do
        # ``angles + pi`` in the parameter dtype.  In BF16 that shift collapsed
        # millions of small matrix coefficients onto a coarse ~0.005 lattice.
        # Direct evaluation is bit-identical to an FP32 wrap followed by a BF16
        # cast for a retracted representative, without materializing every
        # matrix in FP32 on every forward pass.
        return self.angles / math.pi

    def forward(self, inputs: Tensor) -> Tensor:
        return F.linear(inputs, self.effective_weight(), self.bias)

    @torch.no_grad()
    def retract_parameters_(self) -> None:
        # The +pi shift must be computed in float32: in BF16 the addition lands
        # at magnitude ~pi where one ulp is ~0.0125, so a parameter-dtype
        # retraction injects rounding noise ~13x an Adam step (3e-4) every
        # update - measured mean net movement 3.9e-3 vs 3.0e-4 applied. That
        # noise domination is what held the 2026-08-10 BF16 sine_centered and
        # wrapped_linear arms at 7.2 BPB while euclidean (no retraction)
        # trained to 3.75.
        self.angles.copy_(
            torch.remainder(self.angles.float() + math.pi, math.tau) - math.pi
        )


def replace_linear_matrices_(
    module: nn.Module, parameterization: MatrixParameterization
) -> None:
    """Recursively replace every ordinary linear map in one model."""
    if parameterization is MatrixParameterization.EUCLIDEAN:
        return
    for name, child in tuple(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(
                module, name, CompactPhaseLinear.from_linear(child, parameterization)
            )
        else:
            replace_linear_matrices_(child, parameterization)
