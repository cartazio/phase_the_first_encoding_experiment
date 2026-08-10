"""Trainable parameters with non-Euclidean or compact declared support.

Author: Carter Schonwald
"""

from __future__ import annotations

import math

import torch
from torch import nn


class PhaseAngleParameterModule(nn.Module):
    """Marker for modules whose direct parameters are angles on the circle."""


class CompactIntervalParameterModule(nn.Module):
    """Marker for modules whose direct parameters live in a closed interval."""


class CircularMatrixParameterModule(nn.Module):
    """Marker for linear maps whose matrix entries are circular coordinates."""


class LogPositiveScalarGainParameterModule(nn.Module):
    """Marker for direct parameters that log-parameterize positive scalar gains."""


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
