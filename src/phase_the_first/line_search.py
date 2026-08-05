"""Discrete line searches for momentum-free SGD updates.

Author: Carter Schonwald
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise

import torch
from torch import nn


@dataclass(frozen=True)
class LineSearchResult:
    selected_candidate: int
    candidate_steps: tuple[float, ...]
    candidate_losses: tuple[float, ...]

    @property
    def selected_step(self) -> float:
        return self.candidate_steps[self.selected_candidate]

    @property
    def selected_loss(self) -> float:
        return self.candidate_losses[self.selected_candidate]


@torch.no_grad()
def select_sgd_line_search_candidate(
    parameters: Sequence[nn.Parameter],
    base_parameters: Sequence[torch.Tensor],
    objective: Callable[[], torch.Tensor],
    center_step: float,
    weight_decay: float,
    multipliers: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0),
) -> LineSearchResult:
    """Select the lowest-loss scalar multiple of one clipped SGD direction."""
    if not parameters:
        raise ValueError("at least one parameter is required")
    if len(parameters) != len(base_parameters):
        raise ValueError("parameter and base counts differ")
    if not math.isfinite(center_step) or center_step <= 0.0:
        raise ValueError("center step must be positive")
    if not math.isfinite(weight_decay) or weight_decay < 0.0:
        raise ValueError("weight decay cannot be negative")
    if not multipliers or multipliers[0] != 0.0:
        raise ValueError("candidate multipliers must begin with the zero step")
    if any(left >= right for left, right in pairwise(multipliers)):
        raise ValueError("candidate multipliers must be strictly increasing")
    if not all(math.isfinite(multiplier) for multiplier in multipliers):
        raise ValueError("candidate multipliers must be finite")

    device = parameters[0].device
    for parameter, base in zip(parameters, base_parameters, strict=True):
        if parameter.grad is None:
            raise ValueError("every parameter requires a gradient")
        if parameter.device != device or base.device != device:
            raise ValueError("parameters and bases must share one device")

    candidate_steps = tuple(center_step * multiplier for multiplier in multipliers)
    candidate_losses: list[float] = []
    best_candidate = 0
    best_loss = float("inf")

    def apply(step: float) -> None:
        for parameter, base in zip(parameters, base_parameters, strict=True):
            gradient = parameter.grad
            if gradient is None:
                raise AssertionError("validated gradient disappeared")
            parameter.copy_(base)
            parameter.add_(gradient, alpha=-step)
            if parameter.ndim >= 2 and weight_decay != 0.0:
                parameter.add_(base, alpha=-step * weight_decay)

    try:
        for candidate, step in enumerate(candidate_steps):
            apply(step)
            candidate_loss = objective().float().item()
            if not math.isfinite(candidate_loss):
                raise FloatingPointError("line-search objective was not finite")
            candidate_losses.append(candidate_loss)
            if candidate_loss < best_loss:
                best_candidate = candidate
                best_loss = candidate_loss
    except Exception:
        apply(0.0)
        raise

    apply(candidate_steps[best_candidate])
    return LineSearchResult(
        selected_candidate=best_candidate,
        candidate_steps=candidate_steps,
        candidate_losses=tuple(candidate_losses),
    )
