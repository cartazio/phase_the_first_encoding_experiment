"""Greedy, scale-relative perturbations of optimizer updates.

Author: Carter Schonwald
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class PerturbationResult:
    selected_candidate: int
    candidate_losses: tuple[float, ...]
    update_rms: float
    candidate_noise_rms: tuple[float, ...]

    @property
    def accepted(self) -> bool:
        return self.selected_candidate != 0

    @property
    def ordinary_loss(self) -> float:
        return self.candidate_losses[0]

    @property
    def selected_loss(self) -> float:
        return self.candidate_losses[self.selected_candidate]

    @property
    def selected_noise_rms(self) -> float:
        return self.candidate_noise_rms[self.selected_candidate]


@torch.no_grad()
def select_gaussian_update_candidate(
    parameters: Sequence[nn.Parameter],
    pre_update_snapshots: Sequence[torch.Tensor],
    objective: Callable[[], torch.Tensor],
    sigma: float,
    generator: torch.Generator,
    minimum_improvement: float = 0.0,
    candidate_count: int = 2,
) -> PerturbationResult:
    """Retain the best of an optimizer update and its noisy neighbors.

    Noise is independently scaled for each tensor by that tensor's optimizer-update
    RMS. The snapshots are consumed: after computing the scale, they become exact
    copies of the ordinary post-update candidate for rejection restoration.
    """
    if not parameters:
        raise ValueError("at least one parameter is required")
    if len(parameters) != len(pre_update_snapshots):
        raise ValueError("parameter and snapshot counts differ")
    if sigma <= 0.0:
        raise ValueError("perturbation sigma must be positive")
    if minimum_improvement < 0.0:
        raise ValueError("minimum improvement cannot be negative")
    if candidate_count < 2:
        raise ValueError("candidate count must include ordinary plus a noisy neighbor")

    ordinary_loss = objective().float().item()
    device = parameters[0].device
    update_square_sum = torch.zeros((), device=device)
    element_count = 0
    tensor_update_rms: list[torch.Tensor] = []

    for parameter, snapshot in zip(parameters, pre_update_snapshots, strict=True):
        if parameter.device != device or snapshot.device != device:
            raise ValueError("parameters and snapshots must share one device")
        update = parameter.float() - snapshot.float()
        tensor_update_rms.append(update.square().mean().sqrt())
        snapshot.copy_(parameter)
        update_square_sum += update.square().sum()
        element_count += parameter.numel()

    def restore_ordinary() -> None:
        for parameter, ordinary in zip(parameters, pre_update_snapshots, strict=True):
            parameter.copy_(ordinary)

    def apply_noise() -> float:
        noise_square_sum = torch.zeros((), device=device)
        for parameter, scale in zip(parameters, tensor_update_rms, strict=True):
            noise = torch.randn(
                parameter.shape,
                generator=generator,
                device=device,
                dtype=parameter.dtype,
            ) * (sigma * scale.to(parameter.dtype))
            parameter.add_(noise)
            noise_square_sum += noise.float().square().sum()
        return (noise_square_sum / element_count).sqrt().item()

    candidate_losses = [ordinary_loss]
    candidate_noise_rms = [0.0]
    best_candidate = 0
    best_loss = ordinary_loss
    best_generator_state: torch.Tensor | None = None

    try:
        for candidate in range(1, candidate_count):
            restore_ordinary()
            candidate_generator_state = generator.get_state()
            candidate_noise_rms.append(apply_noise())
            candidate_loss = objective().float().item()
            candidate_losses.append(candidate_loss)
            if candidate_loss < best_loss:
                best_candidate = candidate
                best_loss = candidate_loss
                best_generator_state = candidate_generator_state
    except Exception:
        restore_ordinary()
        raise

    final_generator_state = generator.get_state()
    significant = (
        best_candidate != 0 and best_loss <= ordinary_loss - minimum_improvement
    )
    restore_ordinary()
    if significant:
        if best_generator_state is None:
            raise AssertionError("a noisy winner must have a generator state")
        generator.set_state(best_generator_state)
        apply_noise()
        generator.set_state(final_generator_state)
    else:
        best_candidate = 0

    return PerturbationResult(
        selected_candidate=best_candidate,
        candidate_losses=tuple(candidate_losses),
        update_rms=(update_square_sum / element_count).sqrt().item(),
        candidate_noise_rms=tuple(candidate_noise_rms),
    )
