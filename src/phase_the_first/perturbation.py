"""Greedy, scale-relative perturbations of optimizer updates.

Author: Carter Schonwald
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn

UpdateConeDistribution = Literal["clipped_gaussian", "centered_binomial"]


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


@dataclass(frozen=True)
class UpdateConeResult(PerturbationResult):
    """Outcome of greedy selection over Adam-connected cone proposals."""

    distribution: UpdateConeDistribution
    candidate_radial_multipliers: tuple[float, ...]
    candidate_angular_offsets: tuple[float, ...]

    @property
    def selected_radial_multiplier(self) -> float:
        return self.candidate_radial_multipliers[self.selected_candidate]

    @property
    def selected_angular_offset(self) -> float:
        return self.candidate_angular_offsets[self.selected_candidate]


def _sample_centered_binomial(
    shape: torch.Size,
    *,
    trials: int,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Sample a unit-variance centered-binomial marginal without a trial axis."""

    sample = torch.zeros(shape, device=device, dtype=dtype)
    for _ in range(trials):
        sample += torch.randint(
            0,
            2,
            shape,
            generator=generator,
            device=device,
            dtype=torch.int8,
        ).to(dtype=dtype)
    return (sample - 0.5 * trials) / math.sqrt(0.25 * trials)


def _sample_cone_noise(
    shape: torch.Size,
    *,
    distribution: UpdateConeDistribution,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
    gaussian_clip: float,
    binomial_trials: int,
) -> Tensor:
    if distribution == "clipped_gaussian":
        return torch.randn(
            shape,
            generator=generator,
            device=device,
            dtype=dtype,
        ).clamp(-gaussian_clip, gaussian_clip)
    if distribution == "centered_binomial":
        return _sample_centered_binomial(
            shape,
            trials=binomial_trials,
            generator=generator,
            device=device,
            dtype=dtype,
        )
    raise ValueError(f"unknown update-cone distribution {distribution!r}")


@torch.no_grad()
def select_update_cone_candidate(
    parameters: Sequence[nn.Parameter],
    pre_update_snapshots: Sequence[Tensor],
    objective: Callable[[], Tensor],
    *,
    distribution: UpdateConeDistribution,
    radial_sigma: float,
    angular_sigma: float,
    angular_aperture: float,
    generator: torch.Generator,
    minimum_improvement: float = 0.0,
    candidate_count: int = 2,
    gaussian_clip: float = 2.0,
    binomial_trials: int = 8,
) -> UpdateConeResult:
    """Retain Adam or a sampled global update-cone neighbor.

    Candidate zero is the exact optimizer result.  Every other candidate replaces
    the displacement from the pre-update snapshot with a nonnegative radial
    rescaling and bounded rotation around that optimizer displacement.  A zero
    optimizer displacement therefore remains zero: this arm never invents a kick.

    ``centered_binomial`` supplies an RLWE-like discrete marginal only.  There is
    no ring construction or security claim.  Selection is greedy fixed-probe
    rejection, not Metropolis-Hastings; no symmetry assumption is made.
    """

    if not parameters:
        raise ValueError("at least one parameter is required")
    if len(parameters) != len(pre_update_snapshots):
        raise ValueError("parameter and snapshot counts differ")
    for value, label in (
        (radial_sigma, "radial sigma"),
        (angular_sigma, "angular sigma"),
        (minimum_improvement, "minimum improvement"),
    ):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{label} must be finite and nonnegative")
    if radial_sigma == 0.0 and angular_sigma == 0.0:
        raise ValueError("at least one update-cone noise scale must be positive")
    if (
        not math.isfinite(angular_aperture)
        or angular_aperture <= 0.0
        or angular_aperture > math.pi
    ):
        raise ValueError("angular aperture must lie in (0, pi]")
    if not math.isfinite(gaussian_clip) or gaussian_clip <= 0.0:
        raise ValueError("Gaussian clip must be finite and positive")
    if binomial_trials < 1:
        raise ValueError("centered-binomial trials must be positive")
    if candidate_count < 2:
        raise ValueError("candidate count must include Adam plus a cone neighbor")

    ordinary_loss = objective().float().item()
    device = parameters[0].device
    calculation_dtype = (
        torch.float64
        if any(parameter.dtype == torch.float64 for parameter in parameters)
        else torch.float32
    )
    updates: list[Tensor] = []
    update_square_sum = torch.zeros((), device=device, dtype=calculation_dtype)
    element_count = 0
    for parameter, snapshot in zip(parameters, pre_update_snapshots, strict=True):
        if parameter.device != device or snapshot.device != device:
            raise ValueError("parameters and snapshots must share one device")
        if parameter.shape != snapshot.shape:
            raise ValueError("parameter and snapshot shapes differ")
        update = parameter.to(calculation_dtype) - snapshot.to(calculation_dtype)
        updates.append(update)
        update_square_sum += update.square().sum()
        element_count += parameter.numel()
    update_norm = update_square_sum.sqrt()
    update_rms = float((update_square_sum / element_count).sqrt())

    def restore_ordinary() -> None:
        for parameter, snapshot, update in zip(
            parameters, pre_update_snapshots, updates, strict=True
        ):
            parameter.copy_(snapshot)
            parameter.add_(update.to(dtype=parameter.dtype))

    def scalar_noise() -> float:
        return float(
            _sample_cone_noise(
                torch.Size([]),
                distribution=distribution,
                generator=generator,
                device=device,
                dtype=calculation_dtype,
                gaussian_clip=gaussian_clip,
                binomial_trials=binomial_trials,
            )
        )

    def apply_candidate() -> tuple[float, float, float]:
        radial_multiplier = max(0.0, 1.0 + radial_sigma * scalar_noise())
        angular_offset = max(
            -angular_aperture,
            min(angular_aperture, angular_sigma * scalar_noise()),
        )
        if float(update_norm) == 0.0:
            restore_ordinary()
            return radial_multiplier, angular_offset, 0.0

        directions = [
            _sample_cone_noise(
                update.shape,
                distribution=distribution,
                generator=generator,
                device=device,
                dtype=calculation_dtype,
                gaussian_clip=gaussian_clip,
                binomial_trials=binomial_trials,
            )
            for update in updates
        ]
        projection = (
            sum(
                (direction * update).sum()
                for direction, update in zip(directions, updates, strict=True)
            )
            / update_square_sum
        )
        orthogonal_square_sum = torch.zeros((), device=device, dtype=calculation_dtype)
        for index, update in enumerate(updates):
            directions[index].sub_(projection * update)
            orthogonal_square_sum += directions[index].square().sum()
        orthogonal_norm = orthogonal_square_sum.sqrt()
        if float(orthogonal_norm) == 0.0 and math.sin(angular_offset) != 0.0:
            raise RuntimeError("sampled update-cone direction is degenerate")

        noise_square_sum = torch.zeros((), device=device, dtype=calculation_dtype)
        cosine = math.cos(angular_offset)
        sine_scale = (
            0.0
            if float(orthogonal_norm) == 0.0
            else math.sin(angular_offset) * float(update_norm / orthogonal_norm)
        )
        for parameter, snapshot, update, direction in zip(
            parameters,
            pre_update_snapshots,
            updates,
            directions,
            strict=True,
        ):
            displacement = radial_multiplier * (
                cosine * update + sine_scale * direction
            )
            parameter.copy_(snapshot)
            parameter.add_(displacement.to(dtype=parameter.dtype))
            difference = displacement - update
            noise_square_sum += difference.square().sum()
        return (
            radial_multiplier,
            angular_offset,
            float((noise_square_sum / element_count).sqrt()),
        )

    candidate_losses = [ordinary_loss]
    candidate_noise_rms = [0.0]
    candidate_radial_multipliers = [1.0]
    candidate_angular_offsets = [0.0]
    best_candidate = 0
    best_loss = ordinary_loss
    best_generator_state: Tensor | None = None
    try:
        for candidate in range(1, candidate_count):
            candidate_generator_state = generator.get_state()
            radial_multiplier, angular_offset, noise_rms = apply_candidate()
            candidate_radial_multipliers.append(radial_multiplier)
            candidate_angular_offsets.append(angular_offset)
            candidate_noise_rms.append(noise_rms)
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
            raise AssertionError("a cone winner must have a generator state")
        generator.set_state(best_generator_state)
        apply_candidate()
        generator.set_state(final_generator_state)
    else:
        best_candidate = 0

    return UpdateConeResult(
        selected_candidate=best_candidate,
        candidate_losses=tuple(candidate_losses),
        update_rms=update_rms,
        candidate_noise_rms=tuple(candidate_noise_rms),
        distribution=distribution,
        candidate_radial_multipliers=tuple(candidate_radial_multipliers),
        candidate_angular_offsets=tuple(candidate_angular_offsets),
    )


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
