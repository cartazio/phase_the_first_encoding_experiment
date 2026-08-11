"""AdamW whose moments live in emitted coefficient space.

The source parameters are angles with scalar observations
``w = amplitude * sin(theta)``.  Autograd supplies
``g_theta = amplitude * cos(theta) * g_w``.  Away from observation extrema,
this control recovers ``g_w``, applies ordinary AdamW to a shadow coefficient,
and lifts the bounded proposal back to the nearest sine sheet.

The learned parameter remains circular.  Optimizer state and the proposal
boundary are explicitly real-coordinate.  This is a parity control, not an
intrinsic phase optimizer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class SineObservedParameter:
    """One angle parameter and its scalar sine-observation amplitude."""

    name: str
    angle: nn.Parameter
    amplitude: float

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("sine-observation name must be nonempty")
        if not math.isfinite(self.amplitude) or self.amplitude <= 0.0:
            raise ValueError("sine-observation amplitude must be finite and positive")
        if not self.angle.is_floating_point():
            raise TypeError("sine-observed angles must use a real floating dtype")
        if self.angle.numel() == 0:
            raise ValueError("sine-observed angle parameters must be nonempty")

    def materialize(self) -> Tensor:
        return self.amplitude * torch.sin(self.angle)

    def jacobian(self) -> Tensor:
        return self.amplitude * torch.cos(self.angle)


def _wrap_radians(radians: Tensor) -> Tensor:
    return torch.remainder(radians + math.pi, math.tau) - math.pi


def nearest_sine_lift(values: Tensor, amplitude: float, reference: Tensor) -> Tensor:
    """Lift bounded values to the sine preimage nearest ``reference``."""

    if values.shape != reference.shape:
        raise ValueError("values and reference angles must have identical shapes")
    if not values.is_floating_point() or not reference.is_floating_point():
        raise TypeError("values and reference angles must use real floating dtypes")
    if not math.isfinite(amplitude) or amplitude <= 0.0:
        raise ValueError("amplitude must be finite and positive")
    ratio = values / amplitude
    if bool(torch.any(ratio.abs() > 1.0)):
        raise ValueError("values must lie inside the sine observation image")
    principal = torch.asin(ratio)
    alternate = _wrap_radians(math.pi - principal)
    principal_distance = _wrap_radians(principal - reference).abs()
    alternate_distance = _wrap_radians(alternate - reference).abs()
    return torch.where(principal_distance <= alternate_distance, principal, alternate)


class SineObservedAdamW:
    """Run AdamW in effective coefficient space and lift back to angles."""

    def __init__(
        self,
        observations: list[SineObservedParameter],
        *,
        lr: float,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1.0e-8,
        weight_decay: float = 0.0,
        minimum_absolute_jacobian: float = 1.0e-12,
        interior_margin_ulps: int = 64,
        coefficient_bound_ratio: float = 1.0,
    ) -> None:
        if not observations:
            raise ValueError("SineObservedAdamW needs at least one observation")
        if len({id(item.angle) for item in observations}) != len(observations):
            raise ValueError("each source angle parameter must appear exactly once")
        if len({item.name for item in observations}) != len(observations):
            raise ValueError("observation names must be unique")
        if not math.isfinite(minimum_absolute_jacobian) or minimum_absolute_jacobian <= 0:
            raise ValueError("minimum_absolute_jacobian must be finite and positive")
        if interior_margin_ulps < 1:
            raise ValueError("interior_margin_ulps must be positive")
        if not math.isfinite(coefficient_bound_ratio) or not (
            0.0 < coefficient_bound_ratio <= 1.0
        ):
            raise ValueError("coefficient_bound_ratio must lie in (0, 1]")
        self.observations = observations
        self.minimum_absolute_jacobian = minimum_absolute_jacobian
        self.interior_margin_ulps = interior_margin_ulps
        self.coefficient_bound_ratio = coefficient_bound_ratio
        self.shadow_parameters = [
            nn.Parameter(item.materialize().detach().clone(), requires_grad=False)
            for item in observations
        ]
        self.inner = torch.optim.AdamW(
            self.shadow_parameters,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            foreach=False,
        )
        self.last_statistics: dict[str, object] = {}
        self.last_observation_statistics: dict[str, dict[str, float | int]] = {}
        self._observed_gradients_ready = False

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self.inner.param_groups

    def set_learning_rate(self, learning_rate: float) -> None:
        if not math.isfinite(learning_rate) or learning_rate < 0.0:
            raise ValueError("learning rate must be finite and nonnegative")
        for group in self.inner.param_groups:
            group["lr"] = learning_rate

    def zero_grad(self, *, set_to_none: bool = True) -> None:
        for item in self.observations:
            if set_to_none:
                item.angle.grad = None
            elif item.angle.grad is not None:
                item.angle.grad.zero_()
        self.inner.zero_grad(set_to_none=set_to_none)
        self._observed_gradients_ready = False

    @torch.no_grad()
    def _prepare_observed_gradients(self) -> tuple[float, float]:
        minimum_jacobian = math.inf
        squared_norm = torch.zeros((), dtype=torch.float64)
        for item, shadow in zip(self.observations, self.shadow_parameters, strict=True):
            angle_derivative = item.angle.grad
            if angle_derivative is None:
                shadow.grad = None
                continue
            if angle_derivative.is_sparse:
                raise RuntimeError("SineObservedAdamW does not accept sparse derivatives")
            jacobian = item.jacobian()
            absolute_jacobian = jacobian.abs()
            local_minimum = float(absolute_jacobian.min())
            minimum_jacobian = min(minimum_jacobian, local_minimum)
            if local_minimum < self.minimum_absolute_jacobian:
                raise RuntimeError(
                    f"sine observation for {item.name!r} is locally singular: "
                    f"minimum |dw/dtheta| is {local_minimum:.9g}"
                )
            observed_derivative = angle_derivative / jacobian
            if not bool(torch.all(torch.isfinite(observed_derivative))):
                raise ValueError("recovered observed derivatives must be finite")
            shadow.grad = observed_derivative.detach().clone()
            squared_norm += observed_derivative.double().square().sum()
        total_norm = float(torch.sqrt(squared_norm))
        self._observed_gradients_ready = True
        return total_norm, minimum_jacobian

    @torch.no_grad()
    def clip_observed_grad_norm_(self, maximum_norm: float) -> Tensor:
        """Clip exactly the recovered real-coefficient derivative norm."""

        if not math.isfinite(maximum_norm) or maximum_norm <= 0.0:
            raise ValueError("maximum_norm must be finite and positive")
        total_norm, minimum_jacobian = self._prepare_observed_gradients()
        clipped_norm = torch.nn.utils.clip_grad_norm_(
            self.shadow_parameters, maximum_norm
        )
        self.last_statistics = {
            "observed_gradient_norm": total_norm,
            "observed_gradient_clip_coefficient": min(
                1.0, maximum_norm / (total_norm + 1.0e-6)
            ),
            "minimum_absolute_observation_jacobian": minimum_jacobian,
        }
        return clipped_norm

    @torch.no_grad()
    def step(self) -> None:
        if not self._observed_gradients_ready:
            total_norm, minimum_jacobian = self._prepare_observed_gradients()
            self.last_statistics = {
                "observed_gradient_norm": total_norm,
                "observed_gradient_clip_coefficient": 1.0,
                "minimum_absolute_observation_jacobian": minimum_jacobian,
            }

        maximum_sync_error = 0.0
        for item, shadow in zip(self.observations, self.shadow_parameters, strict=True):
            current = item.materialize()
            maximum_sync_error = max(
                maximum_sync_error, float((shadow - current).abs().max())
            )
            shadow.copy_(current)

        self.inner.step()

        boundary_hits = 0
        scalar_count = 0
        minimum_poststep_jacobian = math.inf
        local_statistics: dict[str, dict[str, float | int]] = {}
        for item, shadow in zip(self.observations, self.shadow_parameters, strict=True):
            epsilon = torch.finfo(shadow.dtype).eps
            full_image_interior = 1.0 - self.interior_margin_ulps * epsilon
            active_ratio = min(self.coefficient_bound_ratio, full_image_interior)
            bound = item.amplitude * active_ratio
            proposed = shadow.detach()
            local_hits = int(torch.count_nonzero(proposed.abs() > bound))
            local_count = proposed.numel()
            proposed_max_abs = float(proposed.abs().max())
            bounded = proposed.clamp(-bound, bound)
            lifted = nearest_sine_lift(bounded, item.amplitude, item.angle)
            item.angle.copy_(lifted)
            realized = item.materialize()
            shadow.copy_(realized)
            local_minimum_jacobian = float(item.jacobian().abs().min())
            boundary_hits += local_hits
            scalar_count += local_count
            minimum_poststep_jacobian = min(
                minimum_poststep_jacobian, local_minimum_jacobian
            )
            local_statistics[item.name] = {
                "hard_stop_hits": local_hits,
                "proposal_scalars": local_count,
                "hard_stop_fraction": local_hits / local_count,
                "coefficient_amplitude": item.amplitude,
                "active_coefficient_bound": bound,
                "maximum_proposed_abs": proposed_max_abs,
                "maximum_proposed_abs_over_bound": proposed_max_abs / bound,
                "maximum_realized_abs_over_bound": float(realized.abs().max()) / bound,
                "minimum_poststep_observation_jacobian": local_minimum_jacobian,
            }

        self.last_observation_statistics = local_statistics
        self.last_statistics.update(
            {
                "prestep_shadow_sync_max_abs": maximum_sync_error,
                "hard_stop_hits": boundary_hits,
                "proposal_scalars": scalar_count,
                "coefficient_bound_ratio": self.coefficient_bound_ratio,
                "hard_stop_fraction": boundary_hits / scalar_count,
                "minimum_poststep_observation_jacobian": minimum_poststep_jacobian,
            }
        )
        self._observed_gradients_ready = False

    def state_dict(self) -> dict[str, Any]:
        return {
            "inner": self.inner.state_dict(),
            "minimum_absolute_jacobian": self.minimum_absolute_jacobian,
            "interior_margin_ulps": self.interior_margin_ulps,
            "coefficient_bound_ratio": self.coefficient_bound_ratio,
            "names": [item.name for item in self.observations],
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if state_dict.get("names") != [item.name for item in self.observations]:
            raise ValueError("observed-optimizer checkpoint parameter names do not match")
        if state_dict.get("minimum_absolute_jacobian") != self.minimum_absolute_jacobian:
            raise ValueError("observed-optimizer checkpoint changes the Jacobian stop")
        if state_dict.get("interior_margin_ulps") != self.interior_margin_ulps:
            raise ValueError("observed-optimizer checkpoint changes the boundary margin")
        if state_dict.get("coefficient_bound_ratio") != self.coefficient_bound_ratio:
            raise ValueError("observed-optimizer checkpoint changes the active bound")
        inner_state = state_dict.get("inner")
        if not isinstance(inner_state, dict):
            raise ValueError("observed-optimizer checkpoint is missing inner AdamW state")
        self.inner.load_state_dict(inner_state)
