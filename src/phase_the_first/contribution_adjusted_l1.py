"""Experimental contribution-adjusted smooth-L1 regularization.

This implements one Sparsest-Ninja-inspired CML variant, not a canonical CML
definition. Its contribution estimator, coordinatewise penalty, and global
pressure controller are separate mechanisms.

Author: Carter Schonwald
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import cast

import torch
from torch import nn


def normalized_hamming(length: int) -> tuple[float, ...]:
    if length < 2:
        raise ValueError("Hamming history must contain at least two events")
    raw = tuple(
        0.54 - 0.46 * math.cos(math.tau * index / (length - 1))
        for index in range(length)
    )
    scale = 1.0 / sum(raw)
    return tuple(value * scale for value in raw)


@dataclass(frozen=True)
class ContributionAdjustedL1Measurement:
    raw_penalty: float
    raw_gradient_norm: float
    mean_sqrt_contribution: float
    mean_inverse_contribution: float
    parameter_count: int


@dataclass(frozen=True)
class PreparedContributionAdjustedL1:
    gradients: tuple[torch.Tensor, ...]
    measurement: ContributionAdjustedL1Measurement


@dataclass(frozen=True)
class InfluenceDampedL2Measurement:
    raw_penalty: float
    raw_gradient_norm: float
    mean_influence: float
    mean_pressure_multiplier: float
    minimum_pressure_multiplier: float
    maximum_pressure_multiplier: float
    parameter_count: int


@dataclass(frozen=True)
class PreparedInfluenceDampedL2:
    gradients: tuple[torch.Tensor, ...]
    influences: tuple[torch.Tensor, ...]
    measurement: InfluenceDampedL2Measurement


@dataclass(frozen=True)
class InfluenceMotionMeasurement:
    update_rms: float
    nonzero_update_fraction: float
    log_energy_correlation: float | None
    parameter_count: int


@dataclass(frozen=True)
class MatrixL2Measurement:
    raw_penalty: float
    raw_gradient_norm: float
    parameter_count: int


class MatrixL2:
    """Ordinary quadratic pressure on matrix weights only.

    The penalty is ``0.5 * sum(w**2)`` and its raw gradient is exactly ``w``.
    Gains and biases are excluded by the same semantic partition used by the
    contribution-adjusted pressure.
    """

    def __init__(self, parameters: Iterable[nn.Parameter]) -> None:
        self.parameters = tuple(
            parameter for parameter in parameters if parameter.ndim >= 2
        )
        if not self.parameters:
            raise ValueError("matrix L2 requires a matrix parameter")

    @torch.no_grad()
    def measure(self) -> MatrixL2Measurement:
        device = self.parameters[0].device
        reductions = torch.zeros(2, device=device, dtype=torch.float64)
        parameter_count = 0
        for parameter in self.parameters:
            square_sum = parameter.detach().double().square().sum()
            reductions[0] += 0.5 * square_sum
            reductions[1] += square_sum
            parameter_count += parameter.numel()
        raw_penalty, gradient_square_sum = cast(list[float], reductions.cpu().tolist())
        return MatrixL2Measurement(
            raw_penalty=raw_penalty,
            raw_gradient_norm=math.sqrt(gradient_square_sum),
            parameter_count=parameter_count,
        )

    @torch.no_grad()
    def apply_penalty_gradient(self, lambda_value: float) -> None:
        if lambda_value < 0.0:
            raise ValueError("lambda cannot be negative")
        for parameter in self.parameters:
            if parameter.grad is None:
                raise ValueError("every regularized matrix requires a gradient")
            parameter.grad.add_(parameter.detach(), alpha=lambda_value)


class GradientNormRatioController:
    """Bounded gain control over a finite-window log gradient-norm ratio."""

    def __init__(
        self,
        *,
        initial_lambda: float = 1.0e-6,
        target_ratio: float = 0.1,
        maximum_log_step: float = 0.5,
        minimum_lambda: float = 1.0e-12,
        maximum_lambda: float = 10.0,
        history_length: int = 64,
    ) -> None:
        if not 0.0 < minimum_lambda <= initial_lambda <= maximum_lambda:
            raise ValueError("lambda bounds must contain the positive initial lambda")
        if target_ratio <= 0.0:
            raise ValueError("target ratio must be positive")
        if maximum_log_step <= 0.0:
            raise ValueError("maximum log step must be positive")
        self._log_lambda = math.log(initial_lambda)
        self.target_ratio = target_ratio
        self.maximum_log_step = maximum_log_step
        self.minimum_lambda = minimum_lambda
        self.maximum_lambda = maximum_lambda
        self._kernel = normalized_hamming(history_length)
        self._log_scale_ratios: list[float] = []

    @property
    def lambda_value(self) -> float:
        return math.exp(self._log_lambda)

    @property
    def filtered_log_scale_ratio(self) -> float | None:
        if not self._log_scale_ratios:
            return None
        oldest = self._log_scale_ratios[0]
        padded = [oldest] * (len(self._kernel) - len(self._log_scale_ratios))
        history = padded + self._log_scale_ratios
        return sum(
            coefficient * value
            for coefficient, value in zip(self._kernel, reversed(history), strict=True)
        )

    def update(
        self, raw_penalty_gradient_norm: float, task_gradient_norm: float
    ) -> float:
        penalty_gradient = max(raw_penalty_gradient_norm, 1.0e-30)
        task_gradient = max(task_gradient_norm, 1.0e-30)
        self._log_scale_ratios.append(math.log(penalty_gradient / task_gradient))
        if len(self._log_scale_ratios) > len(self._kernel):
            self._log_scale_ratios.pop(0)
        filtered = self.filtered_log_scale_ratio
        if filtered is None:
            raise AssertionError("the just-written controller history cannot be empty")
        desired_log_lambda = math.log(self.target_ratio) - filtered
        delta = desired_log_lambda - self._log_lambda
        delta = min(self.maximum_log_step, max(-self.maximum_log_step, delta))
        minimum_log = math.log(self.minimum_lambda)
        maximum_log = math.log(self.maximum_lambda)
        self._log_lambda = min(
            maximum_log,
            max(minimum_log, self._log_lambda + delta),
        )
        return self.lambda_value

    def state_dict(self) -> dict[str, object]:
        return {
            "log_lambda": self._log_lambda,
            "target_ratio": self.target_ratio,
            "history_length": len(self._kernel),
            "log_scale_ratios": tuple(self._log_scale_ratios),
        }


class _RecentGradientEnergy:
    """Coordinatewise microbatch gradient energy with an exact finite FIR."""

    def __init__(
        self,
        parameters: tuple[nn.Parameter, ...],
        *,
        tensor_relative: bool,
        log_floor: float,
        history_length: int,
    ) -> None:
        self.parameters = parameters
        self.tensor_relative = tensor_relative
        self.log_floor = log_floor
        self._floor = math.exp(log_floor)
        self._kernel = normalized_hamming(history_length)
        self._window_sum = sum(
            0.54 - 0.46 * math.cos(math.tau * index / (history_length - 1))
            for index in range(history_length)
        )
        self._omega = math.tau / (history_length - 1)
        self._cos_omega = math.cos(self._omega)
        self._sin_omega = math.sin(self._omega)
        self._ring = [
            [torch.full_like(parameter, self._floor) for parameter in self.parameters]
            for _ in self._kernel
        ]
        self._total = [
            torch.full_like(parameter, history_length * self._floor)
            for parameter in self.parameters
        ]
        initial_cosine = self._floor * sum(
            math.cos(self._omega * age) for age in range(history_length)
        )
        initial_sine = self._floor * sum(
            math.sin(self._omega * age) for age in range(history_length)
        )
        self._cosine = [
            torch.full_like(parameter, initial_cosine) for parameter in self.parameters
        ]
        self._sine = [
            torch.full_like(parameter, initial_sine) for parameter in self.parameters
        ]
        self._previous = [
            torch.zeros_like(parameter) for parameter in self.parameters
        ]
        self._event = [torch.zeros_like(parameter) for parameter in self.parameters]
        self._head = 0
        self._microbatch_count = 0
        self._observations = 0

    @property
    def current_event_mean(self) -> float:
        total = sum(float(event.sum().item()) for event in self._event)
        count = sum(event.numel() for event in self._event)
        return total / count

    @property
    def has_observation(self) -> bool:
        return self._head > 0

    @torch.no_grad()
    def begin_step(self, microbatch_count: int) -> None:
        if microbatch_count <= 0:
            raise ValueError("microbatch count must be positive")
        self._microbatch_count = microbatch_count
        self._observations = 0
        for previous, event in zip(self._previous, self._event, strict=True):
            previous.zero_()
            event.zero_()

    @torch.no_grad()
    def observe_after_backward(self) -> None:
        if self._microbatch_count <= 0:
            raise RuntimeError("begin_step must precede contribution observations")
        if self._observations >= self._microbatch_count:
            raise RuntimeError("received more contribution observations than declared")
        for parameter, previous, event in zip(
            self.parameters, self._previous, self._event, strict=True
        ):
            if parameter.grad is None:
                raise ValueError("every regularized matrix requires a gradient")
            delta = parameter.grad.detach() - previous
            if self.tensor_relative:
                energy = delta.square()
                denominator = energy.mean().clamp_min_(torch.finfo(energy.dtype).tiny)
                event.addcdiv_(
                    energy,
                    denominator,
                    value=1.0 / self._microbatch_count,
                )
            else:
                # Each backward received loss / M, so M * sum(delta**2) is
                # mean_m(unscaled_microbatch_gradient_m**2).
                event.addcmul_(
                    delta,
                    delta,
                    value=float(self._microbatch_count),
                )
            previous.copy_(parameter.grad)
        self._observations += 1

    @torch.no_grad()
    def finish_step(self) -> None:
        if self._microbatch_count <= 0:
            raise RuntimeError("begin_step must precede finish_step")
        if self._observations != self._microbatch_count:
            raise RuntimeError(
                "contribution observation count does not match declared microbatches"
            )
        slot = self._head % len(self._kernel)
        for oldest, event, total, cosine, sine in zip(
            self._ring[slot],
            self._event,
            self._total,
            self._cosine,
            self._sine,
            strict=True,
        ):
            event.add_(self._floor)
            old_cosine = cosine.clone()
            old_sine = sine.clone()
            cosine.copy_(
                event
                + self._cos_omega * old_cosine
                - self._sin_omega * old_sine
                - self._cos_omega * oldest
            )
            sine.copy_(
                self._sin_omega * old_cosine
                + self._cos_omega * old_sine
                - self._sin_omega * oldest
            )
            total.add_(event - oldest)
            oldest.copy_(event)
        self._head += 1
        self._microbatch_count = 0
        self._observations = 0

    def weighted_mean(self, parameter_index: int) -> torch.Tensor:
        weighted = (
            0.54 * self._total[parameter_index]
            - 0.46 * self._cosine[parameter_index]
        ) / self._window_sum
        return weighted.clamp_min_(self._floor)

    def state_dict(self) -> dict[str, object]:
        return {
            "head": self._head,
            "ring": self._ring,
            "total": self._total,
            "cosine": self._cosine,
            "sine": self._sine,
            "history_length": len(self._kernel),
            "tensor_relative": self.tensor_relative,
            "log_floor": self.log_floor,
        }


class ContributionAdjustedL1:
    """Smooth L1 divided by recent data-gradient contribution.

    The statistic is ``mean_m(g_m**2)`` over microbatches, followed by a causal
    finite-history Hamming FIR. Matrix parameters participate; gains and biases
    remain unregularized.
    """

    def __init__(
        self,
        parameters: Iterable[nn.Parameter],
        *,
        contribution_epsilon: float = 1.0e-4,
        inverse_maximum: float = 1.0e3,
        smooth_l1_delta: float = 1.0e-4,
        log_floor: float = -30.0,
        history_length: int = 64,
    ) -> None:
        self.parameters = tuple(
            parameter for parameter in parameters if parameter.ndim >= 2
        )
        if not self.parameters:
            raise ValueError("contribution-adjusted L1 requires a matrix parameter")
        if contribution_epsilon <= 0.0 or inverse_maximum <= 0.0:
            raise ValueError("contribution scales must be positive")
        if smooth_l1_delta <= 0.0:
            raise ValueError("smooth-L1 delta must be positive")
        self.contribution_epsilon = contribution_epsilon
        self.inverse_maximum = inverse_maximum
        self.smooth_l1_delta = smooth_l1_delta
        self.log_floor = log_floor
        self._history = _RecentGradientEnergy(
            self.parameters,
            tensor_relative=False,
            log_floor=log_floor,
            history_length=history_length,
        )

    @property
    def current_event_mean(self) -> float:
        return self._history.current_event_mean

    @torch.no_grad()
    def begin_step(self, microbatch_count: int) -> None:
        self._history.begin_step(microbatch_count)

    @torch.no_grad()
    def observe_after_backward(self) -> None:
        """Observe one backward whose loss was divided by the microbatch count."""
        self._history.observe_after_backward()

    @torch.no_grad()
    def finish_step(self) -> None:
        self._history.finish_step()

    def _sqrt_contribution(self, parameter_index: int) -> torch.Tensor:
        return self._history.weighted_mean(parameter_index).sqrt_()

    @torch.no_grad()
    def prepare_penalty(self) -> PreparedContributionAdjustedL1:
        """Materialize the lambda-free penalty gradient and its geometry."""
        if not self._history.has_observation:
            raise RuntimeError("finish_step must precede penalty preparation")
        device = self.parameters[0].device
        reductions = torch.zeros(4, device=device, dtype=torch.float64)
        parameter_count = 0
        gradients: list[torch.Tensor] = []
        for index, parameter in enumerate(self.parameters):
            if parameter.grad is None:
                raise ValueError("every regularized matrix requires a gradient")
            sqrt_contribution = self._sqrt_contribution(index)
            inverse = (sqrt_contribution + self.contribution_epsilon).reciprocal_()
            inverse.clamp_(max=self.inverse_maximum)
            huber = parameter.detach().square().add(self.smooth_l1_delta**2).sqrt_()
            raw_gradient = inverse * parameter.detach() / huber
            gradients.append(raw_gradient)
            reductions[0] += (inverse * huber).double().sum()
            reductions[1] += raw_gradient.double().square().sum()
            reductions[2] += sqrt_contribution.double().sum()
            reductions[3] += inverse.double().sum()
            parameter_count += parameter.numel()
        host_reductions = cast(list[float], reductions.cpu().tolist())
        penalty_sum, gradient_square_sum, contribution_sum, inverse_sum = (
            host_reductions
        )
        scale = 1.0 / parameter_count
        return PreparedContributionAdjustedL1(
            gradients=tuple(gradients),
            measurement=ContributionAdjustedL1Measurement(
                raw_penalty=penalty_sum,
                raw_gradient_norm=math.sqrt(gradient_square_sum),
                mean_sqrt_contribution=contribution_sum * scale,
                mean_inverse_contribution=inverse_sum * scale,
                parameter_count=parameter_count,
            ),
        )

    @torch.no_grad()
    def apply_penalty_gradient(
        self, prepared: PreparedContributionAdjustedL1, lambda_value: float
    ) -> None:
        if lambda_value < 0.0:
            raise ValueError("lambda cannot be negative")
        if len(prepared.gradients) != len(self.parameters):
            raise ValueError("prepared penalty belongs to a different parameter set")
        for parameter, gradient in zip(
            self.parameters, prepared.gradients, strict=True
        ):
            if parameter.grad is None:
                raise ValueError("every regularized matrix requires a gradient")
            parameter.grad.add_(gradient, alpha=lambda_value)

    def state_dict(self) -> dict[str, object]:
        return {
            **self._history.state_dict(),
            "contribution_epsilon": self.contribution_epsilon,
            "inverse_maximum": self.inverse_maximum,
            "smooth_l1_delta": self.smooth_l1_delta,
            "log_floor": self.log_floor,
        }


class InfluenceDampedL2:
    """L2 pressure damped by recent tensor-relative gradient influence.

    For each microbatch, a coordinate's squared task gradient is divided by
    the mean squared gradient of its parameter tensor. A causal Hamming FIR
    averages that dimensionless influence evidence over recent updates. Holding
    the evidence fixed for the current update, the penalty is
    ``0.5 * w_i**2 / sqrt(1 + influence_i)``.

    Matrix parameters participate; gains and biases remain unregularized.
    """

    def __init__(
        self,
        parameters: Iterable[nn.Parameter],
        *,
        log_floor: float = -30.0,
        history_length: int = 64,
    ) -> None:
        self.parameters = tuple(
            parameter for parameter in parameters if parameter.ndim >= 2
        )
        if not self.parameters:
            raise ValueError("influence-damped L2 requires a matrix parameter")
        self.log_floor = log_floor
        self._history = _RecentGradientEnergy(
            self.parameters,
            tensor_relative=True,
            log_floor=log_floor,
            history_length=history_length,
        )

    @property
    def current_event_mean(self) -> float:
        return self._history.current_event_mean

    @torch.no_grad()
    def begin_step(self, microbatch_count: int) -> None:
        self._history.begin_step(microbatch_count)

    @torch.no_grad()
    def observe_after_backward(self) -> None:
        """Observe one backward whose loss was divided by the microbatch count."""
        self._history.observe_after_backward()

    @torch.no_grad()
    def finish_step(self) -> None:
        self._history.finish_step()

    @torch.no_grad()
    def prepare_penalty(self) -> PreparedInfluenceDampedL2:
        """Materialize the lambda-free gradient with influence held fixed."""
        if not self._history.has_observation:
            raise RuntimeError("finish_step must precede penalty preparation")
        device = self.parameters[0].device
        reductions = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, math.inf, -math.inf],
            device=device,
            dtype=torch.float64,
        )
        parameter_count = 0
        gradients: list[torch.Tensor] = []
        influences: list[torch.Tensor] = []
        for index, parameter in enumerate(self.parameters):
            if parameter.grad is None:
                raise ValueError("every regularized matrix requires a gradient")
            influence = self._history.weighted_mean(index)
            pressure_multiplier = influence.add(1.0).rsqrt_()
            raw_gradient = pressure_multiplier * parameter.detach()
            influences.append(influence)
            gradients.append(raw_gradient)
            reductions[0] += (
                0.5
                * pressure_multiplier.double()
                * parameter.detach().double().square()
            ).sum()
            reductions[1] += raw_gradient.double().square().sum()
            reductions[2] += influence.double().sum()
            reductions[3] += pressure_multiplier.double().sum()
            reductions[4] = torch.minimum(
                reductions[4], pressure_multiplier.double().amin()
            )
            reductions[5] = torch.maximum(
                reductions[5], pressure_multiplier.double().amax()
            )
            parameter_count += parameter.numel()
        (
            penalty_sum,
            gradient_square_sum,
            influence_sum,
            multiplier_sum,
            minimum_multiplier,
            maximum_multiplier,
        ) = cast(list[float], reductions.cpu().tolist())
        scale = 1.0 / parameter_count
        return PreparedInfluenceDampedL2(
            gradients=tuple(gradients),
            influences=tuple(influences),
            measurement=InfluenceDampedL2Measurement(
                raw_penalty=penalty_sum,
                raw_gradient_norm=math.sqrt(gradient_square_sum),
                mean_influence=influence_sum * scale,
                mean_pressure_multiplier=multiplier_sum * scale,
                minimum_pressure_multiplier=minimum_multiplier,
                maximum_pressure_multiplier=maximum_multiplier,
                parameter_count=parameter_count,
            ),
        )

    @torch.no_grad()
    def apply_penalty_gradient(
        self, prepared: PreparedInfluenceDampedL2, lambda_value: float
    ) -> None:
        if lambda_value < 0.0:
            raise ValueError("lambda cannot be negative")
        if len(prepared.gradients) != len(self.parameters):
            raise ValueError("prepared penalty belongs to a different parameter set")
        for parameter, gradient in zip(
            self.parameters, prepared.gradients, strict=True
        ):
            if parameter.grad is None:
                raise ValueError("every regularized matrix requires a gradient")
            parameter.grad.add_(gradient, alpha=lambda_value)

    @torch.no_grad()
    def measure_motion(
        self, previous_parameters: Sequence[torch.Tensor]
    ) -> InfluenceMotionMeasurement:
        """Compare recent influence with one realized optimizer update."""
        if len(previous_parameters) != len(self.parameters):
            raise ValueError("motion snapshot belongs to a different parameter set")
        device = self.parameters[0].device
        # delta^2, nonzero count, log(c), log(motion), their squares, product
        reductions = torch.zeros(7, device=device, dtype=torch.float64)
        parameter_count = 0
        for index, (parameter, previous) in enumerate(
            zip(self.parameters, previous_parameters, strict=True)
        ):
            if parameter.shape != previous.shape:
                raise ValueError("motion snapshot has a mismatched parameter shape")
            motion_energy = (parameter.detach() - previous).double().square()
            mean_motion_energy = motion_energy.mean()
            relative_motion_energy = motion_energy / mean_motion_energy.clamp_min(
                torch.finfo(motion_energy.dtype).tiny
            )
            log_influence = self._history.weighted_mean(index).double().log1p_()
            log_motion = relative_motion_energy.log1p_()
            reductions[0] += motion_energy.sum()
            reductions[1] += motion_energy.count_nonzero()
            reductions[2] += log_influence.sum()
            reductions[3] += log_motion.sum()
            reductions[4] += log_influence.square().sum()
            reductions[5] += log_motion.square().sum()
            reductions[6] += (log_influence * log_motion).sum()
            parameter_count += parameter.numel()
        (
            motion_square_sum,
            nonzero_update_count,
            influence_sum,
            motion_sum,
            influence_square_sum,
            motion_log_square_sum,
            cross_sum,
        ) = cast(list[float], reductions.cpu().tolist())
        inverse_count = 1.0 / parameter_count
        influence_variance_sum = max(
            0.0,
            influence_square_sum - influence_sum * influence_sum * inverse_count,
        )
        motion_variance_sum = max(
            0.0,
            motion_log_square_sum - motion_sum * motion_sum * inverse_count,
        )
        covariance_sum = cross_sum - influence_sum * motion_sum * inverse_count
        variance_product = influence_variance_sum * motion_variance_sum
        correlation = (
            None
            if variance_product == 0.0
            else covariance_sum / math.sqrt(variance_product)
        )
        return InfluenceMotionMeasurement(
            update_rms=math.sqrt(motion_square_sum * inverse_count),
            nonzero_update_fraction=nonzero_update_count * inverse_count,
            log_energy_correlation=correlation,
            parameter_count=parameter_count,
        )

    def state_dict(self) -> dict[str, object]:
        return {
            "gradient_influence_history": self._history.state_dict(),
            "pressure_multiplier": "1/sqrt(1 + influence)",
            "log_floor": self.log_floor,
        }
