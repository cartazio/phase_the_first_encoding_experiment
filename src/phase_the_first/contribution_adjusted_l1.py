"""Experimental contribution-adjusted smooth-L1 regularization.

This implements one Sparsest-Ninja-inspired CML variant, not a canonical CML
definition. Its contribution estimator, coordinatewise penalty, and global
pressure controller are separate mechanisms.

Author: Carter Schonwald
"""

from __future__ import annotations

import math
from collections.abc import Iterable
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
        minimum_lambda: float = 1.0e-8,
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
        self._previous = [torch.zeros_like(parameter) for parameter in self.parameters]
        self._event = [torch.zeros_like(parameter) for parameter in self.parameters]
        self._head = 0
        self._microbatch_count = 0
        self._observations = 0

    @property
    def current_event_mean(self) -> float:
        total = sum(float(event.sum().item()) for event in self._event)
        count = sum(event.numel() for event in self._event)
        return total / count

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
        """Observe one backward whose loss was divided by the microbatch count."""
        if self._microbatch_count <= 0:
            raise RuntimeError("begin_step must precede contribution observations")
        if self._observations >= self._microbatch_count:
            raise RuntimeError("received more contribution observations than declared")
        multiplier = float(self._microbatch_count)
        for parameter, previous, event in zip(
            self.parameters, self._previous, self._event, strict=True
        ):
            if parameter.grad is None:
                raise ValueError("every regularized matrix requires a gradient")
            delta = parameter.grad.detach() - previous
            event.addcmul_(delta, delta, value=multiplier)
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

    def _sqrt_contribution(self, parameter_index: int) -> torch.Tensor:
        weighted = (
            0.54 * self._total[parameter_index] - 0.46 * self._cosine[parameter_index]
        ) / self._window_sum
        return weighted.clamp_min_(self._floor).sqrt_()

    @torch.no_grad()
    def prepare_penalty(self) -> PreparedContributionAdjustedL1:
        """Materialize the lambda-free penalty gradient and its geometry."""
        if self._head == 0:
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
            "head": self._head,
            "ring": self._ring,
            "total": self._total,
            "cosine": self._cosine,
            "sine": self._sine,
            "history_length": len(self._kernel),
            "contribution_epsilon": self.contribution_epsilon,
            "inverse_maximum": self.inverse_maximum,
            "smooth_l1_delta": self.smooth_l1_delta,
            "log_floor": self.log_floor,
        }
