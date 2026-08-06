"""Tests for contribution-modulated loss regularization.

Author: Carter Schonwald
"""

import pytest
import torch
from torch import nn

from phase_the_first.contribution_adjusted_l1 import (
    ContributionAdjustedL1,
    GradientNormRatioController,
    InfluenceDampedL2,
    MatrixL2,
    normalized_hamming,
)


def test_matrix_l2_reports_and_applies_quadratic_gradient() -> None:
    matrix = nn.Parameter(torch.tensor([[3.0, 4.0]]))
    bias = nn.Parameter(torch.tensor([12.0]))
    regularizer = MatrixL2((matrix, bias))
    matrix.grad = torch.zeros_like(matrix)

    measurement = regularizer.measure()
    regularizer.apply_penalty_gradient(0.25)

    assert measurement.raw_penalty == pytest.approx(12.5)
    assert measurement.raw_gradient_norm == pytest.approx(5.0)
    assert measurement.parameter_count == 2
    torch.testing.assert_close(matrix.grad, torch.tensor([[0.75, 1.0]]))
    assert bias.grad is None


def observe_repeated_influence(
    regularizer: InfluenceDampedL2,
    parameter: nn.Parameter,
    gradient: torch.Tensor,
    *,
    steps: int = 4,
) -> None:
    for _ in range(steps):
        regularizer.begin_step(1)
        parameter.grad = gradient.clone()
        regularizer.observe_after_backward()
        regularizer.finish_step()


def test_influence_damped_l2_protects_hot_coordinate() -> None:
    parameter = nn.Parameter(torch.ones(1, 2))
    regularizer = InfluenceDampedL2((parameter,), history_length=4)
    observe_repeated_influence(
        regularizer,
        parameter,
        torch.tensor([[1.0, 3.0]]),
    )
    assert parameter.grad is not None
    parameter.grad.zero_()

    prepared = regularizer.prepare_penalty()
    regularizer.apply_penalty_gradient(prepared, 1.0)

    expected_influence = torch.tensor([[0.2, 1.8]])
    expected_multiplier = (1.0 + expected_influence).rsqrt()
    torch.testing.assert_close(prepared.influences[0], expected_influence)
    torch.testing.assert_close(parameter.grad, expected_multiplier)
    assert prepared.measurement.mean_influence == pytest.approx(1.0)
    assert parameter.grad[0, 1] < parameter.grad[0, 0]


def test_influence_damped_l2_is_invariant_to_tensor_gradient_scale() -> None:
    first = nn.Parameter(torch.tensor([[0.5, -0.25]]))
    second = nn.Parameter(first.detach().clone())
    first_regularizer = InfluenceDampedL2((first,), history_length=4)
    second_regularizer = InfluenceDampedL2((second,), history_length=4)
    observe_repeated_influence(
        first_regularizer,
        first,
        torch.tensor([[1.0, 3.0]]),
    )
    observe_repeated_influence(
        second_regularizer,
        second,
        torch.tensor([[10.0, 30.0]]),
    )

    first_prepared = first_regularizer.prepare_penalty()
    second_prepared = second_regularizer.prepare_penalty()

    torch.testing.assert_close(
        first_prepared.influences[0], second_prepared.influences[0]
    )
    torch.testing.assert_close(first_prepared.gradients[0], second_prepared.gradients[0])


def test_influence_damped_l2_reported_penalty_matches_gradient() -> None:
    parameter = nn.Parameter(torch.tensor([[0.5, -0.25]]))
    regularizer = InfluenceDampedL2((parameter,), history_length=4)
    observe_repeated_influence(
        regularizer,
        parameter,
        torch.tensor([[1.0, 3.0]]),
    )

    prepared = regularizer.prepare_penalty()
    epsilon = 1.0e-4
    numerical: list[float] = []
    for coordinate in range(parameter.numel()):
        original = parameter.flatten()[coordinate].item()
        with torch.no_grad():
            parameter.flatten()[coordinate] = original + epsilon
        plus = regularizer.prepare_penalty().measurement.raw_penalty
        with torch.no_grad():
            parameter.flatten()[coordinate] = original - epsilon
        minus = regularizer.prepare_penalty().measurement.raw_penalty
        with torch.no_grad():
            parameter.flatten()[coordinate] = original
        numerical.append((plus - minus) / (2.0 * epsilon))

    assert prepared.gradients[0].flatten().tolist() == pytest.approx(
        numerical, rel=2.0e-3
    )


def test_influence_motion_measurement_reports_positive_association() -> None:
    parameter = nn.Parameter(torch.ones(1, 3))
    regularizer = InfluenceDampedL2((parameter,), history_length=4)
    observe_repeated_influence(
        regularizer,
        parameter,
        torch.tensor([[1.0, 2.0, 4.0]]),
    )
    before = (parameter.detach().clone(),)
    with torch.no_grad():
        parameter.add_(torch.tensor([[0.01, 0.02, 0.04]]))

    motion = regularizer.measure_motion(before)

    assert motion.update_rms > 0.0
    assert motion.log_energy_correlation == pytest.approx(1.0, abs=1.0e-5)


def test_microbatch_energy_survives_opposing_gradient_cancellation() -> None:
    parameter = nn.Parameter(torch.ones(1, 1))
    regularizer = ContributionAdjustedL1((parameter,))
    regularizer.begin_step(2)

    parameter.grad = torch.tensor([[1.0]])  # +2 gradient, scaled by 1/2
    regularizer.observe_after_backward()
    parameter.grad = torch.tensor([[0.0]])  # then -2/2, cumulative gradient cancels
    regularizer.observe_after_backward()
    regularizer.finish_step()

    assert parameter.grad.item() == 0.0
    assert regularizer.current_event_mean == pytest.approx(4.0)


def test_declared_microbatch_count_is_enforced() -> None:
    parameter = nn.Parameter(torch.ones(1, 1))
    regularizer = ContributionAdjustedL1((parameter,))
    regularizer.begin_step(2)
    parameter.grad = torch.ones_like(parameter)
    regularizer.observe_after_backward()

    with pytest.raises(RuntimeError, match="observation count"):
        regularizer.finish_step()


def test_contribution_adjusted_l1_protects_hot_coordinate() -> None:
    parameter = nn.Parameter(torch.ones(1, 2))
    regularizer = ContributionAdjustedL1((parameter,), contribution_epsilon=1.0e-8)
    regularizer.begin_step(1)
    parameter.grad = torch.tensor([[1.0, 2.0]])
    regularizer.observe_after_backward()
    regularizer.finish_step()
    parameter.grad.zero_()

    penalty = regularizer.prepare_penalty()
    regularizer.apply_penalty_gradient(penalty, 1.0)

    assert parameter.grad[0, 0].item() == pytest.approx(
        2.0 * parameter.grad[0, 1].item(), rel=1.0e-4
    )


def test_reported_penalty_value_matches_prepared_gradient() -> None:
    parameter = nn.Parameter(torch.tensor([[0.5, -0.25]]))
    regularizer = ContributionAdjustedL1((parameter,), history_length=4)
    regularizer.begin_step(1)
    parameter.grad = torch.tensor([[1.0, 2.0]])
    regularizer.observe_after_backward()
    regularizer.finish_step()

    prepared = regularizer.prepare_penalty()
    epsilon = 1.0e-4
    numerical: list[float] = []
    for coordinate in range(parameter.numel()):
        original = parameter.flatten()[coordinate].item()
        with torch.no_grad():
            parameter.flatten()[coordinate] = original + epsilon
        plus = regularizer.prepare_penalty().measurement.raw_penalty
        with torch.no_grad():
            parameter.flatten()[coordinate] = original - epsilon
        minus = regularizer.prepare_penalty().measurement.raw_penalty
        with torch.no_grad():
            parameter.flatten()[coordinate] = original
        numerical.append((plus - minus) / (2.0 * epsilon))

    assert prepared.gradients[0].flatten().tolist() == pytest.approx(
        numerical, rel=2.0e-3
    )


def test_running_hamming_tally_matches_direct_long_history() -> None:
    history_length = 8
    events = tuple(float(value) for value in range(1, 13))
    parameter = nn.Parameter(torch.ones(1, 1))
    regularizer = ContributionAdjustedL1((parameter,), history_length=history_length)
    for event in events:
        regularizer.begin_step(1)
        parameter.grad = torch.tensor([[event**0.5]])
        regularizer.observe_after_backward()
        regularizer.finish_step()

    newest_first = tuple(reversed(events[-history_length:]))
    expected = sum(
        weight * event
        for weight, event in zip(
            normalized_hamming(history_length), newest_first, strict=True
        )
    )
    measurement = regularizer.prepare_penalty().measurement
    assert measurement.mean_sqrt_contribution == pytest.approx(expected**0.5)


def test_running_hamming_tally_has_small_long_run_drift() -> None:
    history_length = 64
    generator = torch.Generator().manual_seed(912_559)
    events = torch.rand(5_000, generator=generator).mul_(4.0).add_(1.0e-4)
    parameter = nn.Parameter(torch.ones(1, 1))
    regularizer = ContributionAdjustedL1((parameter,), history_length=history_length)
    for event in events:
        regularizer.begin_step(1)
        parameter.grad = event.sqrt().reshape(1, 1)
        regularizer.observe_after_backward()
        regularizer.finish_step()

    newest_first = tuple(float(value) for value in reversed(events[-history_length:]))
    expected = sum(
        weight * event
        for weight, event in zip(
            normalized_hamming(history_length), newest_first, strict=True
        )
    )
    actual = regularizer.prepare_penalty().measurement.mean_sqrt_contribution
    assert actual == pytest.approx(expected**0.5, rel=2.0e-4)


def test_ratio_controller_converges_to_requested_gradient_ratio() -> None:
    controller = GradientNormRatioController(target_ratio=0.1)
    for _ in range(200):
        controller.update(raw_penalty_gradient_norm=2.0, task_gradient_norm=4.0)

    assert controller.lambda_value * 2.0 / 4.0 == pytest.approx(0.1, rel=1.0e-4)


def test_ratio_controller_tracks_large_penalty_scale_change() -> None:
    controller = GradientNormRatioController(target_ratio=0.1)
    for penalty in (2.0, 200.0):
        for _ in range(100):
            controller.update(
                raw_penalty_gradient_norm=penalty,
                task_gradient_norm=4.0,
            )
        assert controller.lambda_value * penalty / 4.0 == pytest.approx(0.1, rel=1.0e-4)


def test_ratio_controller_reports_saturation_through_achieved_ratio() -> None:
    controller = GradientNormRatioController(
        target_ratio=0.1,
        minimum_lambda=1.0e-8,
        maximum_lambda=10.0,
    )
    for _ in range(200):
        controller.update(raw_penalty_gradient_norm=0.02, task_gradient_norm=4.0)

    assert controller.lambda_value == pytest.approx(10.0)
    assert controller.lambda_value * 0.02 / 4.0 == pytest.approx(0.05)


def test_ratio_controller_hamming_filter_has_finite_history() -> None:
    controller = GradientNormRatioController(target_ratio=0.1, history_length=64)
    controller.update(raw_penalty_gradient_norm=1000.0, task_gradient_norm=1.0)
    for _ in range(64):
        controller.update(raw_penalty_gradient_norm=1.0, task_gradient_norm=1.0)

    assert controller.filtered_log_scale_ratio == pytest.approx(0.0, abs=1.0e-12)
