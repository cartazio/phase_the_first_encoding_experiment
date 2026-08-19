# pyright: strict

"""Tests for the matched log-scaled complex training instrument.

Author: Carter Schonwald
"""

import torch

from phase_the_first.log_scaled_complex_training import (
    LogComplexState,
    MatchedComplexModel,
    sigmoid_log_scaled,
)


def test_log_complex_add_matches_cartesian_and_represents_cancellation() -> None:
    first_value = torch.tensor([[3.0 + 4.0j, 1.0 - 2.0j]], dtype=torch.complex64)
    second_value = torch.tensor([[-1.0 + 2.0j, 2.0 + 0.5j]], dtype=torch.complex64)
    first = LogComplexState.factor(first_value)
    second = LogComplexState.factor(second_value)

    torch.testing.assert_close(
        first.add(second).materialize(), first_value + second_value
    )
    zero = first.add(LogComplexState.factor(-first_value))
    assert torch.isneginf(zero.log_scale).all()
    torch.testing.assert_close(zero.direction, torch.tensor([[1.0 + 0.0j, 0.0 + 0.0j]]))


def test_huge_log_scaled_add_and_sigmoid_remain_finite() -> None:
    first = LogComplexState(
        torch.tensor([[1.0 + 0.0j, 0.0 + 0.0j]]), torch.tensor([[1000.0]])
    )
    second = LogComplexState(
        torch.tensor([[0.0 + 0.0j, 1.0 + 0.0j]]), torch.tensor([[999.0]])
    )

    result = first.add(second)
    gate = sigmoid_log_scaled(
        torch.tensor([-1.0, 0.0, 1.0]), torch.tensor([1000.0, 1000.0, 1000.0])
    )

    assert torch.isfinite(result.direction).all()
    assert torch.isfinite(result.log_scale).all()
    torch.testing.assert_close(gate, torch.tensor([0.0, 0.5, 1.0]))


def test_modes_share_parameters_and_both_backpropagate() -> None:
    common = {"vocab": 11, "width": 8, "heads": 2, "hidden_width": 16, "seed": 17}
    unit = MatchedComplexModel(**common, mode="unit")
    log_scaled = MatchedComplexModel(**common, mode="log_scaled")
    unit_state = unit.state_dict()
    log_state = log_scaled.state_dict()
    assert unit_state.keys() == log_state.keys()
    for name, value in unit_state.items():
        torch.testing.assert_close(value, log_state[name], rtol=0.0, atol=0.0)

    tokens = torch.arange(12).remainder(11).reshape(2, 6)
    for model in (unit, log_scaled):
        logits = model(tokens)
        loss = logits.square().mean()
        loss.backward()
        assert torch.isfinite(logits).all()
        for parameter in model.parameters():
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()
