from __future__ import annotations

import pytest
import torch
from torch import nn

from phase_the_first.line_search import select_sgd_line_search_candidate


def test_line_search_selects_best_step_on_quadratic() -> None:
    parameter = nn.Parameter(torch.tensor([1.0]))
    parameter.grad = torch.tensor([1.0])
    base = [parameter.detach().clone()]

    result = select_sgd_line_search_candidate(
        [parameter],
        base,
        lambda: parameter.square().sum(),
        center_step=0.5,
        weight_decay=0.0,
    )

    assert result.candidate_steps == (0.0, 0.25, 0.5, 1.0)
    assert result.selected_candidate == 3
    assert torch.equal(parameter, torch.zeros_like(parameter))


def test_zero_step_restores_parameters_when_every_update_is_worse() -> None:
    parameter = nn.Parameter(torch.tensor([0.0]))
    parameter.grad = torch.tensor([1.0])
    base = [parameter.detach().clone()]

    result = select_sgd_line_search_candidate(
        [parameter],
        base,
        lambda: parameter.square().sum(),
        center_step=0.5,
        weight_decay=0.0,
    )

    assert result.selected_step == 0.0
    assert torch.equal(parameter, torch.zeros_like(parameter))


def test_matrix_weight_decay_is_part_of_searched_direction() -> None:
    parameter = nn.Parameter(torch.tensor([[1.0]]))
    parameter.grad = torch.zeros_like(parameter)
    base = [parameter.detach().clone()]

    result = select_sgd_line_search_candidate(
        [parameter],
        base,
        lambda: parameter.square().sum(),
        center_step=1.0,
        weight_decay=0.25,
    )

    assert result.selected_step == 2.0
    assert torch.equal(parameter, torch.tensor([[0.5]]))


def test_nonfinite_objective_restores_base_and_fails() -> None:
    parameter = nn.Parameter(torch.tensor([2.0]))
    parameter.grad = torch.tensor([1.0])
    base = [parameter.detach().clone()]

    with pytest.raises(FloatingPointError, match="not finite"):
        select_sgd_line_search_candidate(
            [parameter],
            base,
            lambda: torch.tensor(float("nan")),
            center_step=1.0,
            weight_decay=0.0,
        )

    assert parameter.item() == 2.0


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_line_search_scale_is_rejected(value: float) -> None:
    parameter = nn.Parameter(torch.tensor([2.0]))
    parameter.grad = torch.tensor([1.0])

    with pytest.raises(ValueError):
        select_sgd_line_search_candidate(
            [parameter],
            [parameter.detach().clone()],
            lambda: parameter.square().sum(),
            center_step=value,
            weight_decay=0.0,
        )
