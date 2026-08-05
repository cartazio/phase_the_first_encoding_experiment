from __future__ import annotations

import torch
from torch import nn

from phase_the_first.perturbation import select_gaussian_update_candidate


def test_rejected_perturbation_restores_ordinary_candidate() -> None:
    parameter = nn.Parameter(torch.zeros(32))
    pre_update = [torch.full_like(parameter, -1.0)]
    generator = torch.Generator().manual_seed(7)

    result = select_gaussian_update_candidate(
        [parameter],
        pre_update,
        lambda: parameter.square().sum(),
        sigma=0.05,
        generator=generator,
    )

    assert not result.accepted
    assert torch.equal(parameter, torch.zeros_like(parameter))
    assert result.candidate_losses[1] > result.ordinary_loss


def test_better_perturbation_is_retained() -> None:
    parameter = nn.Parameter(torch.zeros(32))
    pre_update = [torch.full_like(parameter, -1.0)]
    generator = torch.Generator().manual_seed(11)

    result = select_gaussian_update_candidate(
        [parameter],
        pre_update,
        lambda: -parameter.square().sum(),
        sigma=0.05,
        generator=generator,
    )

    assert result.accepted
    assert torch.count_nonzero(parameter).item() == parameter.numel()
    assert result.selected_loss < result.ordinary_loss
    assert result.selected_noise_rms > 0.0


def test_improvement_below_threshold_is_a_rejected_tie() -> None:
    parameter = nn.Parameter(torch.zeros(32))
    pre_update = [torch.full_like(parameter, -1.0)]
    values = iter((torch.tensor(1.0), torch.tensor(0.9995)))

    result = select_gaussian_update_candidate(
        [parameter],
        pre_update,
        lambda: next(values),
        sigma=1.0,
        generator=torch.Generator().manual_seed(13),
        minimum_improvement=0.001,
    )

    assert not result.accepted
    assert torch.equal(parameter, torch.zeros_like(parameter))


def test_best_of_four_replays_the_winning_noisy_candidate() -> None:
    parameter = nn.Parameter(torch.zeros(32))
    pre_update = [torch.full_like(parameter, -1.0)]
    values = iter(
        (
            torch.tensor(1.0),
            torch.tensor(0.875),
            torch.tensor(0.75),
            torch.tensor(0.8125),
        )
    )

    result = select_gaussian_update_candidate(
        [parameter],
        pre_update,
        lambda: next(values),
        sigma=1.0,
        generator=torch.Generator().manual_seed(17),
        candidate_count=4,
    )

    assert result.selected_candidate == 2
    assert result.candidate_losses == (1.0, 0.875, 0.75, 0.8125)
    assert torch.count_nonzero(parameter).item() == parameter.numel()
