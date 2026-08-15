"""Update-neighborhood tests.

Author: Carter Schonwald
"""

from __future__ import annotations

import math

import torch
from torch import nn

from phase_the_first.perturbation import (
    UpdateConeDistribution,
    UpdateConeResult,
    select_update_cone_candidate,
)


def _run_cone(distribution: UpdateConeDistribution) -> tuple[nn.Parameter, UpdateConeResult]:
    parameter = nn.Parameter(torch.tensor([1.0, 0.0], dtype=torch.float64))
    snapshot = torch.zeros_like(parameter)
    generator = torch.Generator(device="cpu").manual_seed(1847293651)

    def ordinary_is_best() -> torch.Tensor:
        target = torch.tensor([1.0, 0.0], dtype=parameter.dtype)
        return (parameter - target).square().sum()

    result = select_update_cone_candidate(
        [parameter],
        [snapshot],
        ordinary_is_best,
        distribution=distribution,
        radial_sigma=0.25,
        angular_sigma=0.2,
        angular_aperture=0.3,
        generator=generator,
        candidate_count=4,
        binomial_trials=4,
    )
    return parameter, result


def test_clipped_gaussian_cone_keeps_exact_adam_candidate_on_rejection() -> None:
    parameter, result = _run_cone("clipped_gaussian")

    assert result.selected_candidate == 0
    assert result.candidate_losses[0] == 0.0
    assert result.candidate_noise_rms[0] == 0.0
    assert result.candidate_radial_multipliers[0] == 1.0
    assert result.candidate_angular_offsets[0] == 0.0
    assert all(abs(angle) <= 0.3 for angle in result.candidate_angular_offsets)
    torch.testing.assert_close(
        parameter, torch.tensor([1.0, 0.0], dtype=torch.float64)
    )


def test_centered_binomial_cone_is_reproducible_and_on_its_lattice() -> None:
    parameter_a, result_a = _run_cone("centered_binomial")
    parameter_b, result_b = _run_cone("centered_binomial")

    assert result_a == result_b
    torch.testing.assert_close(parameter_a, parameter_b, rtol=0.0, atol=0.0)
    for multiplier in result_a.candidate_radial_multipliers[1:]:
        standardized = (multiplier - 1.0) / 0.25
        assert math.isclose(standardized, round(standardized), abs_tol=1.0e-12)


def test_zero_adam_displacement_is_not_turned_into_a_kick() -> None:
    parameter = nn.Parameter(torch.tensor([0.25, -0.5], dtype=torch.float64))
    snapshot = parameter.detach().clone()
    original = parameter.detach().clone()
    result = select_update_cone_candidate(
        [parameter],
        [snapshot],
        lambda: parameter.square().sum(),
        distribution="clipped_gaussian",
        radial_sigma=0.25,
        angular_sigma=0.2,
        angular_aperture=0.3,
        generator=torch.Generator(device="cpu").manual_seed(7),
        candidate_count=3,
    )

    assert result.update_rms == 0.0
    assert result.candidate_noise_rms == (0.0, 0.0, 0.0)
    torch.testing.assert_close(parameter, original, rtol=0.0, atol=0.0)


def test_invalid_update_cone_configuration_fails_closed() -> None:
    parameter = nn.Parameter(torch.ones(2))
    snapshot = torch.zeros_like(parameter)
    generator = torch.Generator(device="cpu").manual_seed(3)

    for radial_sigma, angular_sigma in ((0.0, 0.0), (-0.1, 0.2)):
        try:
            select_update_cone_candidate(
                [parameter],
                [snapshot],
                lambda: parameter.square().sum(),
                distribution="clipped_gaussian",
                radial_sigma=radial_sigma,
                angular_sigma=angular_sigma,
                angular_aperture=0.3,
                generator=generator,
            )
        except ValueError:
            pass
        else:
            raise AssertionError("invalid cone configuration was accepted")
