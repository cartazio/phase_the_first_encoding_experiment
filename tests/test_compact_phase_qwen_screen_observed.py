"""Focused checks for the screen's emitted-coefficient optimizer treatment."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from torch import nn

PRIME_PHASE = (
    Path(__file__).parents[1]
    / "experiments"
    / "language_models"
    / "prime_phase_coordinate"
)
sys.path.insert(0, str(PRIME_PHASE))

from compact_phase_qwen_screen import sine_observations  # noqa: E402

from phase_the_first.compact_circle_linear import (  # noqa: E402
    replace_linear_maps_with_compact_sine_,
)
from phase_the_first.observed_space_adam import SineObservedAdamW  # noqa: E402


def _compact_toy_model() -> nn.Sequential:
    torch.manual_seed(20260811)
    model = nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Linear(8, 4))
    replace_linear_maps_with_compact_sine_(model)
    return model


def test_sine_observations_cover_every_trainable_parameter() -> None:
    model = _compact_toy_model()
    observations = sine_observations(model)
    observed = {id(item.angle) for item in observations}
    trainable = {
        id(parameter) for parameter in model.parameters() if parameter.requires_grad
    }
    assert observed == trainable
    names = [item.name for item in observations]
    assert len(names) == len(set(names))
    assert all(item.amplitude > 0.0 for item in observations)


def test_sine_observations_refuse_partial_coverage() -> None:
    model = _compact_toy_model()
    stray = nn.Linear(4, 4)
    hybrid = nn.Sequential(model, stray)
    with pytest.raises(ValueError, match="complete compact coverage"):
        sine_observations(hybrid)


def test_observed_step_preserves_circle_domain_and_moves_loss() -> None:
    model = _compact_toy_model()
    optimizer = SineObservedAdamW(
        sine_observations(model), lr=1.0e-2, weight_decay=0.0
    )
    inputs = torch.randn(32, 6, generator=torch.Generator().manual_seed(7))
    targets = torch.randn(32, 4, generator=torch.Generator().manual_seed(8))
    first_loss = None
    for _ in range(5):
        loss = torch.nn.functional.mse_loss(model(inputs), targets)
        if first_loss is None:
            first_loss = float(loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.clip_observed_grad_norm_(1.0)
        optimizer.step()
    assert first_loss is not None
    final_loss = float(torch.nn.functional.mse_loss(model(inputs), targets))
    assert final_loss < first_loss
    statistics = optimizer.last_statistics
    assert statistics["proposal_scalars"] > 0
    assert statistics["minimum_poststep_observation_jacobian"] > 0.0
