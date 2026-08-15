from __future__ import annotations

from typing import cast

import pytest
import torch

from phase_the_first.fourier_recurrence import StagewiseComplexButterflyBank
from phase_the_first.fourier_recurrence_experiment import (
    TRAINED_MODEL_NAMES,
    FourierRecurrenceConfig,
    complex_panel,
    cyclic_stage_mappings,
    evaluate_fourier_model,
    evaluate_training_objectives,
    resource_accounting,
    train_fourier_recurrence,
)

ROOT_A = "11" * 32
ROOT_B = "22" * 32
ROOT_C = "33" * 32


def config(*, steps: int = 1) -> FourierRecurrenceConfig:
    return FourierRecurrenceConfig(
        initialization_root_seed_hex=ROOT_A,
        training_root_seed_hex=ROOT_B,
        evaluation_root_seed_hex=ROOT_C,
        steps=steps,
        training_examples_per_length=2,
        evaluation_examples_per_length=2,
    )


def test_panels_are_domain_deterministic_and_root_separated() -> None:
    first = complex_panel(ROOT_A, domain="alpha", examples=3, length=8)
    replay = complex_panel(ROOT_A, domain="alpha", examples=3, length=8)
    other_domain = complex_panel(ROOT_A, domain="beta", examples=3, length=8)
    other_root = complex_panel(ROOT_B, domain="alpha", examples=3, length=8)

    assert torch.equal(first, replay)
    assert not torch.equal(first, other_domain)
    assert not torch.equal(first, other_root)


def test_cyclic_mappings_cover_seen_stages_without_held_out_indices() -> None:
    mappings = cyclic_stage_mappings(3, physical_stages=4)

    assert mappings == ((0, 1, 2), (1, 2, 3), (2, 3, 0), (3, 0, 1))
    assert {physical for mapping in mappings for physical in mapping} == set(range(4))


def test_training_keeps_all_held_out_stage_parameters_untouched() -> None:
    treatment = config()
    initial = StagewiseComplexButterflyBank(
        treatment.maximum_stage_count,
        seed=treatment.stagewise_initialization_seed,
    )

    outcome = train_fourier_recurrence(treatment)

    torch.testing.assert_close(
        outcome.prefix.coefficients[treatment.trained_stage_count :],
        initial.coefficients[treatment.trained_stage_count :],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        outcome.balanced.coefficients[treatment.trained_stage_count :],
        initial.coefficients[treatment.trained_stage_count :],
        rtol=0,
        atol=0,
    )


def test_training_preserves_loss_selected_and_final_states() -> None:
    treatment = config(steps=3)
    outcome = train_fourier_recurrence(treatment)

    assert set(outcome.models()) == set(outcome.final_models())
    for name in TRAINED_MODEL_NAMES:
        losses = outcome.losses[name]
        assert outcome.best_preupdate_steps[name] == losses.index(min(losses))
        assert outcome.best_preupdate_losses[name] == min(losses)
    selected_objectives = evaluate_training_objectives(
        {
            "shared_learned": outcome.shared,
            "prefix_stagewise": outcome.prefix,
            "balanced_seen_stagewise": outcome.balanced,
        },
        treatment,
    )
    assert selected_objectives == pytest.approx(
        outcome.best_preupdate_losses,
        rel=1.0e-6,
        abs=1.0e-12,
    )


def test_resource_accounting_keeps_balancing_augmentation_explicit() -> None:
    treatment = FourierRecurrenceConfig(
        initialization_root_seed_hex=ROOT_A,
        training_root_seed_hex=ROOT_B,
        evaluation_root_seed_hex=ROOT_C,
    )

    accounting = resource_accounting(treatment)

    assert accounting["whole_transform_targets_per_step"] == {
        "shared_learned": 256,
        "prefix_stagewise": 256,
        "balanced_seen_stagewise": 1024,
    }
    assert accounting["butterfly_applications_per_step"] == {
        "shared_learned": 3_136,
        "prefix_stagewise": 3_136,
        "balanced_seen_stagewise": 12_544,
    }
    assert accounting["held_out_physical_stage_training_applications"] == [0, 0, 0, 0]


def test_exact_oracle_metrics_are_numerically_small() -> None:
    left = complex_panel(ROOT_A, domain="left", examples=2, length=32)
    right = complex_panel(ROOT_A, domain="right", examples=2, length=32)

    metrics = evaluate_fourier_model(None, left, right)
    forward = metrics["forward_vs_factored_oracle"]
    direct = metrics["factored_oracle_vs_external_dft"]
    convolution = metrics["circular_convolution"]

    assert isinstance(forward, dict)
    assert isinstance(direct, dict)
    assert isinstance(convolution, dict)
    typed_forward = cast(dict[str, float], forward)
    typed_direct = cast(dict[str, float], direct)
    typed_convolution = cast(dict[str, float], convolution)
    assert typed_forward["maximum_absolute_error"] == 0.0
    assert typed_direct["maximum_absolute_error"] < 1.0e-4
    assert typed_convolution["maximum_absolute_error"] < 1.0e-4
