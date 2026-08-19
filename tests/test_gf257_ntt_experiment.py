from __future__ import annotations

import torch

from phase_the_first.gf257_ntt import exact_butterfly_core, random_invertible_bank
from phase_the_first.gf257_ntt_experiment import (
    GF257NTTConfig,
    evaluate_gf257_ntt,
    field_panel,
    train_gf257_ntt,
)

ROOT_A = "11" * 32
ROOT_B = "22" * 32
ROOT_C = "33" * 32
ROOT_D = "44" * 32


def config() -> GF257NTTConfig:
    return GF257NTTConfig(
        prefix_initialization_root_seed_hex=ROOT_A,
        balanced_initialization_root_seed_hex=ROOT_B,
        training_root_seed_hex=ROOT_C,
        evaluation_root_seed_hex=ROOT_D,
        training_examples_per_length=8,
        evaluation_examples_per_length=4,
    )


def test_panels_are_domain_deterministic_and_root_separated() -> None:
    first = field_panel(ROOT_A, domain="alpha", examples=3, length=8)
    replay = field_panel(ROOT_A, domain="alpha", examples=3, length=8)
    other_domain = field_panel(ROOT_A, domain="beta", examples=3, length=8)
    other_root = field_panel(ROOT_B, domain="alpha", examples=3, length=8)

    assert torch.equal(first, replay)
    assert not torch.equal(first, other_domain)
    assert not torch.equal(first, other_root)


def test_exact_identification_recovers_seen_cores_and_preserves_heldout() -> None:
    treatment = config()
    initial_prefix = random_invertible_bank(
        treatment.maximum_stage_count,
        seed=treatment.prefix_initialization_seed,
    )
    initial_balanced = random_invertible_bank(
        treatment.maximum_stage_count,
        seed=treatment.balanced_initialization_seed,
    )

    outcome = train_gf257_ntt(treatment)
    exact = exact_butterfly_core()

    assert outcome.shared == exact
    assert outcome.prefix.cores[: treatment.trained_stage_count] == (exact,) * 4
    assert outcome.balanced.cores[: treatment.trained_stage_count] == (exact,) * 4
    assert (
        outcome.prefix.cores[treatment.trained_stage_count :]
        == initial_prefix.cores[treatment.trained_stage_count :]
    )
    assert (
        outcome.balanced.cores[treatment.trained_stage_count :]
        == initial_balanced.cores[treatment.trained_stage_count :]
    )
    assert (
        outcome.prefix.cores[treatment.trained_stage_count :]
        != outcome.balanced.cores[treatment.trained_stage_count :]
    )


def test_evaluation_localizes_first_untouched_stage() -> None:
    treatment = config()
    outcome = train_gf257_ntt(treatment)

    evaluation = evaluate_gf257_ntt(outcome, treatment)

    for name in ("exact_analytic", "shared_inferred", "transported_shared"):
        assert evaluation[name]["all_exact_checks_pass"] is True
    for name in ("prefix_stagewise", "balanced_seen_stagewise"):
        stages = evaluation[name]["lengths"]["32"]["stagewise_forward"]
        assert all(stage["mismatched_values"] == 0 for stage in stages[:4])
        assert stages[4]["mismatched_values"] > 0
        assert evaluation[name]["lengths"]["32"]["roundtrip"]["mismatched_values"] == 0
