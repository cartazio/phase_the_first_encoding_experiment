from __future__ import annotations

import math

import torch

from phase_the_first.typed_program_controllers import (
    ContinuousFitConfig,
    ScalarCMLConfig,
    SparseFitConfig,
    deletion_loss_delta,
    deletion_loss_increase,
    fit_dense_typed,
    fit_matched_mlp,
    initial_scalar_support,
    initial_typed_support,
    run_scalar_cml,
    run_typed_controller,
    scalar_per_example_gradient_energy,
    zero_gate_birth_score,
)
from phase_the_first.typed_program_models import (
    DenseTypedWord,
    HardTypedWord,
    MatchedRecurrentMLP,
    ScalarCoordinateWord,
)
from phase_the_first.typed_program_recovery import (
    RecoveryDatasetConfig,
    build_typed_program_dictionary,
    generate_recovery_dataset,
)

DICTIONARY_ROOT = (
    "c2b5342bfeababa188772043970788c9e1e95e404ae2449e13746fbb7fa7ab1d"
)
TRAINING_ROOT = (
    "456bc12fa68a7be5454da31f726b16444c562e60ef31e2319d2df99d23fbea28"
)
SUPPORT_ROOT = (
    "50726e797cdf75c7b041019b32127580b92634a2df4db4305c7507fb871c92b0"
)
CONTROLLER_ROOT = (
    "82dc239f05a16b8abc01f2d7a6077bf0614055703ac306a2132014f762033fe9"
)


def test_initial_support_is_replayable_and_has_one_atom_per_family() -> None:
    dictionary = build_typed_program_dictionary(DICTIONARY_ROOT)
    left = initial_typed_support(dictionary, support_root_seed_hex=SUPPORT_ROOT)
    right = initial_typed_support(dictionary, support_root_seed_hex=SUPPORT_ROOT)

    assert left == right
    assert tuple(dictionary.by_id[atom_id].family for atom_id in left) == (
        dictionary.family_names
    )


def test_zero_gate_and_deletion_probes_are_nonnegative_and_side_effect_free() -> None:
    dictionary = build_typed_program_dictionary(DICTIONARY_ROOT)
    dataset = generate_recovery_dataset(
        dictionary,
        RecoveryDatasetConfig(DICTIONARY_ROOT, sample_count=3),
    )
    model = HardTypedWord(
        dictionary,
        dictionary.teacher_atom_ids,
        training_root_seed_hex=TRAINING_ROOT,
    )
    with torch.no_grad():
        model.atom_parameters.copy_(
            torch.tensor(dictionary.teacher_parameters, dtype=torch.float64)
        )
    before = model.atom_parameters.detach().clone()

    birth = zero_gate_birth_score(
        model,
        dataset,
        family_index=0,
        candidate_atom_id=dictionary.teacher_atom_ids[0] + 2,
    )
    deletion = deletion_loss_increase(model, dataset, family_index=0)
    signed_deletion = deletion_loss_delta(model, dataset, family_index=0)

    assert birth >= 0.0
    assert deletion > 0.0
    assert signed_deletion == deletion
    torch.testing.assert_close(model.atom_parameters, before, rtol=0.0, atol=0.0)


def test_random_controller_preserves_sparse_allocation_and_event_accounting() -> None:
    dictionary = build_typed_program_dictionary(DICTIONARY_ROOT)
    training = generate_recovery_dataset(
        dictionary,
        RecoveryDatasetConfig(DICTIONARY_ROOT, sample_count=5),
    )
    config = SparseFitConfig(
        initial_steps=1,
        probation_steps=1,
        final_steps=1,
        event_count=2,
    )
    result = run_typed_controller(
        dictionary,
        training,
        training,
        training,
        training_root_seed_hex=TRAINING_ROOT,
        support_root_seed_hex=SUPPORT_ROOT,
        controller_root_seed_hex=CONTROLLER_ROOT,
        config=config,
        policy="random_birth_death",
    )

    assert result.model.mutable_parameter_count == 12
    assert len(result.model.support) == 6
    assert len(result.events) == 2
    assert result.optimizer_steps == 4
    assert result.attempted_optimizer_steps == 6
    assert result.branch_optimizer_steps == 4
    assert result.candidate_branch_trials == 2
    assert result.training_target_exposures == 30
    assert result.retained_training_target_exposures == 20
    assert result.admission_target_queries == 30
    assert result.selector_probes == 0
    assert result.birth_vjp_evaluations == 0
    assert result.deletion_interventions == 0
    assert result.probe_target_queries == 0
    assert all(event.birth_score is None for event in result.events)
    assert all(event.deletion_loss_delta is None for event in result.events)


def test_rejected_swap_retains_equally_trained_incumbent_branch() -> None:
    dictionary = build_typed_program_dictionary(DICTIONARY_ROOT)
    dataset = generate_recovery_dataset(
        dictionary,
        RecoveryDatasetConfig(DICTIONARY_ROOT, sample_count=5),
    )
    rejected = run_typed_controller(
        dictionary,
        dataset,
        dataset,
        dataset,
        training_root_seed_hex=TRAINING_ROOT,
        support_root_seed_hex=SUPPORT_ROOT,
        controller_root_seed_hex=CONTROLLER_ROOT,
        config=SparseFitConfig(
            initial_steps=1,
            probation_steps=1,
            final_steps=1,
            event_count=1,
            minimum_improvement=1.0e9,
        ),
        policy="random_birth_death",
    )
    uninterrupted = run_typed_controller(
        dictionary,
        dataset,
        dataset,
        dataset,
        training_root_seed_hex=TRAINING_ROOT,
        support_root_seed_hex=SUPPORT_ROOT,
        controller_root_seed_hex=CONTROLLER_ROOT,
        config=SparseFitConfig(
            initial_steps=2,
            probation_steps=0,
            final_steps=1,
            event_count=0,
        ),
        policy="random_birth_death",
    )

    assert rejected.events[0].accepted is False
    assert rejected.model.support == uninterrupted.model.support
    torch.testing.assert_close(
        rejected.model.atom_parameters,
        uninterrupted.model.atom_parameters,
        rtol=0.0,
        atol=0.0,
    )


def test_random_controller_does_not_repeat_rejected_swap() -> None:
    dictionary = build_typed_program_dictionary(DICTIONARY_ROOT)
    dataset = generate_recovery_dataset(
        dictionary,
        RecoveryDatasetConfig(DICTIONARY_ROOT, sample_count=3),
    )
    result = run_typed_controller(
        dictionary,
        dataset,
        dataset,
        dataset,
        training_root_seed_hex=TRAINING_ROOT,
        support_root_seed_hex=SUPPORT_ROOT,
        controller_root_seed_hex=CONTROLLER_ROOT,
        config=SparseFitConfig(
            initial_steps=1,
            probation_steps=1,
            final_steps=1,
            event_count=12,
            minimum_improvement=1.0e9,
        ),
        policy="random_birth_death",
    )
    pairs = tuple(
        (event.retired_atom_id, event.proposed_atom_id)
        for event in result.events
    )

    assert len(set(pairs)) == len(pairs)


def test_exhaustive_swap_diagnostic_ranks_selector_against_every_one_swap() -> None:
    dictionary = build_typed_program_dictionary(DICTIONARY_ROOT)
    dataset = generate_recovery_dataset(
        dictionary,
        RecoveryDatasetConfig(DICTIONARY_ROOT, sample_count=2),
    )
    result = run_typed_controller(
        dictionary,
        dataset,
        dataset,
        dataset,
        training_root_seed_hex=TRAINING_ROOT,
        support_root_seed_hex=SUPPORT_ROOT,
        controller_root_seed_hex=CONTROLLER_ROOT,
        config=SparseFitConfig(
            initial_steps=1,
            probation_steps=1,
            final_steps=1,
            event_count=1,
            exhaustive_swap_diagnostics=True,
        ),
        policy="typed_cml",
    )
    event = result.events[0]
    legal_one_swaps = len(dictionary.legal_atoms) - len(dictionary.family_names)

    assert result.candidate_branch_trials == legal_one_swaps
    assert event.diagnostic_candidate_trials == legal_one_swaps - 1
    assert event.selected_candidate_rank is not None
    assert 1 <= event.selected_candidate_rank <= legal_one_swaps
    assert event.oracle_retired_atom_id is not None
    assert event.oracle_proposed_atom_id is not None
    assert event.oracle_paired_improvement is not None
    assert event.oracle_paired_improvement >= event.paired_improvement


def test_typed_controller_records_separate_finite_retirement_and_birth_evidence() -> None:
    dictionary = build_typed_program_dictionary(DICTIONARY_ROOT)
    dataset = generate_recovery_dataset(
        dictionary,
        RecoveryDatasetConfig(DICTIONARY_ROOT, sample_count=3),
    )
    result = run_typed_controller(
        dictionary,
        dataset,
        dataset,
        dataset,
        training_root_seed_hex=TRAINING_ROOT,
        support_root_seed_hex=SUPPORT_ROOT,
        controller_root_seed_hex=CONTROLLER_ROOT,
        config=SparseFitConfig(
            initial_steps=1,
            probation_steps=1,
            final_steps=1,
            event_count=1,
        ),
        policy="typed_cml",
    )
    event = result.events[0]

    assert event.birth_score is not None and event.birth_score > 0.0
    assert event.deletion_loss_delta is not None
    assert math.isfinite(event.birth_score)
    assert math.isfinite(event.deletion_loss_delta)
    assert 1 <= event.selector_probes <= 15
    assert event.paired_improvement == (
        event.incumbent_validation_loss_after - event.validation_loss_after
    )
    assert result.birth_vjp_evaluations == event.selector_probes * 3
    assert result.deletion_interventions == 6
    assert result.probe_target_queries == result.birth_vjp_evaluations + 18


def test_dense_group_shrinkage_and_mlp_fit_share_endpoint_contract() -> None:
    dictionary = build_typed_program_dictionary(DICTIONARY_ROOT)
    dataset = generate_recovery_dataset(
        dictionary,
        RecoveryDatasetConfig(DICTIONARY_ROOT, sample_count=5),
    )
    dense = DenseTypedWord(
        dictionary, training_root_seed_hex=TRAINING_ROOT
    )
    shrinkage = DenseTypedWord(
        dictionary, training_root_seed_hex=TRAINING_ROOT
    )
    mlp = MatchedRecurrentMLP(training_root_seed_hex=TRAINING_ROOT)

    fit_dense_typed(dense, dataset, config=ContinuousFitConfig(steps=1))
    fit_dense_typed(
        shrinkage,
        dataset,
        config=ContinuousFitConfig(steps=1, group_shrinkage=0.1),
    )
    fit_matched_mlp(mlp, dataset, config=ContinuousFitConfig(steps=1))

    assert dense.mutable_parameter_count == shrinkage.mutable_parameter_count == 128
    assert mlp.mutable_parameter_count == 128
    assert torch.isfinite(dense.loss(dataset))
    assert torch.isfinite(shrinkage.loss(dataset))
    assert torch.isfinite(mlp.loss(dataset))


def test_scalar_cml_churns_twelve_physical_coordinates_with_bounded_probes() -> None:
    dictionary = build_typed_program_dictionary(DICTIONARY_ROOT)
    dataset = generate_recovery_dataset(
        dictionary,
        RecoveryDatasetConfig(DICTIONARY_ROOT, sample_count=3),
    )
    initial = initial_scalar_support(
        dictionary, support_root_seed_hex=SUPPORT_ROOT
    )
    config = ScalarCMLConfig(
        initial_steps=1,
        collection_steps=1,
        final_steps=1,
        event_count=2,
        candidate_probe_count=3,
        protection_events=1,
    )
    result = run_scalar_cml(
        dictionary,
        dataset,
        dataset,
        training_root_seed_hex=TRAINING_ROOT,
        support_root_seed_hex=SUPPORT_ROOT,
        controller_root_seed_hex=CONTROLLER_ROOT,
        config=config,
    )

    assert result.initial_support == initial
    assert result.model.mutable_parameter_count == 12
    assert len(result.model.support) == 12
    assert len(set(result.model.support)) == 12
    assert len(result.events) == 2
    assert result.selector_probes == 6
    assert result.optimizer_steps == 4


def test_scalar_contribution_event_is_mean_per_example_gradient_energy() -> None:
    dictionary = build_typed_program_dictionary(DICTIONARY_ROOT)
    dataset = generate_recovery_dataset(
        dictionary,
        RecoveryDatasetConfig(DICTIONARY_ROOT, sample_count=3),
    )
    support = initial_scalar_support(
        dictionary, support_root_seed_hex=SUPPORT_ROOT
    )
    model = ScalarCoordinateWord(
        dictionary,
        support,
        training_root_seed_hex=TRAINING_ROOT,
    )

    measured = scalar_per_example_gradient_energy(model, dataset)
    expected: list[torch.Tensor] = []
    for index in range(dataset.initial.shape[0]):
        prediction = model(
            dataset.initial[index : index + 1],
            dataset.depths[index : index + 1],
        )
        loss = torch.mean((prediction - dataset.targets[index : index + 1]) ** 2)
        gradient = torch.autograd.grad(loss, model.scalar_parameters)[0]
        expected.append(gradient.square())

    torch.testing.assert_close(
        measured, torch.stack(expected).mean(dim=0), rtol=0.0, atol=0.0
    )
