from __future__ import annotations

import torch

from phase_the_first.typed_program_controllers import (
    SparseFitConfig,
    deletion_loss_increase,
    initial_typed_support,
    run_typed_controller,
    zero_gate_birth_score,
)
from phase_the_first.typed_program_models import HardTypedWord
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

    assert birth >= 0.0
    assert deletion > 0.0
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
    assert result.selector_probes == 0
