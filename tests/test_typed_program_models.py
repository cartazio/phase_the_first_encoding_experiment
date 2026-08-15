from __future__ import annotations

import torch

from phase_the_first.typed_program_models import (
    DenseTypedWord,
    HardTypedWord,
    MatchedRecurrentMLP,
    NativeComplexParameterWord,
    ScalarCoordinateWord,
)
from phase_the_first.typed_program_recovery import (
    RecoveryDatasetConfig,
    build_typed_program_dictionary,
    generate_recovery_dataset,
    teacher_matrix,
)

DICTIONARY_ROOT = (
    "c2b5342bfeababa188772043970788c9e1e95e404ae2449e13746fbb7fa7ab1d"
)
TRAINING_ROOT = (
    "456bc12fa68a7be5454da31f726b16444c562e60ef31e2319d2df99d23fbea28"
)


def test_hard_word_has_twelve_mutable_scalars_and_replays_initialization() -> None:
    dictionary = build_typed_program_dictionary(DICTIONARY_ROOT)
    left = HardTypedWord(
        dictionary,
        dictionary.teacher_atom_ids,
        training_root_seed_hex=TRAINING_ROOT,
    )
    right = HardTypedWord(
        dictionary,
        dictionary.teacher_atom_ids,
        training_root_seed_hex=TRAINING_ROOT,
    )

    assert left.mutable_parameter_count == 12
    torch.testing.assert_close(
        left.atom_parameters, right.atom_parameters, rtol=0.0, atol=0.0
    )
    with torch.no_grad():
        left.atom_parameters.copy_(
            torch.tensor(dictionary.teacher_parameters, dtype=torch.float64)
        )
    torch.testing.assert_close(
        left.transition_matrix(), teacher_matrix(dictionary), rtol=0.0, atol=0.0
    )


def test_hard_word_rejects_cross_family_support() -> None:
    dictionary = build_typed_program_dictionary(DICTIONARY_ROOT)
    wrong_support = (
        dictionary.teacher_atom_ids[1],
        dictionary.teacher_atom_ids[0],
        *dictionary.teacher_atom_ids[2:],
    )

    try:
        HardTypedWord(
            dictionary,
            wrong_support,
            training_root_seed_hex=TRAINING_ROOT,
        )
    except ValueError as error:
        assert "family slot" in str(error)
    else:
        raise AssertionError("cross-family typed support must be rejected")


def test_dense_word_exposes_all_blocks_but_reports_six_atom_support() -> None:
    dictionary = build_typed_program_dictionary(DICTIONARY_ROOT)
    model = DenseTypedWord(
        dictionary,
        training_root_seed_hex=TRAINING_ROOT,
        initialization_scale=0.0,
    )
    row_by_atom = {
        atom_id: row for row, atom_id in enumerate(model.atom_ids)
    }
    with torch.no_grad():
        for atom_id, block in zip(
            dictionary.teacher_atom_ids,
            dictionary.teacher_parameters,
            strict=True,
        ):
            model.atom_parameters[row_by_atom[atom_id]].copy_(
                torch.tensor(block, dtype=torch.float64)
            )

    assert model.mutable_parameter_count == 128
    assert model.strongest_atom_per_family() == dictionary.teacher_atom_ids
    torch.testing.assert_close(
        model.transition_matrix(), teacher_matrix(dictionary), rtol=0.0, atol=0.0
    )


def test_models_share_the_recurrent_endpoint_contract() -> None:
    dictionary = build_typed_program_dictionary(DICTIONARY_ROOT)
    dataset = generate_recovery_dataset(
        dictionary,
        RecoveryDatasetConfig(DICTIONARY_ROOT, sample_count=17),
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

    torch.testing.assert_close(
        model(dataset.initial, dataset.depths),
        dataset.targets,
        rtol=0.0,
        atol=0.0,
    )
    assert float(model.loss(dataset).detach()) == 0.0


def test_scalar_coordinate_word_can_split_and_reassemble_teacher_blocks() -> None:
    dictionary = build_typed_program_dictionary(DICTIONARY_ROOT)
    support = tuple(
        (atom_id, coordinate)
        for atom_id in dictionary.teacher_atom_ids
        for coordinate in (0, 1)
    )
    model = ScalarCoordinateWord(
        dictionary,
        support,
        training_root_seed_hex=TRAINING_ROOT,
        initialization_scale=0.0,
    )
    with torch.no_grad():
        model.scalar_parameters.copy_(
            torch.tensor(dictionary.teacher_parameters, dtype=torch.float64).flatten()
        )

    assert model.mutable_parameter_count == 12
    assert model.selected_atom_ids() == tuple(
        atom_id for atom_id in dictionary.teacher_atom_ids for _ in range(2)
    )
    torch.testing.assert_close(
        model.transition_matrix(), teacher_matrix(dictionary), rtol=0.0, atol=0.0
    )


def test_scalar_coordinate_word_exposes_illegal_sentinel_selection() -> None:
    dictionary = build_typed_program_dictionary(DICTIONARY_ROOT)
    legal_support = tuple(
        (atom_id, coordinate)
        for atom_id in dictionary.teacher_atom_ids
        for coordinate in (0, 1)
    )
    support = (*legal_support[:-1], (dictionary.illegal_sentinels[0].atom_id, 0))
    model = ScalarCoordinateWord(
        dictionary,
        support,
        training_root_seed_hex=TRAINING_ROOT,
    )

    assert dictionary.illegal_sentinels[0].atom_id in model.selected_atom_ids()
    assert model.transition_matrix().shape == (18, 18)


def test_matched_recurrent_mlp_has_exact_dense_typed_parameter_budget() -> None:
    model = MatchedRecurrentMLP(training_root_seed_hex=TRAINING_ROOT)

    assert model.mutable_parameter_count == 128


def test_native_complex_and_paired_real_views_match_forward_vjp_and_sgd() -> None:
    dictionary = build_typed_program_dictionary(DICTIONARY_ROOT)
    dataset = generate_recovery_dataset(
        dictionary,
        RecoveryDatasetConfig(DICTIONARY_ROOT, sample_count=7),
    )
    paired = HardTypedWord(
        dictionary,
        dictionary.teacher_atom_ids,
        training_root_seed_hex=TRAINING_ROOT,
    )
    native = NativeComplexParameterWord(
        dictionary,
        dictionary.teacher_atom_ids,
        training_root_seed_hex=TRAINING_ROOT,
    )
    with torch.no_grad():
        native.atom_parameters.copy_(
            torch.view_as_complex(paired.atom_parameters.detach().clone().contiguous())
        )

    paired_loss = paired.loss(dataset)
    native_loss = native.loss(dataset)
    torch.testing.assert_close(paired_loss, native_loss, rtol=0.0, atol=0.0)
    paired_loss.backward()
    native_loss.backward()
    if paired.atom_parameters.grad is None or native.atom_parameters.grad is None:
        raise AssertionError("representation parity gradients are missing")
    torch.testing.assert_close(
        paired.atom_parameters.grad,
        torch.view_as_real(native.atom_parameters.grad),
        rtol=0.0,
        atol=0.0,
    )

    paired_optimizer = torch.optim.SGD(paired.parameters(), lr=0.01)
    native_optimizer = torch.optim.SGD(native.parameters(), lr=0.01)
    paired_optimizer.step()
    native_optimizer.step()
    torch.testing.assert_close(
        paired.atom_parameters,
        native.paired_parameters(),
        rtol=2.0e-16,
        atol=1.0e-19,
    )
    assert paired.mutable_parameter_count == native.mutable_parameter_count == 12
