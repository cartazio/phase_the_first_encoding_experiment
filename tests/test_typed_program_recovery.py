from __future__ import annotations

import math

import pytest
import torch

from phase_the_first.typed_program_recovery import (
    CHANNEL_INDICES,
    ILLEGAL_SENTINEL_COUNT,
    LEGAL_ATOM_COUNT,
    STATE_WIDTH,
    TEACHER_DECAY,
    RecoveryDatasetConfig,
    apply_transition_depths,
    build_typed_program_dictionary,
    equivalence_aware_support,
    generate_recovery_dataset,
    operator_matrix,
    program_slots_matrix,
    program_word_matrix,
    recurrent_trajectory,
    support_metrics,
    teacher_matrix,
    validate_legal_support,
)

ROOT_SEED = "c2b5342bfeababa188772043970788c9e1e95e404ae2449e13746fbb7fa7ab1d"


def test_dictionary_has_64_legal_atoms_and_separate_illegal_sentinels() -> None:
    dictionary = build_typed_program_dictionary(ROOT_SEED)

    assert len(dictionary.legal_atoms) == LEGAL_ATOM_COUNT == 64
    assert len(dictionary.illegal_sentinels) == ILLEGAL_SENTINEL_COUNT == 8
    assert tuple(atom.atom_id for atom in dictionary.atoms) == tuple(range(72))
    validate_legal_support(dictionary, dictionary.teacher_atom_ids)
    with pytest.raises(ValueError, match="illegal signature"):
        validate_legal_support(
            dictionary,
            (dictionary.illegal_sentinels[0].atom_id,),
        )


def test_every_legal_atom_respects_its_declared_read_write_signature() -> None:
    dictionary = build_typed_program_dictionary(ROOT_SEED)
    all_indices = set(range(STATE_WIDTH))
    for atom in dictionary.legal_atoms:
        allowed_rows = set(CHANNEL_INDICES[atom.signature.writes])
        allowed_columns = set(CHANNEL_INDICES[atom.signature.reads])
        forbidden_rows = sorted(all_indices - allowed_rows)
        forbidden_columns = sorted(all_indices - allowed_columns)
        assert not torch.any(atom.basis[:, forbidden_rows, :])
        assert not torch.any(atom.basis[:, :, forbidden_columns])


def test_phase_monomial_atoms_are_complex_linear() -> None:
    dictionary = build_typed_program_dictionary(ROOT_SEED)
    complex_structure = torch.zeros(STATE_WIDTH, STATE_WIDTH, dtype=torch.float64)
    for pair in range(4):
        real = 2 * pair
        imaginary = real + 1
        complex_structure[real, imaginary] = -1.0
        complex_structure[imaginary, real] = 1.0

    for atom in dictionary.legal_atoms:
        if atom.family != "phase_linear":
            continue
        for basis_matrix in atom.basis:
            torch.testing.assert_close(
                basis_matrix @ complex_structure,
                complex_structure @ basis_matrix,
                rtol=0.0,
                atol=0.0,
            )


def test_gauge_aliases_span_the_same_operator_block() -> None:
    dictionary = build_typed_program_dictionary(ROOT_SEED)
    for teacher_id in dictionary.teacher_atom_ids:
        teacher = dictionary.by_id[teacher_id]
        alias = dictionary.by_id[teacher_id + 1]
        assert alias.equivalence_class == teacher.equivalence_class
        teacher_vectors = teacher.basis.flatten(1)
        alias_vectors = alias.basis.flatten(1)
        teacher_projector = teacher_vectors.T @ teacher_vectors
        alias_projector = alias_vectors.T @ alias_vectors
        torch.testing.assert_close(
            teacher_projector,
            alias_projector,
            rtol=0.0,
            atol=2.0e-15,
        )


def test_only_declared_aliases_share_an_operator_span() -> None:
    dictionary = build_typed_program_dictionary(ROOT_SEED)
    atoms = dictionary.legal_atoms
    for left_index, left in enumerate(atoms):
        left_vectors = left.basis.flatten(1)
        for right in atoms[left_index + 1 :]:
            right_vectors = right.basis.flatten(1)
            overlap = float((left_vectors @ right_vectors.T).square().sum())
            if math.isclose(overlap, 2.0, rel_tol=0.0, abs_tol=2.0e-15):
                assert left.equivalence_class == right.equivalence_class


def test_teacher_uses_six_distinct_equivalence_classes_and_is_depth_stable() -> None:
    dictionary = build_typed_program_dictionary(ROOT_SEED)
    assert len(dictionary.teacher_atom_ids) == 6
    assert len(dictionary.teacher_equivalence_classes) == 6
    assert equivalence_aware_support(
        dictionary, dictionary.teacher_atom_ids
    ) == dictionary.teacher_equivalence_classes

    transition = teacher_matrix(dictionary)
    induced_infinity_norm = transition.abs().sum(dim=1).max()
    assert float(induced_infinity_norm) < 1.0
    generator = torch.Generator(device="cpu").manual_seed(903_147)
    initial = torch.randn(32, STATE_WIDTH, generator=generator, dtype=torch.float64)
    trajectory = recurrent_trajectory(initial, transition, depth=64)

    assert torch.isfinite(trajectory).all()
    assert float(trajectory[-1].square().mean()) < float(initial.square().mean())
    assert not math.isclose(float(trajectory[7].square().mean()), 0.0, abs_tol=1e-12)


def test_teacher_program_is_noncommutative_and_rejects_reordered_families() -> None:
    dictionary = build_typed_program_dictionary(ROOT_SEED)
    word = tuple(
        (atom_id, torch.tensor(block, dtype=torch.float64))
        for atom_id, block in zip(
            dictionary.teacher_atom_ids,
            dictionary.teacher_parameters,
            strict=True,
        )
    )

    forward = program_word_matrix(dictionary, word)
    identity = torch.eye(STATE_WIDTH, dtype=torch.float64)
    reverse = identity.clone()
    for atom_id, block in reversed(word):
        instruction = identity + operator_matrix(dictionary.by_id[atom_id], block)
        reverse = instruction @ reverse
    reverse = TEACHER_DECAY * reverse

    assert not torch.equal(forward, reverse)
    with pytest.raises(ValueError, match="not slot"):
        program_word_matrix(dictionary, tuple(reversed(word)))


def test_typed_slots_preserve_family_order_and_allow_dense_superposition() -> None:
    dictionary = build_typed_program_dictionary(ROOT_SEED)
    blocks = tuple(
        torch.tensor(block, dtype=torch.float64)
        for block in dictionary.teacher_parameters
    )
    hard_slots = tuple(
        ((atom_id, block),)
        for atom_id, block in zip(
            dictionary.teacher_atom_ids, blocks, strict=True
        )
    )
    dense_slots = tuple(
        (*slot, (dictionary.teacher_atom_ids[index] + 2, torch.zeros(2)))
        for index, slot in enumerate(hard_slots)
    )

    torch.testing.assert_close(
        program_slots_matrix(dictionary, hard_slots),
        teacher_matrix(dictionary),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        program_slots_matrix(dictionary, dense_slots),
        teacher_matrix(dictionary),
        rtol=0.0,
        atol=0.0,
    )
    with pytest.raises(ValueError, match="not slot"):
        program_slots_matrix(
            dictionary,
            (hard_slots[1], hard_slots[0], *hard_slots[2:]),
        )


def test_dataset_streams_are_reproducible_and_noise_independent() -> None:
    dictionary = build_typed_program_dictionary(ROOT_SEED)
    clean = generate_recovery_dataset(
        dictionary,
        RecoveryDatasetConfig(ROOT_SEED, sample_count=37, maximum_depth=8),
    )
    repeated = generate_recovery_dataset(
        dictionary,
        RecoveryDatasetConfig(ROOT_SEED, sample_count=37, maximum_depth=8),
    )
    noisy = generate_recovery_dataset(
        dictionary,
        RecoveryDatasetConfig(
            ROOT_SEED,
            sample_count=37,
            maximum_depth=8,
            noise_standard_deviation=1.0e-3,
        ),
    )

    torch.testing.assert_close(clean.initial, repeated.initial, rtol=0.0, atol=0.0)
    torch.testing.assert_close(clean.depths, repeated.depths, rtol=0.0, atol=0.0)
    torch.testing.assert_close(clean.targets, repeated.targets, rtol=0.0, atol=0.0)
    torch.testing.assert_close(clean.initial, noisy.initial, rtol=0.0, atol=0.0)
    torch.testing.assert_close(clean.depths, noisy.depths, rtol=0.0, atol=0.0)
    assert not torch.equal(clean.targets, noisy.targets)


def test_dataset_endpoints_use_only_depths_one_through_eight() -> None:
    dictionary = build_typed_program_dictionary(ROOT_SEED)
    dataset = generate_recovery_dataset(
        dictionary,
        RecoveryDatasetConfig(ROOT_SEED, sample_count=101, maximum_depth=8),
    )

    assert int(dataset.depths.min()) == 1
    assert int(dataset.depths.max()) == 8
    torch.testing.assert_close(
        dataset.targets,
        apply_transition_depths(
            dataset.initial,
            teacher_matrix(dictionary),
            dataset.depths,
        ),
        rtol=0.0,
        atol=0.0,
    )


def test_support_metrics_are_equivalence_aware_but_penalize_redundancy() -> None:
    dictionary = build_typed_program_dictionary(ROOT_SEED)
    aliases = tuple(atom_id + 1 for atom_id in dictionary.teacher_atom_ids)

    teacher = support_metrics(dictionary, dictionary.teacher_atom_ids)
    alias = support_metrics(dictionary, aliases)
    redundant = support_metrics(
        dictionary,
        (*dictionary.teacher_atom_ids, dictionary.teacher_atom_ids[0] + 1),
    )
    illegal = support_metrics(
        dictionary,
        (*dictionary.teacher_atom_ids[:-1], dictionary.illegal_sentinels[0].atom_id),
    )

    assert teacher.equivalence_aware_exact_recovery
    assert alias.equivalence_aware_exact_recovery
    assert teacher.f1 == alias.f1 == 1.0
    assert not redundant.equivalence_aware_exact_recovery
    assert redundant.redundant_selections == 1
    assert redundant.precision < 1.0
    assert illegal.illegal_selections == 1
    assert illegal.recall == 5.0 / 6.0
