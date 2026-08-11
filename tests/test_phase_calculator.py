from __future__ import annotations

import torch

from phase_the_first.phase_calculator import (
    PhaseAdderTrainingConfig,
    add_unsigned,
    boolean_phase_characters,
    full_adder_truth_table,
    train_phase_full_adder,
)


def test_boolean_phase_characters_form_the_c2_cubed_walsh_basis() -> None:
    bits, _ = full_adder_truth_table()
    characters = boolean_phase_characters(bits)

    assert characters.shape == (8, 8)
    torch.testing.assert_close(
        characters.T @ characters,
        8.0 * torch.eye(8),
        rtol=0.0,
        atol=1.0e-5,
    )


def test_gradient_trained_phase_cell_composes_into_an_exact_four_bit_adder() -> None:
    circuit, losses = train_phase_full_adder(
        PhaseAdderTrainingConfig(steps=600, learning_rate=0.05)
    )
    values = torch.arange(16, dtype=torch.int64)
    left, right = torch.meshgrid(values, values, indexing="ij")
    predicted = add_unsigned(circuit, left.flatten(), right.flatten(), width=4)

    assert losses[-1] < 1.0e-8
    torch.testing.assert_close(
        predicted,
        left.flatten() + right.flatten(),
        rtol=0.0,
        atol=0.0,
    )
