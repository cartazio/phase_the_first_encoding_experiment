from __future__ import annotations

import pytest
import torch

from phase_the_first.phase_calculator import (
    PhaseAdderTrainingConfig,
    PhaseFullAdderCircuit,
    add_unsigned,
    boolean_phase_characters,
    differentiable_add_unsigned,
    exact_full_adder_coefficients,
    full_adder_truth_table,
    signed_sum_bits,
    snap_full_adder_to_half_grid_,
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


def test_exact_phase_cell_has_an_exact_differentiable_ripple_rollout() -> None:
    inputs, targets = full_adder_truth_table()
    characters = boolean_phase_characters(inputs)
    circuit = PhaseFullAdderCircuit()
    with torch.no_grad():
        circuit.coefficients.copy_(targets.T @ characters / 8.0)
    values = torch.arange(16, dtype=torch.int64)
    left, right = torch.meshgrid(values, values, indexing="ij")
    flat_left = left.flatten()
    flat_right = right.flatten()

    torch.testing.assert_close(
        differentiable_add_unsigned(circuit, flat_left, flat_right, width=4),
        signed_sum_bits(flat_left, flat_right, width=4),
        rtol=0.0,
        atol=1.0e-5,
    )


def test_learned_full_adder_can_be_certified_on_the_half_integer_grid() -> None:
    exact = exact_full_adder_coefficients()
    circuit = PhaseFullAdderCircuit()
    with torch.no_grad():
        circuit.coefficients.copy_(exact + 2.0e-4)

    displacement = snap_full_adder_to_half_grid_(circuit, tolerance=3.0e-4)

    assert abs(displacement - 2.0e-4) < 1.0e-7
    torch.testing.assert_close(circuit.coefficients, exact, rtol=0.0, atol=0.0)


def test_half_integer_snap_rejects_a_different_circuit() -> None:
    circuit = PhaseFullAdderCircuit()
    with torch.no_grad():
        circuit.coefficients.zero_()

    with pytest.raises(ValueError, match="not the exact full-adder circuit"):
        snap_full_adder_to_half_grid_(circuit, tolerance=0.0)


def test_half_integer_snap_rejects_large_displacement() -> None:
    circuit = PhaseFullAdderCircuit()
    with torch.no_grad():
        circuit.coefficients.copy_(exact_full_adder_coefficients() + 0.01)

    with pytest.raises(ValueError, match="not within"):
        snap_full_adder_to_half_grid_(circuit, tolerance=1.0e-3)
