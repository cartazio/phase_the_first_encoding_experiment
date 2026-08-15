from __future__ import annotations

import pytest
import torch

from phase_the_first.phase_calculator import (
    EndToEndPhaseAdderTrainingConfig,
    PhaseAdderTrainingConfig,
    PhaseFullAdderCircuit,
    PositionwisePhaseFullAdderCircuit,
    add_unsigned,
    add_unsigned_positionwise,
    boolean_phase_characters,
    cyclic_role_exposure_counts,
    differentiable_add_unsigned,
    differentiable_add_unsigned_positionwise_offsets,
    exact_full_adder_coefficients,
    full_adder_truth_table,
    signed_sum_bits,
    snap_full_adder_to_half_grid_,
    train_balanced_positionwise_phase_adder_end_to_end,
    train_phase_adder_end_to_end,
    train_phase_full_adder,
    train_positionwise_phase_adder_end_to_end,
    transport_shared_cell_to_positionwise,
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


def test_positionwise_exact_cells_compute_exact_addition() -> None:
    circuit = PositionwisePhaseFullAdderCircuit(maximum_width=8)
    with torch.no_grad():
        circuit.coefficients.copy_(
            exact_full_adder_coefficients().expand(8, -1, -1)
        )
    values = torch.arange(256, dtype=torch.int64)
    left, right = torch.meshgrid(values, values, indexing="ij")

    predicted = add_unsigned_positionwise(
        circuit,
        left.flatten(),
        right.flatten(),
        width=8,
    )

    torch.testing.assert_close(
        predicted,
        left.flatten() + right.flatten(),
        rtol=0.0,
        atol=0.0,
    )


def test_positionwise_cells_are_not_shared_across_bit_positions() -> None:
    circuit = PositionwisePhaseFullAdderCircuit(maximum_width=4)
    with torch.no_grad():
        circuit.coefficients.copy_(
            exact_full_adder_coefficients().expand(4, -1, -1)
        )
        circuit.coefficients[3].zero_()
    values = torch.arange(8, dtype=torch.int64)
    left, right = torch.meshgrid(values, values, indexing="ij")

    predicted = add_unsigned_positionwise(
        circuit,
        left.flatten(),
        right.flatten(),
        width=3,
    )

    torch.testing.assert_close(
        predicted,
        left.flatten() + right.flatten(),
        rtol=0.0,
        atol=0.0,
    )


def test_cyclic_offsets_give_every_cell_the_same_logical_role_exposure() -> None:
    counts = cyclic_role_exposure_counts((2, 3, 4), maximum_width=8)

    assert counts.shape == (8, 4)
    torch.testing.assert_close(
        counts,
        torch.tensor([[3, 3, 2, 1]] * 8, dtype=torch.int64),
        rtol=0.0,
        atol=0.0,
    )


def test_exact_positionwise_cells_work_at_every_cyclic_offset() -> None:
    circuit = PositionwisePhaseFullAdderCircuit(maximum_width=8)
    with torch.no_grad():
        circuit.coefficients.copy_(
            exact_full_adder_coefficients().expand(8, -1, -1)
        )
    width = 4
    values = torch.arange(1 << width, dtype=torch.int64)
    left, right = torch.meshgrid(values, values, indexing="ij")
    flat_left = left.flatten()
    flat_right = right.flatten()
    prediction = differentiable_add_unsigned_positionwise_offsets(
        circuit,
        flat_left,
        flat_right,
        width=width,
        offsets=torch.arange(8, dtype=torch.int64),
    )
    target = signed_sum_bits(flat_left, flat_right, width=width)

    torch.testing.assert_close(
        prediction,
        target.unsqueeze(0).expand(8, -1, -1),
        rtol=0.0,
        atol=1.0e-5,
    )


def test_cloned_balanced_bank_matches_one_shared_adam_step() -> None:
    config = EndToEndPhaseAdderTrainingConfig(
        steps=1,
        learning_rate=0.01,
        training_widths=(2, 3, 4),
    )
    shared, shared_losses = train_phase_adder_end_to_end(config)
    balanced, balanced_losses = train_balanced_positionwise_phase_adder_end_to_end(
        config,
        maximum_width=8,
        clone_shared_initialization=True,
    )

    torch.testing.assert_close(
        balanced.coefficients,
        shared.coefficients.expand(8, -1, -1),
        rtol=1.0e-6,
        atol=1.0e-7,
    )
    assert balanced_losses[0] == pytest.approx(shared_losses[0], rel=1.0e-6)


def test_transported_shared_cell_uses_untied_storage_without_output_change() -> None:
    shared = PhaseFullAdderCircuit()
    with torch.no_grad():
        shared.coefficients.copy_(exact_full_adder_coefficients())
    transported = transport_shared_cell_to_positionwise(shared, maximum_width=8)
    assert transported.coefficients.data_ptr() != shared.coefficients.data_ptr()
    values = torch.arange(256, dtype=torch.int64)
    left, right = torch.meshgrid(values, values, indexing="ij")

    torch.testing.assert_close(
        add_unsigned_positionwise(
            transported,
            left.flatten(),
            right.flatten(),
            width=8,
        ),
        add_unsigned(shared, left.flatten(), right.flatten(), width=8),
        rtol=0.0,
        atol=0.0,
    )


def test_positionwise_training_fits_seen_widths_without_touching_unseen_cells() -> None:
    config = EndToEndPhaseAdderTrainingConfig(
        steps=1_000,
        learning_rate=0.01,
        training_widths=(2, 3, 4),
    )
    initial = PositionwisePhaseFullAdderCircuit(maximum_width=8, seed=config.seed)
    circuit, losses = train_positionwise_phase_adder_end_to_end(
        config,
        maximum_width=8,
    )

    assert losses[-1] < 1.0e-6
    for width in config.training_widths:
        values = torch.arange(1 << width, dtype=torch.int64)
        left, right = torch.meshgrid(values, values, indexing="ij")
        predicted = add_unsigned_positionwise(
            circuit,
            left.flatten(),
            right.flatten(),
            width=width,
        )
        torch.testing.assert_close(
            predicted,
            left.flatten() + right.flatten(),
            rtol=0.0,
            atol=0.0,
        )
    torch.testing.assert_close(
        circuit.coefficients[4:],
        initial.coefficients[4:],
        rtol=0.0,
        atol=0.0,
    )
