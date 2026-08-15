from __future__ import annotations

import pytest
import torch

from phase_the_first.fold_multiplication import (
    multiplication_metrics,
    multiply_unsigned_trace,
)
from phase_the_first.fold_multiplication_experiment import (
    FoldMultiplicationConfig,
    derive_seed,
    evaluate_circuit_multiplication,
    evaluation_resource_accounting,
    sampled_operands,
)
from phase_the_first.phase_calculator import (
    PhaseFullAdderCircuit,
    PositionwisePhaseFullAdderCircuit,
    exact_full_adder_coefficients,
)


def exact_shared() -> PhaseFullAdderCircuit:
    circuit = PhaseFullAdderCircuit(seed=1)
    with torch.no_grad():
        circuit.coefficients.copy_(exact_full_adder_coefficients())
    return circuit


def exact_positionwise(maximum_width: int) -> PositionwisePhaseFullAdderCircuit:
    circuit = PositionwisePhaseFullAdderCircuit(maximum_width, seed=2)
    with torch.no_grad():
        circuit.coefficients.copy_(
            exact_full_adder_coefficients().expand(maximum_width, -1, -1)
        )
    return circuit


def test_nested_fold_trace_matches_shift_add_states() -> None:
    trace = multiply_unsigned_trace(
        exact_shared(),
        torch.tensor([13], dtype=torch.int64),
        torch.tensor([11], dtype=torch.int64),
        width=4,
    )

    assert [int(state.item()) for state in trace.accumulators] == [13, 39, 39, 143]
    assert [int(state.item()) for state in trace.exact_accumulators] == [
        13,
        39,
        39,
        143,
    ]
    assert trace.overflow_counts == (0, 0, 0, 0)
    assert int(trace.product.item()) == 13 * 11


@pytest.mark.parametrize("width", (1, 2, 3, 4, 6))
def test_exact_shared_and_positionwise_arguments_multiply_exhaustively(
    width: int,
) -> None:
    values = torch.arange(1 << width, dtype=torch.int64)
    left, right = torch.meshgrid(values, values, indexing="ij")
    operands = (left.flatten(), right.flatten())

    for circuit in (exact_shared(), exact_positionwise(2 * width)):
        metrics = multiplication_metrics(
            circuit,
            *operands,
            width=width,
        )
        assert metrics["hard_correct"] == left.numel()
        assert metrics["mismatched_products"] == 0
        assert metrics["first_divergent_outer_step"] is None
        assert metrics["overflow_counts_after_step"] == [0] * width


def test_operand_contract_rejects_invalid_domains() -> None:
    circuit = exact_shared()
    valid = torch.tensor([0], dtype=torch.int64)

    with pytest.raises(ValueError, match="between one and 30"):
        multiply_unsigned_trace(circuit, valid, valid, width=31)
    with pytest.raises(TypeError, match="int64"):
        multiply_unsigned_trace(circuit, valid.float(), valid.float(), width=1)
    with pytest.raises(ValueError, match="outside its width"):
        multiply_unsigned_trace(
            circuit,
            torch.tensor([4], dtype=torch.int64),
            valid,
            width=2,
        )


def test_sampled_operand_panels_replay_and_separate_width_domains() -> None:
    root = "11" * 32
    config = FoldMultiplicationConfig(
        evaluation_root_seed_hex=root,
        exhaustive_widths=(1, 2),
        sampled_widths=(3, 4),
        sampled_pairs_per_width=32,
    )

    first = sampled_operands(config, 3)
    replay = sampled_operands(config, 3)
    other_width = sampled_operands(config, 4)

    assert all(torch.equal(left, right) for left, right in zip(first, replay))
    assert derive_seed(root, "operand-pairs/width-3") != derive_seed(
        root, "operand-pairs/width-4"
    )
    assert not torch.equal(first[0], other_width[0])


def test_reduced_exact_evaluation_and_resource_ledger() -> None:
    config = FoldMultiplicationConfig(
        evaluation_root_seed_hex="22" * 32,
        exhaustive_widths=(1, 2),
        sampled_widths=(3,),
        sampled_pairs_per_width=16,
    )

    evaluation = evaluate_circuit_multiplication(exact_shared(), config)
    resources = evaluation_resource_accounting(config)

    assert evaluation["all_products_exact"] is True
    assert resources == {
        "operand_pairs_by_width": {"1": 4, "2": 16, "3": 16},
        "full_adder_applications_by_width_and_model": {
            "1": 8,
            "2": 128,
            "3": 288,
        },
        "outer_fold_depth_by_width": {"1": 1, "2": 2, "3": 3},
        "inner_fold_depth_by_width": {"1": 2, "2": 4, "3": 6},
        "maximum_outer_fold_depth": 3,
        "maximum_inner_fold_depth": 6,
    }
