# pyright: strict

"""Properties of globally normalized native-complex vector state.

Author: Carter Schonwald
"""

import pytest
import torch
from torch import Tensor

from phase_the_first.unit_complex_vector import (
    ComplexLinearRetraction,
    FixedUnitaryRotation,
    NativeComplexLinear,
    UnitComplexVector,
    random_unitary_matrix,
)


def _complex_tensor(real: Tensor, imag: Tensor) -> Tensor:
    return torch.complex(real, imag)


def test_positive_input_scale_is_discarded_but_global_phase_is_not() -> None:
    value = _complex_tensor(
        torch.tensor([[1.0, -2.0, 0.5]]),
        torch.tensor([[0.25, 1.0, -1.5]]),
    )
    state = UnitComplexVector.from_complex(value)
    positively_scaled = UnitComplexVector.from_complex(7.0 * value)
    global_phase = torch.polar(torch.tensor(1.0), torch.tensor(0.7))
    phase_rotated = UnitComplexVector.from_complex(global_phase * value)

    torch.testing.assert_close(positively_scaled.value, state.value)
    torch.testing.assert_close(phase_rotated.value, global_phase * state.value)
    assert not torch.allclose(phase_rotated.value, state.value)


def test_normalization_is_one_global_norm_not_coordinatewise_unit_modulus() -> None:
    value = _complex_tensor(
        torch.tensor([[3.0, 0.0, 4.0]]),
        torch.tensor([[0.0, 0.0, 0.0]]),
    )
    state = UnitComplexVector.from_complex(value)

    torch.testing.assert_close(
        torch.sqrt(state.value.abs().square().sum(dim=-1)), torch.ones(1)
    )
    torch.testing.assert_close(state.value.abs(), torch.tensor([[0.6, 0.0, 0.8]]))


def test_zero_vector_has_no_unit_direction() -> None:
    with pytest.raises(RuntimeError, match="norm must be finite and nonzero"):
        UnitComplexVector.from_complex(torch.zeros(2, 3, dtype=torch.complex64))


def test_random_unitary_matrix_is_unitary_and_reproducible_from_generator() -> None:
    left_generator = torch.Generator().manual_seed(1729)
    right_generator = torch.Generator().manual_seed(1729)
    left = random_unitary_matrix(7, generator=left_generator)
    right = random_unitary_matrix(7, generator=right_generator)
    identity = torch.eye(7, dtype=left.dtype)

    torch.testing.assert_close(left, right, rtol=0.0, atol=0.0)
    torch.testing.assert_close(left.mH @ left, identity, rtol=2e-5, atol=2e-5)


def test_fixed_rotation_uses_column_vector_semantics_on_row_stored_vectors() -> None:
    generator = torch.Generator().manual_seed(8911)
    matrix = random_unitary_matrix(5, generator=generator)
    value = _complex_tensor(
        torch.randn(2, 3, 5, generator=generator),
        torch.randn(2, 3, 5, generator=generator),
    )
    state = UnitComplexVector.from_complex(value)
    rotation = FixedUnitaryRotation(matrix)

    actual = rotation(state)
    expected = torch.einsum("ij,...j->...i", matrix, state.value)

    torch.testing.assert_close(actual.value, expected, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(
        torch.sqrt(actual.value.abs().square().sum(dim=-1)),
        torch.ones(2, 3),
        rtol=2e-5,
        atol=2e-5,
    )


def test_fixed_rotation_rejects_a_nonunitary_matrix() -> None:
    matrix = torch.eye(3, dtype=torch.complex64)
    matrix[0, 0] = 2.0
    with pytest.raises(ValueError, match="matrix is not unitary"):
        FixedUnitaryRotation(matrix)


def test_residual_addition_occurs_in_complex_space_then_retracts() -> None:
    value = torch.tensor([[1.0 + 0.0j, 0.0 + 1.0j]], dtype=torch.complex64)
    update = torch.tensor([[0.0 + 1.0j, 2.0 + 0.0j]], dtype=torch.complex64)
    state = UnitComplexVector.from_complex(value)

    actual = state.add_and_retract(update)
    ambient_sum = state.value + update
    expected = ambient_sum / torch.sqrt(
        ambient_sum.abs().square().sum(dim=-1, keepdim=True)
    )

    torch.testing.assert_close(actual.value, expected)


def test_exact_residual_cancellation_is_rejected_explicitly() -> None:
    state = UnitComplexVector.from_complex(
        torch.tensor([[1.0 + 0.0j, 0.0 + 1.0j]], dtype=torch.complex64)
    )
    with pytest.raises(RuntimeError, match="norm must be finite and nonzero"):
        state.add_and_retract(-state.value)


def test_complex_linear_retraction_has_complex_weights_and_unit_output() -> None:
    layer = ComplexLinearRetraction(3, 4)
    assert torch.is_complex(layer.weight)
    value = torch.tensor(
        [[1.0 + 2.0j, -0.5 + 0.25j, 2.0 - 1.0j]], dtype=torch.complex64
    )
    state = UnitComplexVector.from_complex(value)

    output = layer(state)
    loss = output.value.real.square().sum() + output.value.imag.square().sum()
    loss.backward()

    torch.testing.assert_close(
        torch.sqrt(output.value.abs().square().sum(dim=-1)), torch.ones(1)
    )
    assert layer.weight.grad is not None
    assert torch.isfinite(layer.weight.grad.real).all()
    assert torch.isfinite(layer.weight.grad.imag).all()


def test_native_complex_linear_uses_column_map_on_row_storage() -> None:
    layer = NativeComplexLinear(3, 2)
    weight = torch.tensor(
        [
            [1.0 + 2.0j, 0.5 - 1.0j, -0.25 + 0.0j],
            [0.0 + 1.0j, 2.0 + 0.0j, 1.0 - 1.0j],
        ],
        dtype=torch.complex64,
    )
    layer.weight.data.copy_(weight)
    value = torch.tensor(
        [[1.0 + 0.5j, -2.0 + 1.0j, 0.25 - 0.75j]], dtype=torch.complex64
    )

    actual = layer(value)
    expected = torch.einsum("ij,...j->...i", weight, value)

    torch.testing.assert_close(actual, expected)
