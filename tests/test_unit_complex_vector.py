# pyright: strict

"""Properties of globally normalized native-complex vector state.

Author: Carter Schonwald
"""

import pytest
import torch

from phase_the_first.unit_complex_vector import (
    FixedUnitaryRotation,
    LogScaledComplexVector,
    NativeComplexLinear,
    UnitComplexVector,
    random_unitary_matrix,
    sigmoid_from_log_scaled_real,
)


def test_log_scaled_roundtrip_and_canonical_zero() -> None:
    value = torch.tensor(
        [[3.0 + 4.0j, 0.0 + 0.0j], [0.0 + 0.0j, 0.0 + 0.0j]],
        dtype=torch.complex64,
    )

    state = LogScaledComplexVector.from_complex(value)

    torch.testing.assert_close(state.to_complex(), value)
    assert torch.isneginf(state.log_scale[1, 0])
    torch.testing.assert_close(
        state.direction[1],
        torch.tensor([1.0 + 0.0j, 0.0 + 0.0j], dtype=torch.complex64),
    )


def test_log_scaled_addition_remains_finite_beyond_complex64_range() -> None:
    first = LogScaledComplexVector.from_unit_direction_and_log_scale(
        torch.tensor([[1.0 + 0.0j, 0.0 + 0.0j]], dtype=torch.complex64),
        torch.tensor([[1000.0]]),
    )
    second = LogScaledComplexVector.from_unit_direction_and_log_scale(
        torch.tensor([[0.0 + 0.0j, 1.0 + 0.0j]], dtype=torch.complex64),
        torch.tensor([[999.0]]),
    )

    actual = first.add(second)

    assert torch.isfinite(actual.direction).all()
    assert torch.isfinite(actual.log_scale).all()
    expected_scale = 1000.0 + 0.5 * torch.log1p(torch.exp(torch.tensor(-2.0)))
    torch.testing.assert_close(actual.log_scale.squeeze(), expected_scale)


def test_log_scaled_exact_cancellation_is_canonical_zero() -> None:
    direction = torch.tensor([[0.6 + 0.0j, 0.0 + 0.8j]], dtype=torch.complex64)
    first = LogScaledComplexVector.from_unit_direction_and_log_scale(
        direction, torch.tensor([[700.0]])
    )
    second = LogScaledComplexVector.from_unit_direction_and_log_scale(
        -direction, torch.tensor([[700.0]])
    )

    actual = first.add(second)

    assert torch.isneginf(actual.log_scale).all()
    torch.testing.assert_close(
        actual.direction,
        torch.tensor([[1.0 + 0.0j, 0.0 + 0.0j]], dtype=torch.complex64),
    )


def test_log_scaled_linear_and_sigmoid_match_safe_cartesian_arithmetic() -> None:
    value = torch.tensor([[1.0 + 0.5j, -0.25 + 2.0j]], dtype=torch.complex64)
    weight = torch.tensor(
        [[1.0 + 0.5j, -0.25 + 0.0j], [0.0 + 1.0j, 2.0 - 0.5j]],
        dtype=torch.complex64,
    )
    state = LogScaledComplexVector.from_complex(value)

    torch.testing.assert_close(
        state.linear(weight).to_complex(), torch.nn.functional.linear(value, weight)
    )
    significand = torch.tensor([-1.0, 0.0, 1.0, 0.5])
    log_scale = torch.tensor([1000.0, 1000.0, 1000.0, -1000.0])
    torch.testing.assert_close(
        sigmoid_from_log_scaled_real(significand, log_scale),
        torch.tensor([0.0, 0.5, 1.0, 0.5]),
    )


def test_log_scaled_sigmoid_has_correct_finite_gradient_at_exact_zero() -> None:
    significand = torch.tensor([0.0, -0.5, 0.5], requires_grad=True)
    log_scale = torch.tensor([-1.0, 0.25, 0.25], requires_grad=True)

    output = sigmoid_from_log_scaled_real(significand, log_scale)
    output.sum().backward()  # pyright: ignore[reportUnknownMemberType]

    assert significand.grad is not None
    assert log_scale.grad is not None
    assert torch.isfinite(significand.grad).all()
    assert torch.isfinite(log_scale.grad).all()
    torch.testing.assert_close(
        significand.grad[0], 0.25 * torch.exp(torch.tensor(-1.0))
    )
    torch.testing.assert_close(log_scale.grad[0], torch.tensor(0.0))


def test_positive_scale_is_erased_but_global_phase_is_retained() -> None:
    value = torch.tensor(
        [[1.0 + 0.25j, -2.0 + 1.0j, 0.5 - 1.5j]], dtype=torch.complex64
    )
    state = UnitComplexVector.from_complex(value)
    phase = torch.polar(torch.tensor(1.0), torch.tensor(0.7))

    torch.testing.assert_close(
        UnitComplexVector.from_complex(7.0 * value).value, state.value
    )
    torch.testing.assert_close(
        UnitComplexVector.from_complex(phase * value).value, phase * state.value
    )
    assert not torch.allclose(phase * state.value, state.value)


def test_normalization_is_global_not_coordinatewise() -> None:
    state = UnitComplexVector.from_complex(
        torch.tensor([[3.0 + 0.0j, 0.0 + 0.0j, 4.0 + 0.0j]])
    )

    torch.testing.assert_close(
        torch.linalg.vector_norm(state.value, dim=-1),  # pyright: ignore[reportUnknownMemberType]
        torch.ones(1),
    )
    torch.testing.assert_close(state.value.abs(), torch.tensor([[0.6, 0.0, 0.8]]))


def test_zero_vector_has_no_unit_direction() -> None:
    with pytest.raises(RuntimeError, match="norm must be finite and nonzero"):
        UnitComplexVector.from_complex(torch.zeros(2, 3, dtype=torch.complex64))


def test_random_unitary_is_reproducible_and_preserves_column_action() -> None:
    left_generator = torch.Generator().manual_seed(1729)
    right_generator = torch.Generator().manual_seed(1729)
    matrix = random_unitary_matrix(7, generator=left_generator)
    repeated = random_unitary_matrix(7, generator=right_generator)
    value = torch.randn(2, 3, 7, dtype=torch.complex64, generator=left_generator)
    state = UnitComplexVector.from_complex(value)

    actual = FixedUnitaryRotation(matrix)(state)
    expected = torch.einsum("ij,...j->...i", matrix, state.value)

    torch.testing.assert_close(matrix, repeated, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        matrix.mH @ matrix,
        torch.eye(7, dtype=torch.complex64),
        rtol=2e-5,
        atol=2e-5,
    )
    torch.testing.assert_close(actual.value, expected, rtol=2e-5, atol=2e-5)


def test_residual_adds_in_complex_space_then_retracts() -> None:
    state = UnitComplexVector.from_complex(
        torch.tensor([[1.0 + 0.0j, 0.0 + 1.0j]], dtype=torch.complex64)
    )
    update = torch.tensor([[0.0 + 1.0j, 2.0 + 0.0j]], dtype=torch.complex64)

    actual = state.add_and_retract(update)
    ambient = state.value + update
    expected = ambient / torch.sqrt(ambient.abs().square().sum(dim=-1, keepdim=True))

    torch.testing.assert_close(actual.value, expected)


def test_exact_residual_cancellation_faults() -> None:
    state = UnitComplexVector.from_complex(
        torch.tensor([[1.0 + 0.0j, 0.0 + 1.0j]], dtype=torch.complex64)
    )
    with pytest.raises(RuntimeError, match="norm must be finite and nonzero"):
        state.add_and_retract(-state.value)


def test_native_complex_linear_uses_column_map_and_backpropagates() -> None:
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
        [[1.0 + 0.5j, -2.0 + 1.0j, 0.25 - 0.75j]],
        dtype=torch.complex64,
        requires_grad=True,
    )

    actual = layer(value)
    torch.testing.assert_close(actual, torch.einsum("ij,...j->...i", weight, value))
    (actual.real.square().sum() + actual.imag.square().sum()).backward()
    assert layer.weight.grad is not None
    assert torch.isfinite(layer.weight.grad).all()
