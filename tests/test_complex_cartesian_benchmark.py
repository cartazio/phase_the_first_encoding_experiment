"""Properties for matched Cartesian-complex linear backends.

Author: Carter Schonwald
"""

from __future__ import annotations

import copy

import torch
from torch import nn

from phase_the_first.complex_cartesian_benchmark import (
    NativeComplexLinear,
    complex_linear_real_flops,
    complex_to_pair,
    pair_to_complex,
    parameter_storage_bytes,
    replace_split_real_complex_linears,
    represented_real_parameter_count,
)
from phase_the_first.hierarchical.complex_polar import (
    DEFAULT_PHASE_APEX_POLICY,
    ComplexLinear,
    ComplexPolarTensor,
)


def _manual_linear() -> ComplexLinear:
    torch.manual_seed(301)
    return ComplexLinear(7, 5)


def test_pair_complex_round_trip_is_exact() -> None:
    pair = torch.randn(3, 4, 7, 2)
    assert torch.equal(complex_to_pair(pair_to_complex(pair)), pair)


def test_complex_linear_flop_count_uses_blas_complex_mac_convention() -> None:
    assert complex_linear_real_flops(24 * 64, 48 * 192) == 8 * 24 * 64 * 48 * 192
    assert complex_linear_real_flops(24 * 64, 48 * 192, passes=3) == (
        24 * 24 * 64 * 48 * 192
    )


def test_native_linear_matches_split_real_forward_vjp_and_adamw() -> None:
    manual = _manual_linear()
    native = NativeComplexLinear.from_split_real(manual)
    torch.manual_seed(907)
    value = torch.complex(torch.randn(3, 4, 7), torch.randn(3, 4, 7))
    manual_value = value.clone().requires_grad_()
    native_value = value.clone().requires_grad_()

    manual_output = manual(manual_value)
    native_output = native(native_value)
    assert torch.allclose(manual_output, native_output, atol=2e-6, rtol=2e-6)

    manual_loss = complex_to_pair(manual_output).square().mean()
    native_loss = complex_to_pair(native_output).square().mean()
    manual_loss.backward()
    native_loss.backward()
    assert manual_value.grad is not None
    assert native_value.grad is not None
    assert torch.allclose(manual_value.grad, native_value.grad, atol=2e-6, rtol=2e-6)
    assert native.weight.grad is not None
    assert manual.weight_real.grad is not None
    assert manual.weight_imag.grad is not None
    native_gradient = torch.complex(manual.weight_real.grad, manual.weight_imag.grad)
    assert torch.allclose(native.weight.grad, native_gradient, atol=2e-6, rtol=2e-6)

    manual_optimizer = torch.optim.AdamW(manual.parameters(), lr=2e-3)
    native_optimizer = torch.optim.AdamW(native.parameters(), lr=2e-3)
    manual_optimizer.step()
    native_optimizer.step()
    manual_weight = torch.complex(manual.weight_real, manual.weight_imag)
    assert torch.allclose(manual_weight, native.weight, atol=2e-6, rtol=2e-6)


def test_native_linear_matches_variation_envelope() -> None:
    manual = _manual_linear()
    native = NativeComplexLinear.from_split_real(manual)
    torch.manual_seed(1103)
    value = torch.complex(torch.randn(2, 7), torch.randn(2, 7))
    state = ComplexPolarTensor(value, value.abs() + 0.5)
    manual_state = manual.forward_state(state)
    native_state = native.forward_state(state)
    assert torch.allclose(manual_state.value, native_state.value, atol=2e-6, rtol=2e-6)
    assert torch.equal(manual_state.variation_radius, native_state.variation_radius)


def test_phase_evidence_none_default_matches_explicit_policy() -> None:
    torch.manual_seed(1201)
    value = torch.complex(torch.randn(2, 7), torch.randn(2, 7))
    state = ComplexPolarTensor(value, value.abs() + 0.25)
    assert torch.equal(
        state.phase_evidence(), state.phase_evidence(DEFAULT_PHASE_APEX_POLICY)
    )


def test_structural_replacement_preserves_budget_and_replaces_every_module() -> None:
    source = nn.Sequential(_manual_linear(), nn.Sequential(ComplexLinear(5, 3)))
    native = copy.deepcopy(source)
    source_scalars = represented_real_parameter_count(source)
    source_bytes = parameter_storage_bytes(source)
    report = replace_split_real_complex_linears(native)
    assert report.modules_replaced == 2
    assert report.complex_weight_elements == 7 * 5 + 5 * 3
    assert represented_real_parameter_count(native) == source_scalars
    assert parameter_storage_bytes(native) == source_bytes
    assert not any(isinstance(module, ComplexLinear) for module in native.modules())
    assert (
        sum(isinstance(module, NativeComplexLinear) for module in native.modules()) == 2
    )
