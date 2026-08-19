"""Cartesian-complex linear backends for matched model measurements.

Author: Carter Schonwald

The historical phase model stores its authoritative hidden value as a Cartesian
complex tensor, but ``ComplexLinear`` evaluates each map through four real
``F.linear`` calls. This module supplies the exactly corresponding native
complex module and a structural replacement used by the end-to-end benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from phase_the_first.hierarchical.complex_polar import (
    ComplexLinear,
    ComplexPolarTensor,
)


def complex_to_pair(value: Tensor) -> Tensor:
    """Expose one complex tensor as interleaved real/imaginary coordinates."""
    if not torch.is_complex(value):
        raise TypeError("complex pair conversion requires a complex tensor")
    return torch.view_as_real(value)


def pair_to_complex(value: Tensor) -> Tensor:
    """Interpret a final real/imaginary pair as a complex tensor."""
    if torch.is_complex(value) or value.shape[-1] != 2:
        raise TypeError("paired Cartesian values require a final axis of length two")
    return torch.view_as_complex(value.contiguous())


class NativeComplexLinear(nn.Module):
    """The native-complex implementation of the historical complex-linear map."""

    weight: nn.Parameter

    def __init__(self, weight: Tensor) -> None:
        super().__init__()
        if not torch.is_complex(weight) or weight.ndim != 2:
            raise TypeError("native complex weight must be a rank-two complex tensor")
        self.weight = nn.Parameter(weight.detach().clone())

    @classmethod
    def from_split_real(cls, source: ComplexLinear) -> NativeComplexLinear:
        return cls(torch.complex(source.weight_real, source.weight_imag))

    def forward(self, value: Tensor) -> Tensor:
        if not torch.is_complex(value):
            raise TypeError("NativeComplexLinear requires a complex tensor")
        return F.linear(value, self.weight)

    def forward_state(self, state: ComplexPolarTensor) -> ComplexPolarTensor:
        value = self(state.value)
        envelope = F.linear(state.variation_radius, self.weight.abs())
        return ComplexPolarTensor(value, envelope)


@dataclass(frozen=True, slots=True)
class ReplacementReport:
    modules_replaced: int
    complex_weight_elements: int

    @property
    def represented_real_scalars(self) -> int:
        return 2 * self.complex_weight_elements


def replace_split_real_complex_linears(module: nn.Module) -> ReplacementReport:
    """Replace every historical split-real ``ComplexLinear`` in ``module``."""
    modules_replaced = 0
    complex_weight_elements = 0
    for name, child in tuple(module.named_children()):
        if isinstance(child, ComplexLinear):
            replacement = NativeComplexLinear.from_split_real(child)
            setattr(module, name, replacement)
            modules_replaced += 1
            complex_weight_elements += replacement.weight.numel()
        else:
            nested = replace_split_real_complex_linears(child)
            modules_replaced += nested.modules_replaced
            complex_weight_elements += nested.complex_weight_elements
    return ReplacementReport(modules_replaced, complex_weight_elements)


def represented_real_parameter_count(module: nn.Module) -> int:
    """Count real scalar degrees of freedom, counting complex entries twice."""
    return sum(
        parameter.numel() * (2 if torch.is_complex(parameter) else 1)
        for parameter in module.parameters()
        if parameter.requires_grad
    )


def parameter_storage_bytes(module: nn.Module) -> int:
    return sum(
        parameter.numel() * parameter.element_size()
        for parameter in module.parameters()
        if parameter.requires_grad
    )


def complex_linear_real_flops(
    rows: int, complex_weight_elements: int, *, passes: int = 1
) -> int:
    """Count complex GEMM work using eight real FLOPs per complex MAC."""
    if rows < 1 or complex_weight_elements < 1 or passes < 1:
        raise ValueError("complex linear FLOP dimensions and passes must be positive")
    return 8 * rows * complex_weight_elements * passes
