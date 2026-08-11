from __future__ import annotations

import math

import torch
from torch import nn

from phase_the_first.compact_matrix import (
    CompactPhaseLinear,
    MatrixParameterization,
)


def test_compact_linear_initially_preserves_effective_operator() -> None:
    for parameterization in (
        MatrixParameterization.SINE_CENTERED,
        MatrixParameterization.WRAPPED_LINEAR,
    ):
        torch.manual_seed(13)
        dense = nn.Linear(17, 11, bias=True)

        compact = CompactPhaseLinear.from_linear(dense, parameterization)

        torch.testing.assert_close(
            compact.effective_weight(), dense.weight, rtol=0.0, atol=6.0e-8
        )
        assert compact.bias is not None
        torch.testing.assert_close(compact.bias, dense.bias, rtol=0.0, atol=0.0)


def test_bfloat16_wrapped_linear_retains_principal_coordinate_resolution() -> None:
    effective = torch.linspace(-0.1, 0.1, 4096, dtype=torch.float32).reshape(64, 64)
    dense = nn.Linear(64, 64, bias=False)
    with torch.no_grad():
        dense.weight.copy_(effective)
    compact = CompactPhaseLinear.from_linear(
        dense, MatrixParameterization.WRAPPED_LINEAR
    ).to(dtype=torch.bfloat16)
    compact.retract_parameters_()

    materialized = compact.effective_weight()
    wrapped_reference = (
        (torch.remainder(compact.angles.float() + math.pi, math.tau) - math.pi)
        / math.pi
    ).to(torch.bfloat16)

    torch.testing.assert_close(materialized, wrapped_reference, rtol=0.0, atol=0.0)
    assert torch.unique(materialized).numel() > 512


def test_wrapped_linear_retraction_restores_principal_representative() -> None:
    angles = torch.tensor(
        [[-7.0 * math.pi, -math.pi, -0.25], [0.0, math.pi, 9.0 * math.pi]],
        dtype=torch.float32,
    )
    compact = CompactPhaseLinear(
        angles,
        None,
        MatrixParameterization.WRAPPED_LINEAR,
    )

    compact.retract_parameters_()

    assert bool(torch.all(compact.angles >= -math.pi))
    assert bool(torch.all(compact.angles < math.pi))
    torch.testing.assert_close(
        compact.effective_weight(), compact.angles / math.pi, rtol=0.0, atol=0.0
    )
