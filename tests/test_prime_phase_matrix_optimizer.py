from __future__ import annotations

import math

import torch
from torch import nn

from phase_the_first.compact_matrix import (
    CompactPhaseLinear,
    MatrixParameterization,
)
from phase_the_first.parameter_geometry import CircularPhaseOffsets
from phase_the_first.prime_phase_training import (
    PrimePhaseMatrixOptimizerTreatment,
    PrimePhaseTrainingConfig,
    prime_optimizer_parameter_groups,
    transform_matrix_gradients_for_optimizer_,
)


class OptimizerGeometryProbe(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.matrix = CompactPhaseLinear.from_linear(
            nn.Linear(3, 2, bias=False), MatrixParameterization.WRAPPED_LINEAR
        )
        self.offset = CircularPhaseOffsets((5,))


def test_prime_phase_science_defaults_to_float32() -> None:
    assert PrimePhaseTrainingConfig().phase_dtype == "float32"


def test_matched_wrapped_optimizer_scales_only_matrix_coordinates() -> None:
    model = OptimizerGeometryProbe()
    config = PrimePhaseTrainingConfig(
        learning_rate=3.0e-4,
        matrix_parameterization=MatrixParameterization.WRAPPED_LINEAR,
        matrix_optimizer_treatment=(
            PrimePhaseMatrixOptimizerTreatment.MATCHED_EFFECTIVE_STEP
        ),
    )

    groups = prime_optimizer_parameter_groups(model, config)
    matrix_group = next(
        group for group in groups if group.get("optimizer_role") == "matrix_angles"
    )
    ordinary_phase_group = next(
        group
        for group in groups
        if group.get("optimizer_role") == "ordinary_phase_angles"
    )

    assert matrix_group["lr"] == config.learning_rate * math.pi
    assert ordinary_phase_group["lr"] == config.learning_rate
    assert matrix_group["weight_decay"] == 0.0
    assert ordinary_phase_group["weight_decay"] == 0.0

    model.matrix.angles.grad = torch.full_like(model.matrix.angles, 1.0 / math.pi)
    model.offset.values.grad = torch.ones_like(model.offset.values)
    transform_matrix_gradients_for_optimizer_(model, config)
    torch.testing.assert_close(
        model.matrix.angles.grad,
        torch.ones_like(model.matrix.angles),
        rtol=0.0,
        atol=1.0e-7,
    )
    torch.testing.assert_close(
        model.offset.values.grad,
        torch.ones_like(model.offset.values),
        rtol=0.0,
        atol=0.0,
    )


def test_matched_effective_step_is_specific_to_wrapped_linear() -> None:
    model = OptimizerGeometryProbe()
    config = PrimePhaseTrainingConfig(
        matrix_parameterization=MatrixParameterization.SINE_CENTERED,
        matrix_optimizer_treatment=(
            PrimePhaseMatrixOptimizerTreatment.MATCHED_EFFECTIVE_STEP
        ),
    )

    try:
        prime_optimizer_parameter_groups(model, config)
    except ValueError as error:
        assert "matched effective step requires wrapped_linear" in str(error)
    else:
        raise AssertionError("invalid optimizer treatment was accepted")
