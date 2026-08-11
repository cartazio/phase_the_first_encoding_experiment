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


def optimizer_geometry_for(
    treatment: PrimePhaseMatrixOptimizerTreatment,
) -> tuple[float, float, float]:
    model = OptimizerGeometryProbe()
    config = PrimePhaseTrainingConfig(
        learning_rate=3.0e-4,
        matrix_parameterization=MatrixParameterization.WRAPPED_LINEAR,
        matrix_optimizer_treatment=treatment,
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

    assert ordinary_phase_group["lr"] == config.learning_rate
    assert matrix_group["weight_decay"] == 0.0
    assert ordinary_phase_group["weight_decay"] == 0.0

    model.matrix.angles.grad = torch.full_like(model.matrix.angles, 1.0 / math.pi)
    model.offset.values.grad = torch.ones_like(model.offset.values)
    transform_matrix_gradients_for_optimizer_(model, config)
    matrix_learning_rate = matrix_group["lr"]
    assert isinstance(matrix_learning_rate, float)
    return (
        matrix_learning_rate,
        float(model.matrix.angles.grad.mean()),
        float(model.offset.values.grad.mean()),
    )


def test_wrapped_optimizer_causal_controls_are_distinct() -> None:
    base = 3.0e-4
    cases = (
        (
            PrimePhaseMatrixOptimizerTreatment.MATRIX_LEARNING_RATE_PI,
            base * math.pi,
            1.0 / math.pi,
        ),
        (
            PrimePhaseMatrixOptimizerTreatment.MATRIX_GRADIENT_PI,
            base,
            1.0,
        ),
        (
            PrimePhaseMatrixOptimizerTreatment.MATCHED_EFFECTIVE_STEP,
            base * math.pi,
            1.0,
        ),
    )
    for treatment, expected_learning_rate, expected_gradient in cases:
        matrix_learning_rate, matrix_gradient, ordinary_gradient = (
            optimizer_geometry_for(treatment)
        )
        assert matrix_learning_rate == expected_learning_rate
        assert abs(matrix_gradient - expected_gradient) < 1.0e-7
        assert ordinary_gradient == 1.0


def test_nonshared_matrix_treatments_are_specific_to_wrapped_linear() -> None:
    for treatment in (
        PrimePhaseMatrixOptimizerTreatment.MATRIX_LEARNING_RATE_PI,
        PrimePhaseMatrixOptimizerTreatment.MATRIX_GRADIENT_PI,
        PrimePhaseMatrixOptimizerTreatment.MATCHED_EFFECTIVE_STEP,
    ):
        model = OptimizerGeometryProbe()
        config = PrimePhaseTrainingConfig(
            matrix_parameterization=MatrixParameterization.SINE_CENTERED,
            matrix_optimizer_treatment=treatment,
        )

        try:
            prime_optimizer_parameter_groups(model, config)
        except ValueError as error:
            assert "requires wrapped_linear" in str(error)
        else:
            raise AssertionError("invalid optimizer treatment was accepted")
