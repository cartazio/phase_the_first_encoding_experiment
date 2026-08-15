"""Comparison definitions and metrics for phase-calculator recurrence experiments.

The circuit and training mechanisms live in ``phase_calculator``. This module
owns experiment-domain configuration, replay decoding, exposure census, and
evaluation. CLI and artifact lifecycle remain in the thin runner.

Author: Carter Schonwald
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch
from torch import Tensor

from phase_the_first.phase_calculator import (
    PhaseFullAdderCircuit,
    PositionwisePhaseFullAdderCircuit,
    add_unsigned,
    add_unsigned_positionwise,
    differentiable_add_unsigned,
    differentiable_add_unsigned_positionwise,
    exact_full_adder_coefficients,
    full_adder_truth_table,
    signed_sum_bits,
)
from phase_the_first.randomness import (
    SEED_PROVENANCE,
    fresh_named_seed_roots,
    validate_seed_root_hex,
)

ROOT_NAMES = ("training_initialization", "evaluation_pairs")
MODEL_NAMES = (
    "shared",
    "prefix_unshared",
    "balanced_independent",
    "balanced_cloned",
    "transported_shared",
)

type CalculatorCircuit = PhaseFullAdderCircuit | PositionwisePhaseFullAdderCircuit


@dataclass(frozen=True)
class CalculatorRecurrenceConfig:
    training_root_seed_hex: str
    evaluation_root_seed_hex: str
    steps: int = 5_000
    learning_rate: float = 0.01
    training_widths: tuple[int, ...] = (2, 3, 4)
    exhaustive_width: int = 8
    sampled_widths: tuple[int, ...] = (9, 16, 30)
    sampled_pairs: int = 4_096

    def __post_init__(self) -> None:
        validate_seed_root_hex(self.training_root_seed_hex)
        validate_seed_root_hex(self.evaluation_root_seed_hex)
        if self.steps < 1 or self.sampled_pairs < 1:
            raise ValueError("training steps and sampled pairs must be positive")
        if not self.training_widths or min(self.training_widths) < 2:
            raise ValueError("training widths must all be at least two")
        if self.exhaustive_width <= max(self.training_widths):
            raise ValueError("exhaustive width must be outside training")
        if not self.sampled_widths or min(self.sampled_widths) <= max(
            self.training_widths
        ):
            raise ValueError("sampled widths must be outside training")

    @property
    def maximum_width(self) -> int:
        return max(self.exhaustive_width, *self.sampled_widths)

    @property
    def initialization_seed(self) -> int:
        return derive_seed(self.training_root_seed_hex, "matched-model-initialization")

    @property
    def evaluation_seed(self) -> int:
        return derive_seed(self.evaluation_root_seed_hex, "evaluation-operand-pairs")


def derive_seed(root_hex: str, domain: str) -> int:
    validate_seed_root_hex(root_hex)
    root = bytes.fromhex(root_hex)
    digest = hashlib.sha3_256(
        b"phase-fourier-shared-positionwise/v1\0"
        + domain.encode("utf-8")
        + b"\0"
        + root
    ).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def load_or_elect_roots(replay_path: Path | None) -> tuple[dict[str, str], str]:
    """Elect fresh split roots or decode an explicitly supplied prior record."""
    if replay_path is None:
        return fresh_named_seed_roots(ROOT_NAMES), SEED_PROVENANCE
    raw = cast(object, json.loads(replay_path.read_text(encoding="utf-8")))
    if not isinstance(raw, dict):
        raise TypeError("replay root must be a JSON object")
    record = cast(dict[str, object], raw)
    roots_value = record.get("seed_roots")
    if isinstance(roots_value, dict):
        raw_roots = cast(dict[object, object], roots_value)
        if set(raw_roots) == set(ROOT_NAMES):
            roots = {
                name: value
                for name, value in raw_roots.items()
                if isinstance(name, str) and isinstance(value, str)
            }
        elif set(raw_roots) == {"training", "evaluation"}:
            roots = {
                "training_initialization": cast(str, raw_roots["training"]),
                "evaluation_pairs": cast(str, raw_roots["evaluation"]),
            }
        else:
            raise ValueError("replay seed_roots use an unknown schema")
    else:
        config_value = record.get("experiment_config")
        if not isinstance(config_value, dict):
            raise TypeError("replay record is missing experiment_config")
        old_config = cast(dict[str, object], config_value)
        single_root = old_config.get("root_seed_hex")
        if isinstance(single_root, str):
            roots = {
                "training_initialization": single_root,
                "evaluation_pairs": single_root,
            }
        else:
            training_root = old_config.get("training_root_seed_hex")
            evaluation_root = old_config.get("evaluation_root_seed_hex")
            if not isinstance(training_root, str) or not isinstance(
                evaluation_root, str
            ):
                raise TypeError("replay config does not contain recognized roots")
            roots = {
                "training_initialization": training_root,
                "evaluation_pairs": evaluation_root,
            }
    if set(roots) != set(ROOT_NAMES):
        raise ValueError("replay roots are incomplete")
    for root in roots.values():
        validate_seed_root_hex(root)
    return roots, f"explicit replay from {replay_path.resolve()}"


def hard_prediction(
    circuit: CalculatorCircuit,
    left: Tensor,
    right: Tensor,
    *,
    width: int,
) -> Tensor:
    if isinstance(circuit, PositionwisePhaseFullAdderCircuit):
        return add_unsigned_positionwise(circuit, left, right, width=width)
    return add_unsigned(circuit, left, right, width=width)


def soft_prediction(
    circuit: CalculatorCircuit,
    left: Tensor,
    right: Tensor,
    *,
    width: int,
) -> Tensor:
    if isinstance(circuit, PositionwisePhaseFullAdderCircuit):
        return differentiable_add_unsigned_positionwise(
            circuit, left, right, width=width
        )
    return differentiable_add_unsigned(circuit, left, right, width=width)


@torch.no_grad()
def local_cell_metrics(circuit: CalculatorCircuit) -> dict[str, object]:
    inputs, targets = full_adder_truth_table()
    exact = exact_full_adder_coefficients()
    if isinstance(circuit, PositionwisePhaseFullAdderCircuit):
        outputs = torch.stack(
            tuple(
                circuit(inputs, position=position)
                for position in range(circuit.maximum_width)
            )
        )
        correct = (
            ((outputs >= 0.0) == (targets[None, ...] >= 0.0)).all(dim=-1).sum(dim=-1)
        )
        coefficient_error = (
            (circuit.coefficients - exact[None, ...]).abs().amax(dim=(-2, -1))
        )
        return {
            "correct_cases_by_position": correct.tolist(),
            "coefficient_max_abs_error_by_position": coefficient_error.tolist(),
        }
    outputs = circuit(inputs)
    return {
        "correct_cases": int(((outputs >= 0.0) == (targets >= 0.0)).all(dim=-1).sum()),
        "coefficient_max_abs_error": float((circuit.coefficients - exact).abs().max()),
    }


@torch.no_grad()
def coefficient_metrics(
    circuit: CalculatorCircuit,
    initial: CalculatorCircuit | None,
) -> dict[str, object]:
    result: dict[str, object] = {}
    if initial is not None:
        movement = circuit.coefficients - initial.coefficients
        result.update(
            {
                "movement_l2": cast(float, torch.linalg.vector_norm(movement).item()),
                "movement_max_abs": float(torch.max(torch.abs(movement))),
            }
        )
    if isinstance(circuit, PositionwisePhaseFullAdderCircuit):
        mean = circuit.coefficients.mean(dim=0, keepdim=True)
        result["maximum_cell_deviation_from_mean"] = float(
            torch.max(torch.abs(circuit.coefficients - mean))
        )
    return result


@torch.no_grad()
def coefficient_max_abs_difference(left: Tensor, right: Tensor) -> float:
    """Measure coefficient identity without retaining an autograd graph."""
    return float(torch.max(torch.abs(left - right)))


def teacher_input_triple_counts(
    training_widths: tuple[int, ...],
    *,
    maximum_width: int,
) -> dict[str, object]:
    role_counts = torch.zeros(max(training_widths), 8, dtype=torch.int64)
    for width in training_widths:
        values = torch.arange(1 << width, dtype=torch.int64)
        left, right = torch.meshgrid(values, values, indexing="ij")
        flat_left = left.flatten()
        flat_right = right.flatten()
        carry = torch.zeros_like(flat_left)
        for role in range(width):
            left_bit = flat_left.bitwise_right_shift(role).bitwise_and(1)
            right_bit = flat_right.bitwise_right_shift(role).bitwise_and(1)
            triple = left_bit + 2 * right_bit + 4 * carry
            role_counts[role] += torch.bincount(triple, minlength=8)
            carry = (left_bit + right_bit + carry).floor_divide(2)
    prefix = torch.zeros(maximum_width, 8, dtype=torch.int64)
    prefix[: role_counts.shape[0]] = role_counts
    balanced = role_counts.sum(dim=0).expand(maximum_width, -1).clone()
    return {
        "shared_by_input_triple": role_counts.sum(dim=0).tolist(),
        "by_logical_role_and_input_triple": role_counts.tolist(),
        "prefix_bank_by_cell_and_input_triple": prefix.tolist(),
        "cyclic_balanced_bank_by_cell_and_input_triple": balanced.tolist(),
    }


@torch.no_grad()
def operand_metrics(
    circuit: CalculatorCircuit,
    left: Tensor,
    right: Tensor,
    *,
    width: int,
) -> dict[str, object]:
    predicted = hard_prediction(circuit, left, right, width=width)
    soft = soft_prediction(circuit, left, right, width=width)
    target_bits = signed_sum_bits(left, right, width=width)
    residual = soft - target_bits
    return {
        "hard_correct": int((predicted == left + right).sum()),
        "pairs": left.numel(),
        "soft_mse": float(torch.mean(residual.square())),
        "soft_maximum_absolute_error": float(torch.max(torch.abs(residual))),
        "minimum_absolute_output_margin": float(torch.min(torch.abs(soft))),
        "soft_mse_by_output_position": torch.mean(residual.square(), dim=0).tolist(),
    }


def exhaustive_width_metrics(
    circuit: CalculatorCircuit, width: int
) -> dict[str, object]:
    values = torch.arange(1 << width, dtype=torch.int64)
    left, right = torch.meshgrid(values, values, indexing="ij")
    return operand_metrics(
        circuit,
        left.flatten(),
        right.flatten(),
        width=width,
    )


def sampled_operand_pairs(
    config: CalculatorRecurrenceConfig,
) -> dict[int, tuple[Tensor, Tensor]]:
    generator = torch.Generator(device="cpu").manual_seed(config.evaluation_seed)
    result: dict[int, tuple[Tensor, Tensor]] = {}
    for width in config.sampled_widths:
        limit = 1 << width
        result[width] = (
            torch.randint(
                limit,
                (config.sampled_pairs,),
                generator=generator,
                dtype=torch.int64,
            ),
            torch.randint(
                limit,
                (config.sampled_pairs,),
                generator=generator,
                dtype=torch.int64,
            ),
        )
    return result


def evaluate_circuit(
    circuit: CalculatorCircuit,
    config: CalculatorRecurrenceConfig,
    samples: dict[int, tuple[Tensor, Tensor]],
) -> dict[str, object]:
    extrapolation = {
        str(width): operand_metrics(circuit, left, right, width=width)
        for width, (left, right) in samples.items()
    }
    return {
        "local_cells": local_cell_metrics(circuit),
        "training_widths": {
            str(width): exhaustive_width_metrics(circuit, width)
            for width in config.training_widths
        },
        "exhaustive_unseen_width": {
            "width": config.exhaustive_width,
            **exhaustive_width_metrics(circuit, config.exhaustive_width),
        },
        "sampled_unseen_widths": extrapolation,
    }


def restricted_restore_models(
    states_value: object,
    *,
    maximum_width: int,
) -> dict[str, CalculatorCircuit]:
    if not isinstance(states_value, dict):
        raise TypeError("comparison checkpoint model states are missing")
    states = cast(dict[object, object], states_value)
    if set(states) != set(MODEL_NAMES):
        raise ValueError("comparison checkpoint model set differs")
    models: dict[str, CalculatorCircuit] = {}
    for name in MODEL_NAMES:
        raw_state = states[name]
        if not isinstance(raw_state, dict):
            raise TypeError(f"checkpoint state for {name} is not a mapping")
        state = cast(dict[str, Tensor], raw_state)
        model: CalculatorCircuit = (
            PhaseFullAdderCircuit()
            if name == "shared"
            else PositionwisePhaseFullAdderCircuit(maximum_width)
        )
        model.load_state_dict(state)
        models[name] = model
    return models


def restricted_load_model_states(
    states_value: object,
    *,
    maximum_width: int,
) -> dict[str, int]:
    models = restricted_restore_models(
        states_value,
        maximum_width=maximum_width,
    )
    return {
        name: sum(parameter.numel() for parameter in model.parameters())
        for name, model in models.items()
    }
