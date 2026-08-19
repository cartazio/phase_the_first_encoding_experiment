#!/usr/bin/env python3
"""Extract a compact mechanism table from verified recurrence results.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

MODEL_NAMES = (
    "shared",
    "prefix_unshared",
    "balanced_independent",
    "balanced_cloned",
    "transported_shared",
)


def object_mapping(value: object, *, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be a JSON object")
    return cast(dict[str, object], value)


def number(value: object, *, label: str) -> float:
    if not isinstance(value, int | float):
        raise TypeError(f"{label} must be numeric")
    return float(value)


def integer(value: object, *, label: str) -> int:
    if not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    return value


def numeric_list(value: object, *, label: str) -> list[float]:
    if not isinstance(value, list):
        raise TypeError(f"{label} must be a list")
    raw = cast(list[object], value)
    return [number(item, label=f"{label} item") for item in raw]


def summarize_arm(
    name: str,
    evaluation_value: object,
    training_value: dict[str, object],
) -> dict[str, object]:
    evaluation = object_mapping(evaluation_value, label=f"evaluation.{name}")
    local = object_mapping(evaluation.get("local_cells"), label=f"{name}.local")
    if name == "shared":
        local_correct = [integer(local.get("correct_cases"), label="correct_cases")]
        local_error = [
            number(
                local.get("coefficient_max_abs_error"),
                label="coefficient_max_abs_error",
            )
        ]
    else:
        local_correct = [
            int(value)
            for value in numeric_list(
                local.get("correct_cases_by_position"),
                label="correct_cases_by_position",
            )
        ]
        local_error = numeric_list(
            local.get("coefficient_max_abs_error_by_position"),
            label="coefficient_max_abs_error_by_position",
        )
    exhaustive = object_mapping(
        evaluation.get("exhaustive_unseen_width"), label=f"{name}.exhaustive"
    )
    sampled = object_mapping(
        evaluation.get("sampled_unseen_widths"), label=f"{name}.sampled"
    )
    width_30 = object_mapping(sampled.get("30"), label=f"{name}.sampled.30")
    coefficients = object_mapping(
        evaluation.get("coefficients"), label=f"{name}.coefficients"
    )
    loss_name = f"{name}_loss"
    loss_value = training_value.get(loss_name)
    final_loss: float | None = None
    if isinstance(loss_value, list) and loss_value:
        losses = cast(list[object], loss_value)
        final_loss = number(losses[-1], label=f"training.{loss_name}[-1]")
    wall = object_mapping(training_value.get("wall_seconds"), label="wall_seconds")
    result: dict[str, object] = {
        "local_truth_table_cells": len(local_correct),
        "local_truth_table_min_correct_of_8": min(local_correct),
        "local_truth_table_max_correct_of_8": max(local_correct),
        "local_coefficient_max_abs_error": max(local_error),
        "width_8_hard_correct": integer(
            exhaustive.get("hard_correct"), label="width_8_hard_correct"
        ),
        "width_8_pairs": integer(exhaustive.get("pairs"), label="width_8_pairs"),
        "width_30_hard_correct": integer(
            width_30.get("hard_correct"), label="width_30_hard_correct"
        ),
        "width_30_pairs": integer(width_30.get("pairs"), label="width_30_pairs"),
        "width_30_soft_mse": number(
            width_30.get("soft_mse"), label="width_30_soft_mse"
        ),
        "width_30_minimum_margin": number(
            width_30.get("minimum_absolute_output_margin"),
            label="width_30_minimum_margin",
        ),
        "final_recorded_loss": final_loss,
    }
    if name in wall:
        result["wall_seconds"] = number(wall[name], label=f"wall_seconds.{name}")
    dispersion = coefficients.get("maximum_cell_deviation_from_mean")
    if dispersion is not None:
        result["maximum_cell_deviation_from_mean"] = number(
            dispersion, label="maximum_cell_deviation_from_mean"
        )
    return result


def summarize(path: Path) -> dict[str, object]:
    raw = cast(object, json.loads(path.read_text(encoding="utf-8")))
    result = object_mapping(raw, label=str(path))
    if result.get("format") != "phase_calculator_balanced_recurrence_result.v1":
        raise ValueError(f"unexpected result format: {path}")
    evaluation = object_mapping(result.get("evaluation"), label="evaluation")
    training = object_mapping(result.get("training"), label="training")
    property_checks = object_mapping(
        result.get("executable_property_checks"), label="executable_property_checks"
    )
    return {
        "result": str(path.resolve()),
        "git_commit": result.get("git_commit"),
        "seed_provenance": result.get("seed_provenance"),
        "derived_seeds": result.get("derived_seeds"),
        "property_checks": property_checks,
        "arms": {
            name: summarize_arm(name, evaluation.get(name), training)
            for name in MODEL_NAMES
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = cast(list[Path], args.results)
    print(json.dumps([summarize(path) for path in paths], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
