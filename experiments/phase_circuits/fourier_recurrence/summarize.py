#!/usr/bin/env python3
"""Extract compact mechanism metrics from Fourier recurrence results.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

MODEL_NAMES = (
    "exact_analytic",
    "shared_learned",
    "prefix_stagewise",
    "balanced_seen_stagewise",
    "transported_shared",
)


def mapping(value: object, *, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be an object")
    return cast(dict[str, object], value)


def number(value: object, *, label: str) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise TypeError(f"{label} must be numeric")
    return float(value)


def metric(value: object, key: str, *, label: str) -> float:
    return number(mapping(value, label=label).get(key), label=f"{label}.{key}")


def summarize(path: Path) -> dict[str, object]:
    raw = cast(object, json.loads(path.read_text(encoding="utf-8")))
    result = mapping(raw, label=str(path))
    if result.get("format") != "factored_complex_fourier_recurrence_result.v1":
        raise ValueError(f"unexpected Fourier result format: {path}")
    evaluation = mapping(result.get("evaluation"), label="evaluation")
    training = mapping(result.get("training"), label="training")
    losses = mapping(training.get("losses"), label="training.losses")
    arms: dict[str, object] = {}
    for name in MODEL_NAMES:
        arm = mapping(evaluation.get(name), label=f"evaluation.{name}")
        lengths = mapping(arm.get("lengths"), label=f"evaluation.{name}.lengths")
        selected_lengths: dict[str, object] = {}
        for length in ("16", "32", "256"):
            length_metrics = mapping(lengths.get(length), label=f"{name}.{length}")
            forward = length_metrics.get("forward_vs_factored_oracle")
            inverse = length_metrics.get("inverse_from_direct_dft")
            convolution = length_metrics.get("circular_convolution")
            parseval = length_metrics.get("parseval")
            stages_value = length_metrics.get("stagewise_forward_error")
            if not isinstance(stages_value, list):
                raise TypeError(
                    f"{name}.{length}.stagewise_forward_error must be a list"
                )
            stages = cast(list[object], stages_value)
            selected_lengths[length] = {
                "forward_relative_l2": metric(
                    forward, "relative_l2", label=f"{name}.{length}.forward"
                ),
                "inverse_relative_l2": metric(
                    inverse, "relative_l2", label=f"{name}.{length}.inverse"
                ),
                "convolution_relative_l2": metric(
                    convolution,
                    "relative_l2",
                    label=f"{name}.{length}.convolution",
                ),
                "parseval_max_relative_error": metric(
                    parseval,
                    "maximum_relative_error",
                    label=f"{name}.{length}.parseval",
                ),
                "stage_relative_l2": [
                    metric(stage, "relative_l2", label=f"{name}.{length}.stage")
                    for stage in stages
                ],
            }
        arm_summary: dict[str, object] = {
            "coefficients": arm.get("coefficients"),
            "lengths": selected_lengths,
        }
        loss_value = losses.get(name)
        if isinstance(loss_value, list) and loss_value:
            typed_losses = cast(list[object], loss_value)
            arm_summary["first_recorded_loss"] = number(
                typed_losses[0], label=f"training.losses.{name}[0]"
            )
            arm_summary["last_recorded_preupdate_loss"] = number(
                typed_losses[-1], label=f"training.losses.{name}[-1]"
            )
        arms[name] = arm_summary
    return {
        "result": str(path.resolve()),
        "git_commit": result.get("git_commit"),
        "seed_provenance": result.get("seed_provenance"),
        "arms": arms,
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
