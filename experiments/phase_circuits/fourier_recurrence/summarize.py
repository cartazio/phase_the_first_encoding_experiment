#!/usr/bin/env python3
"""Extract compact mechanism metrics from Fourier recurrence results.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import cast

import torch
from torch import Tensor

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


def loss_diagnostics(value: object, *, label: str) -> dict[str, float | int]:
    if not isinstance(value, list) or not value:
        raise TypeError(f"{label} must be a nonempty list")
    items = cast(list[object], value)
    losses = [
        number(item, label=f"{label}[{index}]") for index, item in enumerate(items)
    ]
    minimum = min(losses)
    minimum_index = losses.index(minimum)
    tail = losses[-min(100, len(losses)) :]
    return {
        "minimum_preupdate_loss": minimum,
        "minimum_preupdate_step": minimum_index,
        "last_preupdate_loss": losses[-1],
        "last_over_minimum": losses[-1] / minimum if minimum > 0 else math.inf,
        "tail_100_mean_preupdate_loss": sum(tail) / len(tail),
    }


def complex_pair(value: complex) -> list[float]:
    return [float(value.real), float(value.imag)]


def tensor_float(value: Tensor) -> float:
    return cast(float, value.item())


def tensor_complex(value: Tensor) -> complex:
    return cast(complex, value.item())


def tensor_norm(value: Tensor) -> Tensor:
    return torch.sqrt(torch.sum(torch.abs(value).square()))


def normalized_singular_values_2x2(coefficients: Tensor) -> list[float]:
    gram = coefficients.mH @ coefficients / 2.0
    diagonal_0 = tensor_complex(gram[0, 0]).real
    diagonal_1 = tensor_complex(gram[1, 1]).real
    off_diagonal = tensor_complex(gram[0, 1])
    discriminant = math.sqrt(
        (diagonal_0 - diagonal_1) ** 2 + 4.0 * abs(off_diagonal) ** 2
    )
    eigenvalues = (
        (diagonal_0 + diagonal_1 + discriminant) / 2.0,
        (diagonal_0 + diagonal_1 - discriminant) / 2.0,
    )
    return [math.sqrt(max(0.0, value)) for value in eigenvalues]


def shared_core_diagnostics(
    result: dict[str, object], result_path: Path
) -> dict[str, object]:
    checkpoint_record = mapping(result.get("checkpoint"), label="checkpoint")
    filename = checkpoint_record.get("filename")
    if not isinstance(filename, str):
        raise TypeError("checkpoint.filename must be a string")
    checkpoint = cast(
        object,
        torch.load(
            result_path.parent / filename,
            map_location="cpu",
            weights_only=True,
        ),
    )
    checkpoint = mapping(checkpoint, label="checkpoint payload")
    states = mapping(checkpoint.get("model_states"), label="checkpoint.model_states")
    shared = mapping(states.get("shared_learned"), label="shared_learned state")
    coefficients_value = shared.get("coefficients")
    if not isinstance(coefficients_value, Tensor):
        raise TypeError("shared_learned coefficients must be a tensor")
    coefficients = coefficients_value.to(torch.complex128)
    exact = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.complex128)
    alpha_tensor = torch.vdot(exact.flatten(), coefficients.flatten()) / torch.vdot(
        exact.flatten(), exact.flatten()
    )
    alpha = complex(alpha_tensor.item())
    residual = coefficients - alpha_tensor * exact
    gram_defect = coefficients.mH @ coefficients / 2.0 - torch.eye(
        2, dtype=torch.complex128
    )
    return {
        "checkpoint": str((result_path.parent / filename).resolve()),
        "coefficients": [
            [
                complex_pair(tensor_complex(coefficients[row, column]))
                for column in range(2)
            ]
            for row in range(2)
        ],
        "best_exact_scalar": complex_pair(alpha),
        "relative_residual_after_exact_scalar": tensor_float(
            tensor_norm(residual) / tensor_norm(coefficients)
        ),
        "normalized_gram_defect_frobenius": tensor_float(tensor_norm(gram_defect)),
        "normalized_singular_values": normalized_singular_values_2x2(coefficients),
    }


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
            direct_oracle = length_metrics.get("factored_oracle_vs_direct_dft")
            inverse = length_metrics.get("inverse_from_direct_dft")
            roundtrip = length_metrics.get("forward_inverse_roundtrip")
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
                "factored_vs_direct_relative_l2": metric(
                    direct_oracle,
                    "relative_l2",
                    label=f"{name}.{length}.direct_oracle",
                ),
                "inverse_relative_l2": metric(
                    inverse, "relative_l2", label=f"{name}.{length}.inverse"
                ),
                "roundtrip_relative_l2": metric(
                    roundtrip, "relative_l2", label=f"{name}.{length}.roundtrip"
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
            arm_summary["loss_diagnostics"] = loss_diagnostics(
                cast(object, loss_value),
                label=f"training.losses.{name}",
            )
        arms[name] = arm_summary
    return {
        "result": str(path.resolve()),
        "git_commit": result.get("git_commit"),
        "seed_provenance": result.get("seed_provenance"),
        "shared_core_diagnostics": shared_core_diagnostics(result, path),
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
