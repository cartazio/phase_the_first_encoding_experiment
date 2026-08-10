#!/usr/bin/env python3
"""Compare compact pseudo-linear phase coordinates across checkpoints.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import math
from enum import Enum
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor


class CheckpointMatrixParameterization(str, Enum):
    """Inert deserialization stand-in for snapshot experiment metadata."""

    EUCLIDEAN = "euclidean"
    SINE_CENTERED = "sine_centered"
    WRAPPED_LINEAR = "wrapped_linear"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("initial", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument(
        "--parameterization",
        choices=("sine_centered", "wrapped_linear"),
        default="sine_centered",
    )
    return parser.parse_args()


def model_state(path: Path) -> dict[str, Tensor]:
    checkpoint_enum = (
        CheckpointMatrixParameterization,
        "phase_the_first.compact_matrix.MatrixParameterization",
    )
    with torch.serialization.safe_globals([checkpoint_enum]):
        payload = torch.load(path, map_location="cpu", weights_only=True)
    return cast(dict[str, Tensor], payload["model"])


def angle_vector(
    state: dict[str, Tensor],
) -> tuple[tuple[str, ...], npt.NDArray[np.float32]]:
    names = tuple(sorted(name for name in state if name.endswith(".angles")))
    values = torch.cat(
        [state[name].detach().float().flatten() for name in names]
    ).numpy()
    return names, values


def quantiles(values: npt.NDArray[np.float32]) -> dict[str, float]:
    return {
        label: float(np.quantile(values, probability))
        for label, probability in (
            ("p00", 0.0),
            ("p01", 0.01),
            ("p10", 0.1),
            ("p50", 0.5),
            ("p90", 0.9),
            ("p99", 0.99),
            ("p100", 1.0),
        )
    }


def main() -> None:
    args = arguments()
    initial_names, initial = angle_vector(model_state(args.initial))
    current_names, current = angle_vector(model_state(args.current))
    if initial_names != current_names:
        raise ValueError("compact matrix angle tensors differ between checkpoints")
    absolute_angle = np.abs(current)
    if args.parameterization == "sine_centered":
        effective_weight = np.sin(current)
        boundary_distance = np.abs(np.cos(current))
    else:
        pi = np.float32(math.pi)
        tau = np.float32(math.tau)
        wrapped_angle = np.remainder(current + pi, tau) - pi
        effective_weight = wrapped_angle / pi
        boundary_distance = pi - np.abs(wrapped_angle)
    displacement = current - initial
    report = {
        "angle_tensors": len(current_names),
        "angles": current.size,
        "theta": quantiles(current),
        "absolute_theta": quantiles(absolute_angle),
        "effective_weight": quantiles(effective_weight),
        "absolute_effective_weight": quantiles(np.abs(effective_weight)),
        "delta_theta": quantiles(displacement),
        "absolute_delta_theta": quantiles(np.abs(displacement)),
        "parameterization": args.parameterization,
        "boundary_distance": {
            "minimum": float(boundary_distance.min()),
            "fraction_below_0.1": np.count_nonzero(
                boundary_distance < 0.1
            )
            / boundary_distance.size,
            "fraction_below_0.01": np.count_nonzero(
                boundary_distance < 0.01
            )
            / boundary_distance.size,
        },
        "branch_occupancy": {
            "principal_branch_fraction": np.count_nonzero(absolute_angle <= math.pi / 2)
            / absolute_angle.size,
            "secondary_branch_fraction": np.count_nonzero(absolute_angle > math.pi / 2)
            / absolute_angle.size,
        },
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
