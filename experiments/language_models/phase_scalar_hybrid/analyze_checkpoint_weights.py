"""Publish geometry-aware checkpoint weight distributions to TensorBoard."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter

from phase_the_first.phase_scalar_hybrid import (
    ARCHITECTURE_KEY,
    Config,
    ParameterGeometry,
    PhaseScalarHybridByteLanguageModel,
    classify_parameters,
)

QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)


def load_checkpoint(path: Path) -> dict[str, object]:
    """Load one trusted, locally generated training checkpoint on CPU."""
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(loaded, dict):
        raise TypeError(f"checkpoint {path} is not a mapping")
    return cast(dict[str, object], loaded)


def tensor_summary(values: Tensor) -> dict[str, float | int]:
    values = values.float()
    quantiles = torch.quantile(
        values,
        torch.tensor(QUANTILES, dtype=values.dtype),
    )
    summary: dict[str, float | int] = {
        "count": values.numel(),
        "mean": values.mean().item(),
        "std": values.std(unbiased=False).item(),
        "rms": values.square().mean().sqrt().item(),
        "min": values.min().item(),
        "max": values.max().item(),
    }
    summary.update(
        {
            f"q{round(100 * probability):02d}": value.item()
            for probability, value in zip(QUANTILES, quantiles, strict=True)
        }
    )
    return summary


def circular_summary(angles: Tensor) -> dict[str, float]:
    angles = angles.float()
    mean_sine = angles.sin().mean()
    mean_cosine = angles.cos().mean()
    return {
        "circular_mean": torch.atan2(mean_sine, mean_cosine).item(),
        "mean_resultant_length": torch.hypot(mean_sine, mean_cosine).item(),
        "circular_variance": (1.0 - torch.hypot(mean_sine, mean_cosine)).item(),
    }


def checkpoint_step(checkpoint: Mapping[str, object], path: Path) -> int:
    step = checkpoint.get("step")
    if not isinstance(step, int):
        raise TypeError(f"checkpoint {path} has no integer step")
    return step


def analyze(
    checkpoint_paths: Sequence[Path],
    tensorboard_dir: Path,
    summary_path: Path,
) -> list[dict[str, object]]:
    if not checkpoint_paths:
        raise ValueError("at least one checkpoint is required")

    first = load_checkpoint(checkpoint_paths[0])
    architecture_key = first.get("architecture_key")
    if architecture_key != ARCHITECTURE_KEY:
        raise ValueError(
            f"expected architecture {ARCHITECTURE_KEY!r}, got {architecture_key!r}"
        )
    raw_config = first.get("config")
    raw_state = first.get("model")
    if not isinstance(raw_config, dict) or not isinstance(raw_state, Mapping):
        raise TypeError("checkpoint config/model payload has the wrong type")
    config = Config(**cast(dict[str, Any], raw_config))
    state = cast(Mapping[str, Tensor], raw_state)
    document_codebook = state.get("input_embedding.document_codebook")
    if document_codebook is None:
        raise KeyError("checkpoint lacks the document codebook")
    model = PhaseScalarHybridByteLanguageModel(config, document_codebook.shape[0])
    classified = classify_parameters(model)
    names_by_geometry = {
        geometry: [item.name for item in classified if item.geometry is geometry]
        for geometry in ParameterGeometry
    }

    records: list[dict[str, object]] = []
    tensorboard_dir.mkdir(parents=True, exist_ok=True)
    with SummaryWriter(log_dir=tensorboard_dir) as writer:
        for path in sorted(checkpoint_paths):
            checkpoint = first if path == checkpoint_paths[0] else load_checkpoint(path)
            if checkpoint.get("architecture_key") != ARCHITECTURE_KEY:
                raise ValueError(f"architecture mismatch in {path}")
            raw_checkpoint_state = checkpoint.get("model")
            if not isinstance(raw_checkpoint_state, Mapping):
                raise TypeError(f"checkpoint {path} has no model mapping")
            checkpoint_state = cast(Mapping[str, Tensor], raw_checkpoint_state)
            step = checkpoint_step(checkpoint, path)

            euclidean = torch.cat(
                [
                    checkpoint_state[name].detach().flatten().float()
                    for name in names_by_geometry[ParameterGeometry.EUCLIDEAN_WEIGHT]
                ]
            )
            phase = torch.cat(
                [
                    checkpoint_state[name].detach().flatten().float()
                    for name in names_by_geometry[ParameterGeometry.PHASE_ANGLE]
                ]
            )
            wrapped_phase = torch.atan2(phase.sin(), phase.cos())

            writer.add_histogram("checkpoint_weights/euclidean", euclidean, step)
            writer.add_histogram("checkpoint_weights/phase_angle", wrapped_phase, step)
            writer.add_histogram("checkpoint_weights/phase_sine", phase.sin(), step)
            writer.add_histogram("checkpoint_weights/phase_cosine", phase.cos(), step)

            euclidean_summary = tensor_summary(euclidean)
            phase_summary = tensor_summary(wrapped_phase)
            phase_summary.update(circular_summary(wrapped_phase))
            writer.add_scalar(
                "checkpoint_weight_stats/euclidean_rms",
                cast(float, euclidean_summary["rms"]),
                step,
            )
            writer.add_scalar(
                "checkpoint_weight_stats/phase_resultant_length",
                cast(float, phase_summary["mean_resultant_length"]),
                step,
            )
            records.append(
                {
                    "architecture_key": ARCHITECTURE_KEY,
                    "checkpoint": str(path),
                    "step": step,
                    "euclidean": euclidean_summary,
                    "phase_angle_radians": phase_summary,
                    "phase_uniform_resultant_reference": 0.0,
                    "phase_branch_cut": [-math.pi, math.pi],
                }
            )
        writer.flush()

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--tensorboard-dir", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    arguments = parser.parse_args()
    records = analyze(
        arguments.checkpoints,
        arguments.tensorboard_dir,
        arguments.summary,
    )
    print(json.dumps(records[-1], indent=2))


if __name__ == "__main__":
    main()
