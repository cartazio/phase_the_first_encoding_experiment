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
CENTRAL_TAIL_FRACTION = 0.001


def euclidean_role(parameter_name: str) -> str:
    """Map every Euclidean matrix to its semantic operation family."""
    role_markers = {
        ".phase_attention.": "phase_attention",
        ".scalar_attention.": "scalar_attention",
        ".phase_to_scalar.": "phase_to_scalar",
        ".periodic_tangent_mlp.": "phase_mlp",
        ".scalar_mlp.": "scalar_mlp",
        "decoder.scalar_output.": "scalar_decoder",
    }
    matches = [
        role for marker, role in role_markers.items() if marker in parameter_name
    ]
    if len(matches) != 1:
        raise ValueError(f"unclassified Euclidean parameter {parameter_name!r}")
    return matches[0]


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


def wrapped_phase(angles: Tensor) -> Tensor:
    return torch.atan2(angles.sin(), angles.cos())


def channel_resultants(angles: Tensor) -> Tensor:
    """Resultant length across token prototypes for each phase channel."""
    angles = angles.float()
    return torch.hypot(angles.sin().mean(dim=0), angles.cos().mean(dim=0))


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
    euclidean_names_by_role: dict[str, list[str]] = {}
    for name in names_by_geometry[ParameterGeometry.EUCLIDEAN_WEIGHT]:
        euclidean_names_by_role.setdefault(euclidean_role(name), []).append(name)
    banks = model.layout.banks
    phase_bank_slices = {
        "token_identity": banks.token_slice,
        "sequence": banks.sequence_slice,
        "provenance": banks.provenance_slice,
        "flags": banks.flag_slice,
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
            phase_names = names_by_geometry[ParameterGeometry.PHASE_ANGLE]
            if phase_names != ["decoder.phase_prototypes"]:
                raise ValueError(f"unexpected phase parameter layout: {phase_names!r}")
            phase_prototypes = checkpoint_state[phase_names[0]].detach().float()
            all_wrapped_phase = wrapped_phase(phase_prototypes.flatten())

            central_bounds = torch.quantile(
                euclidean,
                torch.tensor(
                    [CENTRAL_TAIL_FRACTION, 1.0 - CENTRAL_TAIL_FRACTION],
                    dtype=euclidean.dtype,
                ),
            )
            central_euclidean = euclidean[
                (euclidean >= central_bounds[0]) & (euclidean <= central_bounds[1])
            ]
            writer.add_histogram(
                "checkpoint_weights/euclidean_central_99_8_percent",
                central_euclidean,
                step,
            )
            euclidean_by_role: dict[str, dict[str, float | int]] = {}
            for role, names in sorted(euclidean_names_by_role.items()):
                role_values = torch.cat(
                    [
                        checkpoint_state[name].detach().flatten().float()
                        for name in names
                    ]
                )
                writer.add_histogram(
                    f"checkpoint_weights/euclidean_by_role/{role}",
                    role_values,
                    step,
                )
                euclidean_by_role[role] = tensor_summary(role_values)

            phase_by_bank: dict[str, dict[str, float | int]] = {}
            for bank_name, bank_slice in phase_bank_slices.items():
                bank_angles = wrapped_phase(phase_prototypes[:, bank_slice])
                writer.add_histogram(
                    f"checkpoint_weights/phase_angle_by_bank/{bank_name}",
                    bank_angles,
                    step,
                )
                writer.add_histogram(
                    f"checkpoint_weights/phase_channel_resultant_by_bank/{bank_name}",
                    channel_resultants(bank_angles),
                    step,
                )
                bank_summary = tensor_summary(bank_angles.flatten())
                bank_summary.update(circular_summary(bank_angles.flatten()))
                phase_by_bank[bank_name] = bank_summary

            euclidean_summary = tensor_summary(euclidean)
            euclidean_summary["central_lower_0_1_percent"] = central_bounds[0].item()
            euclidean_summary["central_upper_99_9_percent"] = central_bounds[1].item()
            phase_summary = tensor_summary(all_wrapped_phase)
            phase_summary.update(circular_summary(all_wrapped_phase))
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
                    "euclidean_by_role": euclidean_by_role,
                    "phase_angle_radians": phase_summary,
                    "phase_angle_by_bank": phase_by_bank,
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
