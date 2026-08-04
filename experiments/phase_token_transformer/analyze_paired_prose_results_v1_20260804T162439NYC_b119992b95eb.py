# pyright: strict

"""Check paired prose runs without promoting batch noise to architecture evidence.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

EQUALITY_BAND_BPB = 1e-4
PAIRED_SEED_NAMES: tuple[str, ...] = (
    "transformer_initialization",
    "paired_training_sampler",
    "initial_validation_sampler",
    "training_evaluation_sampler",
    "validation_evaluation_sampler",
    "test_evaluation_sampler",
)


@dataclass(frozen=True)
class RunView:
    path: Path
    payload: Mapping[str, object]

    @classmethod
    def load(cls, path: Path) -> RunView:
        raw = cast(object, json.loads(path.read_text(encoding="utf-8")))
        if not isinstance(raw, dict):
            raise TypeError(f"run payload must be an object: {path}")
        envelope = cast(Mapping[str, object], raw)
        results = envelope.get("results")
        if results is None:
            return cls(path, envelope)
        if not isinstance(results, list):
            raise TypeError(f"{path}: expected exactly one result in envelope")
        result_list = cast(list[object], results)
        if len(result_list) != 1:
            raise TypeError(f"{path}: expected exactly one result in envelope")
        result = result_list[0]
        if not isinstance(result, dict):
            raise TypeError(f"{path}: enveloped result must be an object")
        return cls(path, cast(Mapping[str, object], result))

    def mapping(self, key: str) -> Mapping[str, object]:
        value = self.payload[key]
        if not isinstance(value, dict):
            raise TypeError(f"{self.path}: {key} must be an object")
        return cast(Mapping[str, object], value)

    def number(self, key: str) -> float:
        value = self.payload[key]
        if not isinstance(value, int | float):
            raise TypeError(f"{self.path}: {key} must be numeric")
        return float(value)

    def batch_bpb(self, split: str) -> tuple[float, ...]:
        values = self.mapping(split)["batch_bits_per_byte"]
        if not isinstance(values, list):
            raise TypeError(f"{self.path}: malformed {split} batch bpb")
        numbers: list[float] = []
        for value in cast(Sequence[object], values):
            if not isinstance(value, int | float):
                raise TypeError(f"{self.path}: malformed {split} batch bpb")
            numbers.append(float(value))
        return tuple(numbers)


def two_sided_sign_p_value(wins: int, losses: int) -> float:
    observations = wins + losses
    if observations == 0:
        return 1.0
    tail = min(wins, losses)
    probability = sum(math.comb(observations, k) for k in range(tail + 1))
    return min(1.0, 2.0 * probability / (2**observations))


def paired_split(control: RunView, treatment: RunView, split: str) -> dict[str, object]:
    control_batches = control.batch_bpb(split)
    treatment_batches = treatment.batch_bpb(split)
    if len(control_batches) != len(treatment_batches):
        raise ValueError(f"{split} batch counts differ")
    differences = tuple(
        left - right
        for left, right in zip(control_batches, treatment_batches, strict=True)
    )
    ordered = sorted(differences)
    middle = len(ordered) // 2
    median = (
        ordered[middle]
        if len(ordered) % 2
        else (ordered[middle - 1] + ordered[middle]) / 2.0
    )
    wins = sum(value > EQUALITY_BAND_BPB for value in differences)
    losses = sum(value < -EQUALITY_BAND_BPB for value in differences)
    ties = len(differences) - wins - losses
    return {
        "meaning": "positive means treatment uses fewer bits per byte",
        "control_minus_treatment_mean_bpb": sum(differences) / len(differences),
        "median_bpb": median,
        "minimum_bpb": min(differences),
        "maximum_bpb": max(differences),
        "wins": wins,
        "ties_within_one_basis_point": ties,
        "losses": losses,
        "batch_conditional_sign_test_p": two_sided_sign_p_value(wins, losses),
        "inference_limit": (
            "batches share one trained root; this does not measure training-root "
            "or corpus-split variability"
        ),
        "batch_differences_bpb": differences,
    }


def analyze(control: RunView, treatment: RunView) -> dict[str, object]:
    control_seeds = control.mapping("seeds")
    treatment_seeds = treatment.mapping("seeds")
    seed_matches = {
        name: control_seeds[name] == treatment_seeds[name] for name in PAIRED_SEED_NAMES
    }
    return {
        "control": str(control.path),
        "treatment": str(treatment.path),
        "control_embedding": control.payload["token_embedding"],
        "treatment_embedding": treatment.payload["token_embedding"],
        "paired_seed_matches": seed_matches,
        "all_required_seeds_match": all(seed_matches.values()),
        "control_parameters": int(control.number("parameters")),
        "treatment_parameters": int(treatment.number("parameters")),
        "parameter_counts_match": control.number("parameters")
        == treatment.number("parameters"),
        "equality_band_bpb": EQUALITY_BAND_BPB,
        "validation": paired_split(control, treatment, "validation"),
        "test": paired_split(control, treatment, "test"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    _ = parser.add_argument("control", type=Path)
    _ = parser.add_argument("treatment", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    control = cast(Path, args.control)
    treatment = cast(Path, args.treatment)
    print(json.dumps(analyze(RunView.load(control), RunView.load(treatment)), indent=2))


if __name__ == "__main__":
    main()
