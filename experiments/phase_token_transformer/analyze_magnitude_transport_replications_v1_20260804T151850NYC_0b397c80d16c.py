# pyright: strict

"""Analyze paired magnitude-transport replications without pseudo-replication.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, cast
from zoneinfo import ZoneInfo

AUTHOR = "Carter Schonwald"
ARTIFACT_VERSION = 1
type Split = Literal["train", "validation", "test"]
SPLITS: tuple[Split, ...] = ("train", "validation", "test")


def as_mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{context} must be a JSON object")
    return cast(dict[str, object], value)


def as_sequence(value: object, context: str) -> Sequence[object]:
    if not isinstance(value, list):
        raise TypeError(f"{context} must be a JSON array")
    return cast(list[object], value)


def as_string(value: object, context: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{context} must be a string")
    return value


def as_float(value: object, context: str) -> float:
    if not isinstance(value, (int, float)):
        raise TypeError(f"{context} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{context} must be finite")
    return result


def as_int(value: object, context: str) -> int:
    if not isinstance(value, int):
        raise TypeError(f"{context} must be an integer")
    return value


@dataclass(frozen=True)
class SplitPair:
    zero_bits_per_byte: float
    observed_bits_per_byte: float
    paired_batch_differences: tuple[float, ...]

    @property
    def difference(self) -> float:
        return self.observed_bits_per_byte - self.zero_bits_per_byte

    def payload(self) -> dict[str, object]:
        relative = self.difference / self.zero_bits_per_byte
        return {
            "zero_bits_per_byte": self.zero_bits_per_byte,
            "observed_bits_per_byte": self.observed_bits_per_byte,
            "observed_minus_zero_bits_per_byte": self.difference,
            "observed_minus_zero_basis_points": 10_000.0 * relative,
            "paired_batch_differences": self.paired_batch_differences,
        }


@dataclass(frozen=True)
class RootPair:
    source: Path
    root: str
    parameters: int
    splits: Mapping[Split, SplitPair]

    def payload(self) -> dict[str, object]:
        return {
            "source": str(self.source),
            "root": self.root,
            "parameters": self.parameters,
            "splits": {split: self.splits[split].payload() for split in SPLITS},
        }


def parse_evaluation(value: object, context: str) -> tuple[float, tuple[float, ...]]:
    evaluation = as_mapping(value, context)
    aggregate = as_float(evaluation.get("bits_per_byte"), f"{context}.bits_per_byte")
    batches = tuple(
        as_float(item, f"{context}.batch_bits_per_byte")
        for item in as_sequence(
            evaluation.get("batch_bits_per_byte"),
            f"{context}.batch_bits_per_byte",
        )
    )
    if not batches:
        raise ValueError(f"{context} has no batch losses")
    if abs(statistics.mean(batches) - aggregate) > 1e-6:
        raise ValueError(f"{context} aggregate does not match its batch losses")
    return aggregate, batches


def load_pair(path: Path) -> tuple[RootPair, str]:
    raw = cast(object, json.loads(path.read_text(encoding="utf-8")))
    document = as_mapping(raw, str(path))
    root = as_string(document.get("experiment_root"), "experiment_root")
    source_sha3 = as_string(document.get("source_sha3_256"), "source_sha3_256")
    results = as_sequence(document.get("results"), "results")
    by_transport: dict[str, Mapping[str, object]] = {}
    for index, value in enumerate(results):
        result = as_mapping(value, f"results[{index}]")
        transport = as_mapping(result.get("block_transport"), "block_transport")
        kind = as_string(transport.get("kind"), "block_transport.kind")
        if kind in by_transport:
            raise ValueError(f"duplicate transport {kind} in {path}")
        by_transport[kind] = result
    if set(by_transport) != {"zero_signal", "observed"}:
        raise ValueError(f"{path} does not contain exactly the paired transports")
    zero = by_transport["zero_signal"]
    observed = by_transport["observed"]
    zero_parameters = as_int(zero.get("parameters"), "zero.parameters")
    observed_parameters = as_int(observed.get("parameters"), "observed.parameters")
    if zero_parameters != observed_parameters:
        raise ValueError(f"parameter mismatch in {path}")
    if zero.get("initial_validation") != observed.get("initial_validation"):
        raise ValueError(f"initial evaluation mismatch in {path}")
    splits: dict[Split, SplitPair] = {}
    for split in SPLITS:
        zero_aggregate, zero_batches = parse_evaluation(
            zero.get(split), f"zero.{split}"
        )
        observed_aggregate, observed_batches = parse_evaluation(
            observed.get(split), f"observed.{split}"
        )
        if len(zero_batches) != len(observed_batches):
            raise ValueError(f"paired batch count mismatch for {path} {split}")
        splits[split] = SplitPair(
            zero_aggregate,
            observed_aggregate,
            tuple(
                observed_value - zero_value
                for zero_value, observed_value in zip(
                    zero_batches, observed_batches, strict=True
                )
            ),
        )
    return RootPair(path, root, zero_parameters, splits), source_sha3


def percentile(sorted_values: Sequence[float], probability: float) -> float:
    if not 0.0 <= probability <= 1.0:
        raise ValueError(probability)
    position = probability * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def exact_sign_flip_p_value(differences: Sequence[float]) -> float:
    observed = abs(statistics.mean(differences))
    exceedances = 0
    total = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(differences)):
        permuted = abs(
            statistics.mean(
                sign * difference
                for sign, difference in zip(signs, differences, strict=True)
            )
        )
        exceedances += permuted >= observed - 1e-12
        total += 1
    return exceedances / total


def bootstrap_mean_interval(differences: Sequence[float]) -> tuple[float, float]:
    means = sorted(
        statistics.mean(differences[index] for index in indices)
        for indices in itertools.product(
            range(len(differences)), repeat=len(differences)
        )
    )
    return percentile(means, 0.025), percentile(means, 0.975)


def summarize(split: Split, pairs: Sequence[RootPair]) -> dict[str, object]:
    zero = tuple(pair.splits[split].zero_bits_per_byte for pair in pairs)
    observed = tuple(pair.splits[split].observed_bits_per_byte for pair in pairs)
    differences = tuple(pair.splits[split].difference for pair in pairs)
    lower, upper = bootstrap_mean_interval(differences)
    return {
        "roots": len(pairs),
        "mean_zero_bits_per_byte": statistics.mean(zero),
        "mean_observed_bits_per_byte": statistics.mean(observed),
        "mean_observed_minus_zero_bits_per_byte": statistics.mean(differences),
        "median_observed_minus_zero_bits_per_byte": statistics.median(differences),
        "sample_standard_deviation_of_root_differences": statistics.stdev(differences),
        "empirical_bootstrap_95_percent_mean_interval": (lower, upper),
        "exact_two_sided_sign_flip_p_value": exact_sign_flip_p_value(differences),
        "roots_observed_better": sum(value < 0.0 for value in differences),
        "roots_observed_worse": sum(value > 0.0 for value in differences),
        "root_differences": differences,
    }


def stamped_json(out_dir: Path, payload: Mapping[str, object]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    enriched: dict[str, object] = {"author": AUTHOR, **payload}
    data = (json.dumps(enriched, indent=2, sort_keys=True) + "\n").encode("utf-8")
    digest = hashlib.sha3_256(data).hexdigest()[:12]
    stamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M%SNYC")
    path = out_dir / (
        f"magnitude_transport_replication_analysis_v{ARTIFACT_VERSION}_"
        f"{stamp}_{digest}.json"
    )
    path.write_bytes(data)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument(
        "--out", type=Path, default=Path("results/phase_token_transformer")
    )
    args = parser.parse_args()
    inputs = cast(list[Path], args.inputs)
    pairs: list[RootPair] = []
    source_hashes: set[str] = set()
    roots: set[str] = set()
    for input_path in inputs:
        pair, source_hash = load_pair(input_path)
        if pair.root in roots:
            raise ValueError(f"duplicate root {pair.root}")
        roots.add(pair.root)
        source_hashes.add(source_hash)
        pairs.append(pair)
    if len(pairs) < 2:
        raise ValueError("paired analysis requires at least two independent roots")
    if len(source_hashes) != 1:
        raise ValueError("replications do not share one source hash")
    payload: dict[str, object] = {
        "analysis_source_sha3_256": hashlib.sha3_256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "source_sha3_256": next(iter(source_hashes)),
        "input_files": tuple(str(path) for path in inputs),
        "root_pairs": tuple(pair.payload() for pair in pairs),
        "summaries": {split: summarize(split, pairs) for split in SPLITS},
        "inference_unit": "independent paired experiment root",
        "nested_evaluation_batches_are_not_independent_roots": True,
    }
    path = stamped_json(cast(Path, args.out), payload)
    print(path)


if __name__ == "__main__":
    main()
