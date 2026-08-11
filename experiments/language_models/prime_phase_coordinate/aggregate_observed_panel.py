#!/usr/bin/env python3
"""Aggregate the observed-versus-live-cosine matched screen panel.

Reads per-seed JSONL journals written by ``compact_phase_qwen_screen.py`` and
emits one summary JSON whose statistics mirror the earlier three-seed
aggregate: per-metric values across seeds with mean, minimum, maximum, and
sample standard deviation. The new axis is the compact optimizer treatment.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any


def load_results(path: Path) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            if record.get("kind") == "result":
                results[record["variant"]] = record
    return results


def statistics_block(values: list[float]) -> dict[str, object]:
    return {
        "values": values,
        "mean": statistics.fmean(values),
        "minimum": min(values),
        "maximum": max(values),
        "sample_stddev": (
            statistics.stdev(values) if len(values) > 1 else math.nan
        ),
    }


def grid_delta(record: dict[str, Any], bits: int) -> float:
    for row in record["phase_grid"]:
        if row["bits"] == bits:
            return float(row["delta_bpb"])
    raise KeyError(f"phase grid ladder is missing {bits} bits")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-directory", type=Path, required=True)
    parser.add_argument("--seed", type=int, action="append", required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    seeds: list[int] = arguments.seed
    per_seed: dict[int, dict[str, dict[str, Any]]] = {}
    source_files: list[str] = []
    for seed in seeds:
        observed_path = (
            arguments.results_directory
            / f"panel_observed_seed{seed}_step{arguments.steps}.jsonl"
        )
        live_path = (
            arguments.results_directory
            / f"panel_livecosine_compactonly_seed{seed}_step{arguments.steps}.jsonl"
        )
        observed = load_results(observed_path)
        live = load_results(live_path)
        source_files.extend([str(observed_path), str(live_path)])
        per_seed[seed] = {
            "qwen_real": observed["qwen_micro_matched"],
            "qwen_compact_observed": observed["qwen_micro_compact"],
            "phase_real": observed["phase_realqk_euclidean"],
            "phase_compact_observed": observed["phase_realqk_compact"],
            "qwen_compact_live_cosine": live["qwen_micro_compact"],
            "phase_compact_live_cosine": live["phase_realqk_compact"],
        }

    metrics: dict[str, dict[str, object]] = {}
    arm_names = list(next(iter(per_seed.values())).keys())
    for arm in arm_names:
        metrics[arm] = statistics_block(
            [float(per_seed[seed][arm]["validation_bpb"]) for seed in seeds]
        )
    derived: dict[str, list[float]] = {
        "qwen_compact_tax_observed": [
            float(per_seed[seed]["qwen_compact_observed"]["validation_bpb"])
            - float(per_seed[seed]["qwen_real"]["validation_bpb"])
            for seed in seeds
        ],
        "qwen_compact_tax_live_cosine": [
            float(per_seed[seed]["qwen_compact_live_cosine"]["validation_bpb"])
            - float(per_seed[seed]["qwen_real"]["validation_bpb"])
            for seed in seeds
        ],
        "phase_compact_tax_observed": [
            float(per_seed[seed]["phase_compact_observed"]["validation_bpb"])
            - float(per_seed[seed]["phase_real"]["validation_bpb"])
            for seed in seeds
        ],
        "phase_compact_tax_live_cosine": [
            float(per_seed[seed]["phase_compact_live_cosine"]["validation_bpb"])
            - float(per_seed[seed]["phase_real"]["validation_bpb"])
            for seed in seeds
        ],
        "observed_minus_live_cosine_qwen_compact": [
            float(per_seed[seed]["qwen_compact_observed"]["validation_bpb"])
            - float(per_seed[seed]["qwen_compact_live_cosine"]["validation_bpb"])
            for seed in seeds
        ],
        "observed_minus_live_cosine_phase_compact": [
            float(per_seed[seed]["phase_compact_observed"]["validation_bpb"])
            - float(per_seed[seed]["phase_compact_live_cosine"]["validation_bpb"])
            for seed in seeds
        ],
        "state_tax_observed": [
            float(per_seed[seed]["phase_compact_observed"]["validation_bpb"])
            - float(per_seed[seed]["qwen_compact_observed"]["validation_bpb"])
            for seed in seeds
        ],
    }
    for name, values in derived.items():
        metrics[name] = statistics_block(values)
    for arm in (
        "qwen_compact_observed",
        "phase_compact_observed",
        "qwen_compact_live_cosine",
        "phase_compact_live_cosine",
    ):
        for bits in (4, 6, 8, 10, 12):
            metrics[f"{arm}_grid_{bits}_delta"] = statistics_block(
                [grid_delta(per_seed[seed][arm], bits) for seed in seeds]
            )
    for arm in ("qwen_compact_observed", "phase_compact_observed"):
        metrics[f"{arm}_hard_stop_fraction"] = statistics_block(
            [
                float(
                    per_seed[seed][arm]["observed_optimizer"]["hard_stop_fraction"]
                )
                for seed in seeds
            ]
        )

    summary = {
        "kind": "observed_treatment_panel_summary",
        "interpretation_scope": (
            "Tiny matched byte-LM screen; same protocol as the earlier "
            "three-seed aggregate. New axis: compact-arm optimizer treatment "
            "(emitted-coefficient observed AdamW versus live mean-cosine "
            "angle AdamW). Short horizon; rejects catastrophes, does not "
            "rank asymptotically."
        ),
        "seeds": seeds,
        "steps": arguments.steps,
        "source_files": source_files,
        "metrics": {name: metrics[name] for name in sorted(metrics)},
    }
    arguments.output.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({name: metrics[name]["mean"] for name in sorted(metrics)},
                     indent=1))


if __name__ == "__main__":
    main()
