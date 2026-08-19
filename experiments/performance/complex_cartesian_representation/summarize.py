#!/usr/bin/env python3
"""Summarize a Cartesian phase-block benchmark result across fresh roots.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import cast


def _distribution(values: list[float]) -> dict[str, float]:
    if not values:
        raise ValueError("cannot summarize an empty distribution")
    return {
        "minimum": min(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "maximum": max(values),
        "population_standard_deviation": statistics.pstdev(values),
    }


def _number(value: object) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise TypeError("summary metric must be numeric")
    return float(value)


def summarize(payload: object) -> dict[str, object]:
    if not isinstance(payload, dict):
        raise TypeError("result must be a JSON object")
    record = cast(dict[str, object], payload)
    if record.get("format") != "complex_cartesian_phase_block_result.v4":
        raise ValueError("unsupported phase-block result format")
    comparisons = cast(list[dict[str, object]], record["comparisons"])
    results = cast(list[dict[str, object]], record["results"])
    ratios: defaultdict[str, list[float]] = defaultdict(list)
    rates: defaultdict[tuple[str, str], list[float]] = defaultdict(list)
    tflops: defaultdict[tuple[str, str], list[float]] = defaultdict(list)
    for comparison in comparisons:
        mode = cast(str, comparison["mode"])
        ratios[mode].append(
            _number(comparison["native_over_split_real_throughput_ratio"])
        )
        rates[(mode, "split_real_linear")].append(
            _number(comparison["split_real_updates_per_second"])
        )
        rates[(mode, "native_complex_linear")].append(
            _number(comparison["native_complex_updates_per_second"])
        )
    for result in results:
        key = cast(str, result["mode"]), cast(str, result["backend"])
        aggregate = cast(dict[str, object], result["aggregate"])
        tflops[key].append(
            _number(aggregate["effective_linear_projection_tflops_per_second"])
        )
    modes = sorted(ratios)
    return {
        "format": record["format"],
        "comparison_count": len(comparisons),
        "measured_treatment_count": len(results),
        "by_mode": {
            mode: {
                "native_over_split_real_throughput_ratio": _distribution(ratios[mode]),
                "split_real_updates_per_second": _distribution(
                    rates[(mode, "split_real_linear")]
                ),
                "native_complex_updates_per_second": _distribution(
                    rates[(mode, "native_complex_linear")]
                ),
                "split_real_effective_projection_tflops": _distribution(
                    tflops[(mode, "split_real_linear")]
                ),
                "native_complex_effective_projection_tflops": _distribution(
                    tflops[(mode, "native_complex_linear")]
                ),
            }
            for mode in modes
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    payload = json.loads(cast(Path, args.result).read_text(encoding="utf-8"))
    print(json.dumps(summarize(payload), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
