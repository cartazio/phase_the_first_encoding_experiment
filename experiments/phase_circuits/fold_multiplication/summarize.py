#!/usr/bin/env python3
"""Print the first multiplication divergence for every frozen argument bank.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import cast


def object_mapping(value: object, *, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be an object")
    return cast(dict[str, object], value)


def width_measurements(model: dict[str, object]) -> dict[int, dict[str, object]]:
    measurements: dict[int, dict[str, object]] = {}
    for panel_name in ("exhaustive_widths", "sampled_widths"):
        panel = object_mapping(model.get(panel_name), label=panel_name)
        for width_text, measurement in panel.items():
            measurements[int(width_text)] = object_mapping(
                measurement,
                label=f"{panel_name}.{width_text}",
            )
    return measurements


def first_nonzero(values: object) -> int | None:
    if not isinstance(values, list):
        raise TypeError("bit mismatch counts must be a list")
    counts = cast(list[object], values)
    return next(
        (
            index
            for index, count in enumerate(counts)
            if isinstance(count, int) and count > 0
        ),
        None,
    )


def summarize(path: Path) -> list[tuple[object, ...]]:
    result = object_mapping(
        cast(object, json.loads(path.read_text(encoding="utf-8"))),
        label="result",
    )
    roots = object_mapping(result.get("seed_roots"), label="seed_roots")
    root = roots.get("multiplication_evaluation")
    evaluation = object_mapping(result.get("evaluation"), label="evaluation")
    rows: list[tuple[object, ...]] = []
    for source_label, source_value in evaluation.items():
        source = object_mapping(source_value, label=f"evaluation.{source_label}")
        for model_name, model_value in source.items():
            model = object_mapping(model_value, label=f"{source_label}.{model_name}")
            measurements = width_measurements(model)
            wrong_widths = [
                width
                for width, measurement in sorted(measurements.items())
                if measurement.get("mismatched_products") != 0
            ]
            first_width = wrong_widths[0] if wrong_widths else None
            first_measurement = (
                measurements[first_width] if first_width is not None else None
            )
            width_15 = measurements[15]
            rows.append(
                (
                    path.name,
                    root,
                    source_label,
                    model_name,
                    model.get("all_products_exact"),
                    first_width,
                    (
                        first_measurement.get("mismatched_products")
                        if first_measurement is not None
                        else None
                    ),
                    (
                        first_measurement.get("first_divergent_outer_step")
                        if first_measurement is not None
                        else None
                    ),
                    (
                        first_nonzero(
                            first_measurement.get("mismatches_by_product_bit")
                        )
                        if first_measurement is not None
                        else None
                    ),
                    width_15.get("mismatched_products"),
                    width_15.get("maximum_absolute_integer_error"),
                )
            )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            "result",
            "evaluation_root",
            "source",
            "model",
            "all_exact",
            "first_bad_width",
            "first_bad_products",
            "first_bad_outer_step",
            "first_bad_product_bit",
            "width_15_bad_products",
            "width_15_max_abs_error",
        )
    )
    for path in cast(list[Path], args.results):
        writer.writerows(summarize(path))


if __name__ == "__main__":
    main()
