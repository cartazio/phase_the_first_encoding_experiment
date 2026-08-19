# pyright: strict

"""Verify and summarize one matched complex depth-panel execution.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from datetime import datetime
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo


def _mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be an object")
    candidate = cast(dict[object, object], value)
    if not all(isinstance(key, str) for key in candidate):
        raise TypeError(f"{label} must have string keys")
    return cast(dict[str, object], candidate)


def _sequence(value: object, label: str) -> list[object]:
    if not isinstance(value, list):
        raise TypeError(f"{label} must be an array")
    return cast(list[object], value)


def _string(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string")
    return value


def _integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    return value


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be numeric")
    return float(value)


def _verified_json(path: Path, schema: str) -> tuple[dict[str, object], str]:
    encoded = path.read_bytes()
    digest = hashlib.sha3_256(encoded).hexdigest()
    if path.stem.rsplit("_", maxsplit=1)[-1] != digest[:12]:
        raise ValueError(f"filename hash mismatch: {path}")
    payload = _mapping(json.loads(encoded), str(path))
    if payload.get("schema") != schema:
        raise ValueError(f"unexpected schema in {path}")
    return payload, digest


def _root_key(payload: dict[str, object]) -> tuple[str, str]:
    roots = _mapping(payload.get("roots"), "roots")
    return (
        _string(roots.get("initialization"), "roots.initialization"),
        _string(roots.get("training_batches"), "roots.training_batches"),
    )


def _arm_summary(arm: dict[str, object], depth: int) -> dict[str, object]:
    rows = [_mapping(row, "rows[]") for row in _sequence(arm.get("rows"), "rows")]
    if not rows:
        raise ValueError("arm rows must not be empty")
    tail = rows[-64:]
    layers: list[dict[str, object]] = []
    for layer in range(depth):
        boundaries: dict[str, object] = {}
        for boundary in ("input", "post_attention", "post_mlp"):
            prefix = f"layer_{layer}_{boundary}"
            boundaries[boundary] = {
                "first_log_scale_mean": _number(
                    rows[0].get(f"{prefix}_log_scale_mean"), f"{prefix}.first mean"
                ),
                "final_log_scale_min": _number(
                    rows[-1].get(f"{prefix}_log_scale_min"), f"{prefix}.final min"
                ),
                "final_log_scale_mean": _number(
                    rows[-1].get(f"{prefix}_log_scale_mean"), f"{prefix}.final mean"
                ),
                "final_log_scale_max": _number(
                    rows[-1].get(f"{prefix}_log_scale_max"), f"{prefix}.final max"
                ),
                "maximum_invalid_count": max(
                    _integer(
                        row.get(f"{prefix}_invalid_count"), f"{prefix}.invalid count"
                    )
                    for row in rows
                ),
            }
        layers.append(
            {
                "layer": layer,
                "median_parameter_gradient_norm_last_64_updates": statistics.median(
                    _number(
                        row.get(f"layer_{layer}_parameter_gradient_norm"),
                        f"layer_{layer}.gradient norm",
                    )
                    for row in tail
                ),
                "boundaries": boundaries,
            }
        )
    return {
        "mode": _string(arm.get("mode"), "arm.mode"),
        "first_loss": _number(rows[0].get("loss"), "first loss"),
        "final_loss": _number(rows[-1].get("loss"), "final loss"),
        "mean_seconds": _number(arm.get("mean_seconds"), "mean seconds"),
        "median_embedding_gradient_norm_last_64_updates": statistics.median(
            _number(row.get("embedding_gradient_norm"), "embedding gradient")
            for row in tail
        ),
        "median_readout_gradient_norm_last_64_updates": statistics.median(
            _number(row.get("readout_gradient_norm"), "readout gradient")
            for row in tail
        ),
        "maximum_recorded_sigmoid_saturation_fraction": max(
            _number(row.get(metric), metric)
            for row in rows
            for metric in (
                "attention_below_1e-4_fraction",
                "attention_above_1_minus_1e-4_fraction",
                "gate_below_1e-4_fraction",
                "gate_above_1_minus_1e-4_fraction",
            )
        ),
        "layers": layers,
    }


def _arm(cell: dict[str, object], mode: str) -> dict[str, object]:
    for arm in _sequence(cell.get("arms"), "cell.arms"):
        candidate = _mapping(arm, "arm")
        if candidate.get("mode") == mode:
            return candidate
    raise ValueError(f"cell lacks {mode} arm")


def _layer(arm: dict[str, object], layer: int) -> dict[str, object]:
    layers = _sequence(arm.get("layers"), "arm.layers")
    return _mapping(layers[layer], f"arm.layers[{layer}]")


def _boundary_mean(arm: dict[str, object], layer: int, boundary: str) -> float:
    boundaries = _mapping(_layer(arm, layer).get("boundaries"), "boundaries")
    values = _mapping(boundaries.get(boundary), f"boundaries.{boundary}")
    return _number(values.get("final_log_scale_mean"), "final log scale mean")


def summarize(panel_start_path: Path, result_dir: Path) -> dict[str, object]:
    panel, panel_digest = _verified_json(
        panel_start_path, "log_scaled_complex_depth_panel_start.v1"
    )
    commit = _string(panel.get("git_commit"), "panel.git_commit")
    updates = _integer(panel.get("updates"), "panel.updates")
    depths = [
        _integer(value, "panel.depth")
        for value in _sequence(panel.get("depths"), "panel.depths")
    ]
    root_records = [
        _mapping(value, "panel.replicate_roots[]")
        for value in _sequence(panel.get("replicate_roots"), "panel.replicate_roots")
    ]
    root_keys = [_root_key({"roots": record}) for record in root_records]
    expected = {
        (initialization, batches, depth): replicate
        for replicate, (initialization, batches) in enumerate(root_keys)
        for depth in depths
    }

    cells: dict[tuple[str, str, int], dict[str, object]] = {}
    referenced_starts: set[Path] = set()
    for path in sorted(result_dir.glob("log_scaled_complex_training_result_v3_*.json")):
        result, digest = _verified_json(path, "log_scaled_complex_training.v3")
        if result.get("git_commit") != commit:
            continue
        config = _mapping(result.get("config"), "result.config")
        if _integer(config.get("updates"), "config.updates") != updates:
            continue
        depth = _integer(config.get("depth"), "config.depth")
        initialization, batches = _root_key(result)
        key = (initialization, batches, depth)
        if key not in expected:
            continue
        if key in cells:
            raise ValueError(f"duplicate completed cell: {key}")
        start_link = _mapping(result.get("start_record"), "result.start_record")
        recorded_start_path = Path(_string(start_link.get("path"), "start_record.path"))
        archived_start_path = result_dir / recorded_start_path.name
        start_path = (
            archived_start_path if archived_start_path.exists() else recorded_start_path
        )
        start, start_digest = _verified_json(
            start_path, "log_scaled_complex_training_start.v3"
        )
        if start_digest != _string(start_link.get("sha3_256"), "start_record.sha3_256"):
            raise ValueError(f"result start digest mismatch: {path}")
        if start.get("git_commit") != commit or _root_key(start) != (
            initialization,
            batches,
        ):
            raise ValueError(f"result/start identity mismatch: {path}")
        referenced_starts.add(start_path.resolve())
        arm_summaries = [
            _arm_summary(_mapping(arm, "result.arms[]"), depth)
            for arm in _sequence(result.get("arms"), "result.arms")
        ]
        if {_string(arm.get("mode"), "arm.mode") for arm in arm_summaries} != {
            "unit",
            "log_scaled",
        }:
            raise ValueError(f"cell does not contain both matched arms: {path}")
        unit = next(arm for arm in arm_summaries if arm["mode"] == "unit")
        log_scaled = next(arm for arm in arm_summaries if arm["mode"] == "log_scaled")
        cells[key] = {
            "replicate": expected[key],
            "depth": depth,
            "path": str(path),
            "sha3_256": digest,
            "start_path": str(start_path),
            "arms": arm_summaries,
            "log_scaled_over_unit_mean_seconds": _number(
                log_scaled.get("mean_seconds"), "log seconds"
            )
            / _number(unit.get("mean_seconds"), "unit seconds"),
        }
    missing = set(expected) - set(cells)
    if missing:
        raise ValueError(f"missing depth-panel cells: {sorted(missing)}")

    interrupted_starts: list[dict[str, str]] = []
    for path in sorted(result_dir.glob("log_scaled_complex_training_start_v3_*.json")):
        start, digest = _verified_json(path, "log_scaled_complex_training_start.v3")
        if start.get("git_commit") != commit:
            continue
        config = _mapping(start.get("config"), "start.config")
        key = (*_root_key(start), _integer(config.get("depth"), "start depth"))
        if key in expected and path.resolve() not in referenced_starts:
            interrupted_starts.append({"path": str(path), "sha3_256": digest})

    ordered_cells = sorted(
        cells.values(),
        key=lambda cell: (
            _integer(cell.get("replicate"), "cell.replicate"),
            _integer(cell.get("depth"), "cell.depth"),
        ),
    )
    aggregate_by_depth: list[dict[str, object]] = []
    for depth in depths:
        depth_cells = [cell for cell in ordered_cells if cell["depth"] == depth]
        unit_arms = [_arm(cell, "unit") for cell in depth_cells]
        log_arms = [_arm(cell, "log_scaled") for cell in depth_cells]
        aggregate_by_depth.append(
            {
                "depth": depth,
                "unit_first_loss_mean": statistics.fmean(
                    _number(arm.get("first_loss"), "unit first loss")
                    for arm in unit_arms
                ),
                "unit_final_loss_mean": statistics.fmean(
                    _number(arm.get("final_loss"), "unit final loss")
                    for arm in unit_arms
                ),
                "unit_first_minus_final_loss_mean": statistics.fmean(
                    _number(arm.get("first_loss"), "unit first loss")
                    - _number(arm.get("final_loss"), "unit final loss")
                    for arm in unit_arms
                ),
                "log_scaled_first_loss_mean": statistics.fmean(
                    _number(arm.get("first_loss"), "log first loss") for arm in log_arms
                ),
                "log_scaled_final_loss_mean": statistics.fmean(
                    _number(arm.get("final_loss"), "log final loss") for arm in log_arms
                ),
                "log_scaled_first_minus_final_loss_mean": statistics.fmean(
                    _number(arm.get("first_loss"), "log first loss")
                    - _number(arm.get("final_loss"), "log final loss")
                    for arm in log_arms
                ),
                "log_scaled_minus_unit_final_loss_mean": statistics.fmean(
                    _number(log_arm.get("final_loss"), "log final loss")
                    - _number(unit_arm.get("final_loss"), "unit final loss")
                    for unit_arm, log_arm in zip(unit_arms, log_arms, strict=True)
                ),
                "log_scaled_over_unit_mean_seconds_mean": statistics.fmean(
                    _number(cell.get("log_scaled_over_unit_mean_seconds"), "time ratio")
                    for cell in depth_cells
                ),
                "maximum_invalid_count": max(
                    _integer(
                        _mapping(
                            _mapping(
                                _layer(arm, layer).get("boundaries"), "boundaries"
                            ).get(boundary),
                            "boundary",
                        ).get("maximum_invalid_count"),
                        "invalid count",
                    )
                    for arm in unit_arms + log_arms
                    for layer in range(depth)
                    for boundary in ("input", "post_attention", "post_mlp")
                ),
                "unit_maximum_recorded_sigmoid_saturation_fraction": max(
                    _number(
                        arm.get("maximum_recorded_sigmoid_saturation_fraction"),
                        "unit saturation",
                    )
                    for arm in unit_arms
                ),
                "log_scaled_maximum_recorded_sigmoid_saturation_fraction": max(
                    _number(
                        arm.get("maximum_recorded_sigmoid_saturation_fraction"),
                        "log saturation",
                    )
                    for arm in log_arms
                ),
                "unit_embedding_gradient_norm_median_last_64_mean": statistics.fmean(
                    _number(
                        arm.get("median_embedding_gradient_norm_last_64_updates"),
                        "unit embedding gradient",
                    )
                    for arm in unit_arms
                ),
                "log_scaled_embedding_gradient_norm_median_last_64_mean": statistics.fmean(
                    _number(
                        arm.get("median_embedding_gradient_norm_last_64_updates"),
                        "log embedding gradient",
                    )
                    for arm in log_arms
                ),
                "unit_readout_gradient_norm_median_last_64_mean": statistics.fmean(
                    _number(
                        arm.get("median_readout_gradient_norm_last_64_updates"),
                        "unit readout gradient",
                    )
                    for arm in unit_arms
                ),
                "log_scaled_readout_gradient_norm_median_last_64_mean": statistics.fmean(
                    _number(
                        arm.get("median_readout_gradient_norm_last_64_updates"),
                        "log readout gradient",
                    )
                    for arm in log_arms
                ),
                "layers": [
                    {
                        "layer": layer,
                        "log_scaled_final_log_scale_mean": {
                            boundary: statistics.fmean(
                                _boundary_mean(arm, layer, boundary) for arm in log_arms
                            )
                            for boundary in ("input", "post_attention", "post_mlp")
                        },
                        "unit_parameter_gradient_norm_median_last_64_mean": statistics.fmean(
                            _number(
                                _layer(arm, layer).get(
                                    "median_parameter_gradient_norm_last_64_updates"
                                ),
                                "unit layer gradient",
                            )
                            for arm in unit_arms
                        ),
                        "log_scaled_parameter_gradient_norm_median_last_64_mean": statistics.fmean(
                            _number(
                                _layer(arm, layer).get(
                                    "median_parameter_gradient_norm_last_64_updates"
                                ),
                                "log layer gradient",
                            )
                            for arm in log_arms
                        ),
                        "log_scaled_over_unit_parameter_gradient_norm_median_last_64_mean_of_ratios": statistics.fmean(
                            _number(
                                _layer(log_arm, layer).get(
                                    "median_parameter_gradient_norm_last_64_updates"
                                ),
                                "log layer gradient",
                            )
                            / _number(
                                _layer(unit_arm, layer).get(
                                    "median_parameter_gradient_norm_last_64_updates"
                                ),
                                "unit layer gradient",
                            )
                            for unit_arm, log_arm in zip(
                                unit_arms, log_arms, strict=True
                            )
                        ),
                    }
                    for layer in range(depth)
                ],
            }
        )
    return {
        "schema": "log_scaled_complex_depth_panel_summary.v1",
        "author": "Carter Schonwald",
        "generated_at": datetime.now(ZoneInfo("America/New_York")).isoformat(),
        "git_commit": commit,
        "panel_start": {"path": str(panel_start_path), "sha3_256": panel_digest},
        "expected_cell_count": len(expected),
        "completed_cell_count": len(cells),
        "interrupted_starts": interrupted_starts,
        "cells": ordered_cells,
        "aggregate_by_depth": aggregate_by_depth,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel_start", type=Path)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = summarize(cast(Path, args.panel_start), cast(Path, args.result_dir))
    encoded = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    digest = hashlib.sha3_256(encoded).hexdigest()[:12]
    timestamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M%SNYC")
    out_dir = cast(Path, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = (
        out_dir / f"log_scaled_complex_depth_panel_summary_v1_{timestamp}_{digest}.json"
    )
    path.write_bytes(encoded)
    print(path)


if __name__ == "__main__":
    main()
