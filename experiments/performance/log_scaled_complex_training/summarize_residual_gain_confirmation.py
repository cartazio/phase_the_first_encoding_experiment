# pyright: strict

"""Verify and summarize the frozen residual-gain confirmation.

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


def _roots(payload: dict[str, object]) -> tuple[str, str]:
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
    maximum_invalid_count = 0
    for layer in range(depth):
        boundaries: dict[str, object] = {}
        for boundary in ("input", "post_attention", "post_mlp"):
            prefix = f"layer_{layer}_{boundary}"
            invalid = max(
                _integer(row.get(f"{prefix}_invalid_count"), f"{prefix}.invalid")
                for row in rows
            )
            maximum_invalid_count = max(maximum_invalid_count, invalid)
            boundaries[boundary] = {
                "final_log_scale_mean": _number(
                    rows[-1].get(f"{prefix}_log_scale_mean"), f"{prefix}.mean"
                ),
                "maximum_invalid_count": invalid,
            }
        layers.append(
            {
                "layer": layer,
                "median_parameter_gradient_norm_last_64_updates": statistics.median(
                    _number(
                        row.get(f"layer_{layer}_parameter_gradient_norm"),
                        f"layer_{layer}.gradient",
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
        "first_minus_final_loss": _number(rows[0].get("loss"), "first loss")
        - _number(rows[-1].get("loss"), "final loss"),
        "mean_seconds": _number(arm.get("mean_seconds"), "mean seconds"),
        "median_embedding_gradient_norm_last_64_updates": statistics.median(
            _number(row.get("embedding_gradient_norm"), "embedding gradient")
            for row in tail
        ),
        "median_readout_gradient_norm_last_64_updates": statistics.median(
            _number(row.get("readout_gradient_norm"), "readout gradient")
            for row in tail
        ),
        "maximum_invalid_count": maximum_invalid_count,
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
    return _mapping(
        _sequence(arm.get("layers"), "arm.layers")[layer], f"arm.layers[{layer}]"
    )


def _boundary_mean(arm: dict[str, object], layer: int, boundary: str) -> float:
    boundaries = _mapping(_layer(arm, layer).get("boundaries"), "boundaries")
    record = _mapping(boundaries.get(boundary), f"boundaries.{boundary}")
    return _number(record.get("final_log_scale_mean"), "final log scale mean")


def summarize(panel_start_path: Path, result_dir: Path) -> dict[str, object]:
    panel, panel_digest = _verified_json(
        panel_start_path, "log_scaled_complex_residual_gain_confirmation_start.v1"
    )
    commit = _string(panel.get("git_commit"), "panel.git_commit")
    treatment = _mapping(panel.get("treatment"), "panel.treatment")
    updates = _integer(treatment.get("updates"), "treatment.updates")
    depth = _integer(treatment.get("depth"), "treatment.depth")
    gain = _number(treatment.get("residual_gain"), "treatment.residual_gain")
    replicates = _integer(treatment.get("replicates"), "treatment.replicates")
    root_records = [
        _mapping(value, "panel.replicate_roots[]")
        for value in _sequence(panel.get("replicate_roots"), "panel.replicate_roots")
    ]
    root_keys = [
        (
            _string(record.get("initialization"), "root.initialization"),
            _string(record.get("training_batches"), "root.training_batches"),
        )
        for record in root_records
    ]
    if len(root_keys) != replicates:
        raise ValueError("replicate-root count disagrees with treatment")
    expected = {root_key: replicate for replicate, root_key in enumerate(root_keys)}

    calibration_link = _mapping(
        panel.get("calibration_panel_start"), "calibration_panel_start"
    )
    calibration_path = Path(_string(calibration_link.get("path"), "calibration path"))
    calibration_encoded = calibration_path.read_bytes()
    if hashlib.sha3_256(calibration_encoded).hexdigest() != _string(
        calibration_link.get("sha3_256"), "calibration sha3"
    ):
        raise ValueError("calibration panel-start digest mismatch")
    calibration = _mapping(json.loads(calibration_encoded), "calibration panel")
    calibration_values = {
        value
        for record in (
            _mapping(value, "calibration roots[]")
            for value in _sequence(
                calibration.get("replicate_roots"), "calibration replicate_roots"
            )
        )
        for value in (
            _string(record.get("initialization"), "calibration initialization"),
            _string(record.get("training_batches"), "calibration batches"),
        )
    }
    if {value for pair in root_keys for value in pair} & calibration_values:
        raise ValueError("confirmation reused a calibration named root")

    completion_paths = list(
        result_dir.glob(
            "log_scaled_complex_residual_gain_confirmation_completion_v1_*.json"
        )
    )
    if len(completion_paths) != 1:
        raise ValueError("expected exactly one panel completion")
    completion, completion_digest = _verified_json(
        completion_paths[0],
        "log_scaled_complex_residual_gain_confirmation_completion.v1",
    )
    if completion.get("git_commit") != commit:
        raise ValueError("completion commit mismatch")
    if (
        Path(_string(completion.get("panel_start_path"), "completion panel start")).name
        != panel_start_path.name
    ):
        raise ValueError("completion panel-start identity mismatch")

    cells: dict[tuple[str, str], dict[str, object]] = {}
    result_paths = sorted(
        result_dir.glob("log_scaled_complex_training_result_v4_*.json")
    )
    if len(result_paths) != len(expected):
        raise ValueError("result artifact count mismatch")
    for path in result_paths:
        result, digest = _verified_json(path, "log_scaled_complex_training.v4")
        if result.get("git_commit") != commit:
            continue
        config = _mapping(result.get("config"), "result.config")
        if (
            _integer(config.get("updates"), "config.updates") != updates
            or _integer(config.get("depth"), "config.depth") != depth
        ):
            continue
        result_gain = _number(config.get("residual_gain"), "config.residual_gain")
        if result_gain != gain:
            continue
        initialization, batches = _roots(result)
        key = (initialization, batches)
        if key not in expected:
            continue
        if key in cells:
            raise ValueError(f"duplicate completed cell: {key}")
        start_link = _mapping(result.get("start_record"), "result.start_record")
        recorded_start = Path(_string(start_link.get("path"), "start path"))
        archived_start = result_dir / recorded_start.name
        start_path = archived_start if archived_start.exists() else recorded_start
        start, start_digest = _verified_json(
            start_path, "log_scaled_complex_training_start.v4"
        )
        if start_digest != _string(start_link.get("sha3_256"), "start sha3"):
            raise ValueError("result/start digest mismatch")
        if start.get("git_commit") != commit or _roots(start) != (
            initialization,
            batches,
        ):
            raise ValueError("result/start identity mismatch")
        arm_summaries = [
            _arm_summary(_mapping(arm, "result.arms[]"), depth)
            for arm in _sequence(result.get("arms"), "result.arms")
        ]
        if {_string(arm.get("mode"), "arm.mode") for arm in arm_summaries} != {
            "unit",
            "log_scaled",
        }:
            raise ValueError("cell does not contain both arms")
        unit = next(arm for arm in arm_summaries if arm["mode"] == "unit")
        log_scaled = next(arm for arm in arm_summaries if arm["mode"] == "log_scaled")
        cells[key] = {
            "replicate": expected[key],
            "residual_gain": result_gain,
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
        raise ValueError(f"missing residual-gain cells: {sorted(missing)}")

    completion_results = _sequence(completion.get("results"), "completion.results")
    if len(completion_results) != len(expected):
        raise ValueError("completion result count mismatch")
    completed_names = {
        Path(
            _string(
                _mapping(item, "completion result").get("result_path"), "result path"
            )
        ).name
        for item in completion_results
    }
    if completed_names != {
        Path(_string(cell.get("path"), "cell path")).name for cell in cells.values()
    }:
        raise ValueError("completion/result filename set mismatch")

    ordered_cells = sorted(
        cells.values(),
        key=lambda cell: _integer(cell.get("replicate"), "cell.replicate"),
    )
    unit_arms = [_arm(cell, "unit") for cell in ordered_cells]
    log_arms = [_arm(cell, "log_scaled") for cell in ordered_cells]
    final_differences = [
        _number(log_arm.get("final_loss"), "log final")
        - _number(unit_arm.get("final_loss"), "unit final")
        for unit_arm, log_arm in zip(unit_arms, log_arms, strict=True)
    ]
    aggregate = {
        "residual_gain": gain,
        "unit_first_loss_mean": statistics.fmean(
            _number(arm.get("first_loss"), "unit first") for arm in unit_arms
        ),
        "unit_final_loss_mean": statistics.fmean(
            _number(arm.get("final_loss"), "unit final") for arm in unit_arms
        ),
        "unit_first_minus_final_loss_mean": statistics.fmean(
            _number(arm.get("first_minus_final_loss"), "unit gain") for arm in unit_arms
        ),
        "log_scaled_first_loss_mean": statistics.fmean(
            _number(arm.get("first_loss"), "log first") for arm in log_arms
        ),
        "log_scaled_final_loss_mean": statistics.fmean(
            _number(arm.get("final_loss"), "log final") for arm in log_arms
        ),
        "log_scaled_first_minus_final_loss_mean": statistics.fmean(
            _number(arm.get("first_minus_final_loss"), "log gain") for arm in log_arms
        ),
        "log_scaled_minus_unit_final_loss_mean": statistics.fmean(final_differences),
        "log_scaled_minus_unit_final_loss_positive_count": sum(
            difference > 0.0 for difference in final_differences
        ),
        "log_scaled_over_unit_mean_seconds_mean": statistics.fmean(
            _number(cell.get("log_scaled_over_unit_mean_seconds"), "time ratio")
            for cell in ordered_cells
        ),
        "unit_maximum_invalid_count": max(
            _integer(arm.get("maximum_invalid_count"), "unit invalid")
            for arm in unit_arms
        ),
        "log_scaled_maximum_invalid_count": max(
            _integer(arm.get("maximum_invalid_count"), "log invalid")
            for arm in log_arms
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
            }
            for layer in range(depth)
        ],
    }
    return {
        "schema": "log_scaled_complex_residual_gain_confirmation_summary.v1",
        "author": "Carter Schonwald",
        "generated_at": datetime.now(ZoneInfo("America/New_York")).isoformat(),
        "git_commit": commit,
        "panel_start": {"path": str(panel_start_path), "sha3_256": panel_digest},
        "panel_completion": {
            "path": str(completion_paths[0]),
            "sha3_256": completion_digest,
        },
        "expected_cell_count": len(expected),
        "completed_cell_count": len(cells),
        "cells": ordered_cells,
        "aggregate": aggregate,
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
        out_dir
        / f"log_scaled_complex_residual_gain_confirmation_summary_v1_{timestamp}_{digest}.json"
    )
    path.write_bytes(encoded)
    print(path)


if __name__ == "__main__":
    main()
