# pyright: strict

"""Verify and summarize the live unit/log complex transport screen.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _verified_json(path: Path, schema: str) -> tuple[dict[str, object], str]:
    encoded = path.read_bytes()
    digest = hashlib.sha3_256(encoded).hexdigest()
    if path.stem.rsplit("_", maxsplit=1)[-1] != digest[:12]:
        raise ValueError(f"filename hash mismatch: {path}")
    payload = _mapping(json.loads(encoded), str(path))
    if payload.get("schema") != schema:
        raise ValueError(f"unexpected schema: {path}")
    return payload, digest


def _roots(payload: dict[str, object]) -> tuple[str, str]:
    roots = _mapping(payload.get("roots"), "roots")
    return (
        _string(roots.get("initialization"), "roots.initialization"),
        _string(roots.get("training_batches"), "roots.training_batches"),
    )


def _arm(payload: dict[str, object], mode: str) -> dict[str, object]:
    for value in _sequence(payload.get("arms"), "arms"):
        arm = _mapping(value, "arm")
        if arm.get("mode") == mode:
            return arm
    raise ValueError(f"result lacks {mode} arm")


def _arm_summary(arm: dict[str, object], layers: int) -> dict[str, object]:
    rows = [
        _mapping(value, "arm.rows[]") for value in _sequence(arm.get("rows"), "rows")
    ]
    if not rows:
        raise ValueError("arm contains no rows")
    tail = rows[-64:]
    maximum_invalid = 0
    layer_summaries: list[dict[str, object]] = []
    for layer in range(layers):
        boundaries: dict[str, object] = {}
        for boundary in ("input", "post_attention", "post_mlp"):
            prefix = f"layer_{layer}_{boundary}"
            invalid = max(
                _integer(row.get(f"{prefix}_invalid_count"), f"{prefix}.invalid")
                for row in rows
            )
            maximum_invalid = max(maximum_invalid, invalid)
            boundaries[boundary] = {
                "final_log_scale_mean": _number(
                    rows[-1].get(f"{prefix}_log_scale_mean"), f"{prefix}.mean"
                ),
                "maximum_invalid_count": invalid,
            }
        layer_summaries.append(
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
    saturation_metrics = (
        "attention_below_1e-4_fraction",
        "attention_above_1_minus_1e-4_fraction",
        "gate_below_1e-4_fraction",
        "gate_above_1_minus_1e-4_fraction",
    )
    return {
        "mode": _string(arm.get("mode"), "arm.mode"),
        "first_loss": _number(rows[0].get("loss"), "first loss"),
        "final_loss": _number(rows[-1].get("loss"), "final loss"),
        "first_minus_final_loss": _number(rows[0].get("loss"), "first loss")
        - _number(rows[-1].get("loss"), "final loss"),
        "mean_seconds": _number(arm.get("mean_seconds"), "mean seconds"),
        "maximum_invalid_count": maximum_invalid,
        "maximum_recorded_sigmoid_saturation_fraction": max(
            _number(row.get(metric), metric)
            for row in rows
            for metric in saturation_metrics
        ),
        "median_token_codec_gradient_norm_last_64_updates": statistics.median(
            _number(row.get("token_codec_gradient_norm"), "codec gradient")
            for row in tail
        ),
        "layers": layer_summaries,
    }


def _layer(arm: dict[str, object], layer: int) -> dict[str, object]:
    return _mapping(_sequence(arm.get("layers"), "arm.layers")[layer], "layer")


def _boundary_mean(arm: dict[str, object], layer: int, boundary: str) -> float:
    boundaries = _mapping(_layer(arm, layer).get("boundaries"), "boundaries")
    record = _mapping(boundaries.get(boundary), f"boundaries.{boundary}")
    return _number(record.get("final_log_scale_mean"), "final log scale")


def summarize(panel_path: Path, result_dir: Path) -> dict[str, object]:
    panel, panel_digest = _verified_json(
        panel_path, "live_complex_transport_panel_start.v1"
    )
    commit = _string(panel.get("git_commit"), "panel.git_commit")
    config = _mapping(panel.get("config"), "panel.config")
    layers = _integer(config.get("layers"), "config.layers")
    replicate_count = _integer(panel.get("replicates"), "panel.replicates")
    root_records = [
        _mapping(value, "replicate_roots[]")
        for value in _sequence(panel.get("replicate_roots"), "replicate_roots")
    ]
    root_keys = [
        (
            _string(record.get("initialization"), "root.initialization"),
            _string(record.get("training_batches"), "root.training_batches"),
        )
        for record in root_records
    ]
    if len(root_keys) != replicate_count:
        raise ValueError("replicate count mismatch")
    named_roots = [root for pair in root_keys for root in pair]
    if len(set(named_roots)) != len(named_roots):
        raise ValueError("panel reused a named root")
    expected = {root_key: replicate for replicate, root_key in enumerate(root_keys)}

    completion_paths = list(
        result_dir.glob("live_complex_transport_panel_completion_v1_*.json")
    )
    if len(completion_paths) != 1:
        raise ValueError("expected exactly one panel completion")
    completion, completion_digest = _verified_json(
        completion_paths[0], "live_complex_transport_panel_completion.v1"
    )
    if completion.get("git_commit") != commit:
        raise ValueError("completion commit mismatch")
    if (
        Path(_string(completion.get("panel_start_path"), "panel start path")).name
        != panel_path.name
    ):
        raise ValueError("completion panel-start mismatch")

    result_paths = sorted(
        result_dir.glob("live_complex_transport_training_result_v1_*.json")
    )
    if len(result_paths) != replicate_count:
        raise ValueError("result artifact count mismatch")
    cells: dict[tuple[str, str], dict[str, object]] = {}
    declared_flops: dict[str, object] | None = None
    for path in result_paths:
        result, digest = _verified_json(path, "live_complex_transport_training.v1")
        if result.get("git_commit") != commit or result.get("config") != config:
            raise ValueError("result treatment identity mismatch")
        key = _roots(result)
        if key not in expected or key in cells:
            raise ValueError("unexpected or duplicate result root pair")
        start_link = _mapping(result.get("start_record"), "start_record")
        recorded_start = Path(_string(start_link.get("path"), "start path"))
        start_path = result_dir / recorded_start.name
        start, start_digest = _verified_json(
            start_path, "live_complex_transport_training_start.v1"
        )
        if start_digest != _string(start_link.get("sha3_256"), "start digest"):
            raise ValueError("result/start digest mismatch")
        if (
            start.get("git_commit") != commit
            or start.get("config") != config
            or _roots(start) != key
            or start.get("initial_state_sha3_256")
            != result.get("initial_state_sha3_256")
        ):
            raise ValueError("result/start identity mismatch")
        arm_summaries = [
            _arm_summary(_arm(result, mode), layers) for mode in ("unit", "log_scaled")
        ]
        unit = next(arm for arm in arm_summaries if arm["mode"] == "unit")
        log_scaled = next(arm for arm in arm_summaries if arm["mode"] == "log_scaled")
        cell_flops = _mapping(
            result.get("declared_forward_contraction_real_flops"), "declared flops"
        )
        if declared_flops is None:
            declared_flops = cell_flops
        elif cell_flops != declared_flops:
            raise ValueError("declared FLOP identity mismatch")
        cells[key] = {
            "replicate": expected[key],
            "path": str(path),
            "sha3_256": digest,
            "start_path": str(start_path),
            "initial_state_sha3_256": result.get("initial_state_sha3_256"),
            "arms": arm_summaries,
            "log_scaled_over_unit_mean_seconds": _number(
                log_scaled.get("mean_seconds"), "log seconds"
            )
            / _number(unit.get("mean_seconds"), "unit seconds"),
        }
    if set(cells) != set(expected):
        raise ValueError("panel is missing an expected root pair")

    completion_results = _sequence(completion.get("results"), "completion.results")
    completed_names = {
        Path(
            _string(
                _mapping(value, "completion result").get("result_path"),
                "completion result path",
            )
        ).name
        for value in completion_results
    }
    if len(completion_results) != replicate_count or completed_names != {
        Path(_string(cell.get("path"), "cell path")).name for cell in cells.values()
    }:
        raise ValueError("completion/result file set mismatch")

    ordered = sorted(
        cells.values(), key=lambda cell: _integer(cell.get("replicate"), "replicate")
    )
    unit_arms = [_arm(cell, "unit") for cell in ordered]
    log_arms = [_arm(cell, "log_scaled") for cell in ordered]
    paired_differences = [
        _number(log_arm.get("final_loss"), "log final")
        - _number(unit_arm.get("final_loss"), "unit final")
        for unit_arm, log_arm in zip(unit_arms, log_arms, strict=True)
    ]
    aggregate = {
        "chance_loss_ln_vocab": math.log(_integer(config.get("vocab"), "vocab")),
        "unit_first_loss_mean": statistics.fmean(
            _number(arm.get("first_loss"), "unit first") for arm in unit_arms
        ),
        "unit_final_loss_mean": statistics.fmean(
            _number(arm.get("final_loss"), "unit final") for arm in unit_arms
        ),
        "log_scaled_first_loss_mean": statistics.fmean(
            _number(arm.get("first_loss"), "log first") for arm in log_arms
        ),
        "log_scaled_final_loss_mean": statistics.fmean(
            _number(arm.get("final_loss"), "log final") for arm in log_arms
        ),
        "paired_final_loss_differences": paired_differences,
        "log_scaled_minus_unit_final_loss_mean": statistics.fmean(paired_differences),
        "log_scaled_minus_unit_final_loss_median": statistics.median(
            paired_differences
        ),
        "log_scaled_minus_unit_final_loss_positive_count": sum(
            difference > 0 for difference in paired_differences
        ),
        "log_scaled_over_unit_mean_seconds_mean": statistics.fmean(
            _number(cell.get("log_scaled_over_unit_mean_seconds"), "time ratio")
            for cell in ordered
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
            for layer in range(layers)
        ],
    }
    return {
        "schema": "live_complex_transport_panel_summary.v1",
        "author": "Carter Schonwald",
        "generated_at": datetime.now(ZoneInfo("America/New_York")).isoformat(),
        "git_commit": commit,
        "panel_start": {"path": str(panel_path), "sha3_256": panel_digest},
        "panel_completion": {
            "path": str(completion_paths[0]),
            "sha3_256": completion_digest,
        },
        "config": config,
        "declared_forward_contraction_real_flops": declared_flops,
        "expected_cell_count": replicate_count,
        "completed_cell_count": len(cells),
        "cells": ordered,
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
    encoded = (
        json.dumps(payload, allow_nan=False, indent=2, sort_keys=True).encode("utf-8")
        + b"\n"
    )
    digest = hashlib.sha3_256(encoded).hexdigest()[:12]
    timestamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M%SNYC")
    out_dir = cast(Path, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = (
        out_dir / f"live_complex_transport_panel_summary_v1_{timestamp}_{digest}.json"
    )
    path.write_bytes(encoded)
    print(path)


if __name__ == "__main__":
    main()
