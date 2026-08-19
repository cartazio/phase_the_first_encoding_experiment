# pyright: strict

"""Verify and summarize matched log-scaled complex v2 result artifacts.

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
        raise TypeError(f"{label} must be a string-keyed object")
    candidate = cast(dict[object, object], value)
    if not all(isinstance(key, str) for key in candidate):
        raise TypeError(f"{label} must be a string-keyed object")
    return cast(dict[str, object], candidate)


def _sequence(value: object, label: str) -> list[object]:
    if not isinstance(value, list):
        raise TypeError(f"{label} must be an array")
    return cast(list[object], value)


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be numeric")
    return float(value)


def _integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    return value


def _string(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string")
    return value


def _verified_payload(path: Path) -> tuple[dict[str, object], str]:
    encoded = path.read_bytes()
    digest = hashlib.sha3_256(encoded).hexdigest()
    if path.stem.rsplit("_", maxsplit=1)[-1] != digest[:12]:
        raise ValueError(f"filename hash mismatch: {path}")
    payload = _mapping(json.loads(encoded), str(path))
    if payload.get("schema") != "log_scaled_complex_training.v2":
        raise ValueError(f"unexpected schema: {path}")
    return payload, digest


def _arm_summary(arm: dict[str, object]) -> dict[str, object]:
    mode = _string(arm.get("mode"), "arm.mode")
    rows = [
        _mapping(row, "arm.rows[]") for row in _sequence(arm.get("rows"), "arm.rows")
    ]
    if not rows:
        raise ValueError("arm.rows must not be empty")
    boundaries: dict[str, object] = {}
    for boundary in ("token_entry", "post_attention", "post_mlp"):
        boundaries[boundary] = {
            "first_log_scale_mean": _number(
                rows[0].get(f"{boundary}_log_scale_mean"),
                f"{boundary}.first_log_scale_mean",
            ),
            "final_log_scale_min": _number(
                rows[-1].get(f"{boundary}_log_scale_min"),
                f"{boundary}.final_log_scale_min",
            ),
            "final_log_scale_mean": _number(
                rows[-1].get(f"{boundary}_log_scale_mean"),
                f"{boundary}.final_log_scale_mean",
            ),
            "final_log_scale_max": _number(
                rows[-1].get(f"{boundary}_log_scale_max"),
                f"{boundary}.final_log_scale_max",
            ),
            "maximum_invalid_count": max(
                _integer(
                    row.get(f"{boundary}_invalid_count"),
                    f"{boundary}.invalid_count",
                )
                for row in rows
            ),
        }
    return {
        "mode": mode,
        "first_loss": _number(rows[0].get("loss"), "rows[0].loss"),
        "final_loss": _number(rows[-1].get("loss"), "rows[-1].loss"),
        "mean_seconds": _number(arm.get("mean_seconds"), "arm.mean_seconds"),
        "maximum_attention_low_fraction": max(
            _number(row.get("attention_below_1e-4_fraction"), "attention low")
            for row in rows
        ),
        "maximum_attention_high_fraction": max(
            _number(row.get("attention_above_1_minus_1e-4_fraction"), "attention high")
            for row in rows
        ),
        "maximum_gate_low_fraction": max(
            _number(row.get("gate_below_1e-4_fraction"), "gate low") for row in rows
        ),
        "maximum_gate_high_fraction": max(
            _number(row.get("gate_above_1_minus_1e-4_fraction"), "gate high")
            for row in rows
        ),
        "boundaries": boundaries,
    }


def _boundary_metric(arm: object, boundary: str, metric: str, label: str) -> float:
    arm_mapping = _mapping(arm, label)
    boundaries = _mapping(arm_mapping.get("boundaries"), f"{label}.boundaries")
    boundary_values = _mapping(
        boundaries.get(boundary), f"{label}.boundaries.{boundary}"
    )
    return _number(boundary_values.get(metric), f"{label}.{boundary}.{metric}")


def summarize(paths: list[Path]) -> dict[str, object]:
    if not paths:
        raise ValueError("at least one result path is required")
    runs: list[dict[str, object]] = []
    commits: set[str] = set()
    initialization_roots: set[str] = set()
    batch_roots: set[str] = set()
    for path in paths:
        payload, digest = _verified_payload(path)
        commit = _string(payload.get("git_commit"), "git_commit")
        commits.add(commit)
        roots = _mapping(payload.get("roots"), "roots")
        initialization_root = _string(
            roots.get("initialization"), "roots.initialization"
        )
        batch_root = _string(roots.get("training_batches"), "roots.training_batches")
        if initialization_root == batch_root:
            raise ValueError("named roots are not distinct")
        initialization_roots.add(initialization_root)
        batch_roots.add(batch_root)
        arm_summaries = [
            _arm_summary(_mapping(arm, "arms[]"))
            for arm in _sequence(payload.get("arms"), "arms")
        ]
        by_mode = {_string(arm.get("mode"), "arm mode"): arm for arm in arm_summaries}
        if set(by_mode) != {"unit", "log_scaled"}:
            raise ValueError(f"result does not contain exactly both arms: {path}")
        unit_seconds = _number(by_mode["unit"].get("mean_seconds"), "unit seconds")
        log_seconds = _number(
            by_mode["log_scaled"].get("mean_seconds"), "log-scaled seconds"
        )
        runs.append(
            {
                "path": str(path),
                "sha3_256": digest,
                "git_commit": commit,
                "initialization_root": initialization_root,
                "training_batches_root": batch_root,
                "arms": arm_summaries,
                "log_scaled_over_unit_mean_seconds": log_seconds / unit_seconds,
            }
        )
    if len(commits) != 1:
        raise ValueError("result commits differ")
    if len(initialization_roots) != len(paths) or len(batch_roots) != len(paths):
        raise ValueError("fresh executions reused a named root")

    unit_arms = [
        next(
            arm
            for arm in _sequence(run["arms"], "run.arms")
            if _mapping(arm, "arm")["mode"] == "unit"
        )
        for run in runs
    ]
    log_arms = [
        next(
            arm
            for arm in _sequence(run["arms"], "run.arms")
            if _mapping(arm, "arm")["mode"] == "log_scaled"
        )
        for run in runs
    ]
    ratios = [
        _number(run.get("log_scaled_over_unit_mean_seconds"), "timing ratio")
        for run in runs
    ]
    all_arms = unit_arms + log_arms
    return {
        "schema": "log_scaled_complex_training_summary.v2",
        "author": "Carter Schonwald",
        "generated_at": datetime.now(ZoneInfo("America/New_York")).isoformat(),
        "git_commit": next(iter(commits)),
        "run_count": len(runs),
        "runs": runs,
        "aggregate": {
            "unit_final_loss_mean": statistics.fmean(
                _number(_mapping(arm, "unit arm").get("final_loss"), "unit final loss")
                for arm in unit_arms
            ),
            "log_scaled_final_loss_mean": statistics.fmean(
                _number(
                    _mapping(arm, "log arm").get("final_loss"),
                    "log-scaled final loss",
                )
                for arm in log_arms
            ),
            "log_scaled_minus_unit_final_loss_mean": statistics.fmean(
                _number(
                    _mapping(log_arm, "log arm").get("final_loss"),
                    "log-scaled final loss",
                )
                - _number(
                    _mapping(unit_arm, "unit arm").get("final_loss"),
                    "unit final loss",
                )
                for unit_arm, log_arm in zip(unit_arms, log_arms, strict=True)
            ),
            "log_scaled_over_unit_mean_seconds_mean": statistics.fmean(ratios),
            "log_scaled_over_unit_mean_seconds_min": min(ratios),
            "log_scaled_over_unit_mean_seconds_max": max(ratios),
            "log_scaled_final_log_scale_mean_by_boundary": {
                boundary: statistics.fmean(
                    _boundary_metric(
                        arm,
                        boundary,
                        "final_log_scale_mean",
                        "log-scaled arm",
                    )
                    for arm in log_arms
                )
                for boundary in ("token_entry", "post_attention", "post_mlp")
            },
            "maximum_invalid_count": max(
                int(_boundary_metric(arm, boundary, "maximum_invalid_count", "arm"))
                for arm in all_arms
                for boundary in ("token_entry", "post_attention", "post_mlp")
            ),
            "maximum_recorded_sigmoid_saturation_fraction": max(
                _number(_mapping(arm, "arm").get(metric), f"arm.{metric}")
                for arm in all_arms
                for metric in (
                    "maximum_attention_low_fraction",
                    "maximum_attention_high_fraction",
                    "maximum_gate_low_fraction",
                    "maximum_gate_high_fraction",
                )
            ),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = summarize(cast(list[Path], args.results))
    encoded = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    digest = hashlib.sha3_256(encoded).hexdigest()[:12]
    timestamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M%SNYC")
    out_dir = cast(Path, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"log_scaled_complex_training_summary_v2_{timestamp}_{digest}.json"
    path.write_bytes(encoded)
    print(path)


if __name__ == "__main__":
    main()
