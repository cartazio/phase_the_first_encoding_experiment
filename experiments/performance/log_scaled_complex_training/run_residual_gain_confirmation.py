# pyright: strict

"""Confirm the frozen depth-four, gain-0.25 unit-versus-log treatment.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo

from phase_the_first.log_scaled_complex_training import RunConfig, RunRoots, run

UPDATES = 512
DEPTH = 4
RESIDUAL_GAIN = 0.25
REPLICATES = 3


def _timestamp() -> str:
    return datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M%SNYC")


def _write_artifact(out_dir: Path, stem: str, payload: dict[str, object]) -> Path:
    encoded = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    digest = hashlib.sha3_256(encoded).hexdigest()[:12]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stem}_{_timestamp()}_{digest}.json"
    path.write_bytes(encoded)
    return path


def _git(arguments: list[str], root: Path) -> str:
    return subprocess.run(
        ["git", "-c", "core.longpaths=true", *arguments],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be an object")
    candidate = cast(dict[object, object], value)
    if not all(isinstance(key, str) for key in candidate):
        raise TypeError(f"{label} must have string keys")
    return cast(dict[str, object], candidate)


def _calibration_roots(path: Path) -> tuple[set[str], str]:
    encoded = path.read_bytes()
    digest = hashlib.sha3_256(encoded).hexdigest()
    if path.stem.rsplit("_", maxsplit=1)[-1] != digest[:12]:
        raise ValueError("calibration panel-start filename hash mismatch")
    payload = _mapping(json.loads(encoded), "calibration panel start")
    if payload.get("schema") != "log_scaled_complex_residual_gain_panel_start.v1":
        raise ValueError("unexpected calibration panel-start schema")
    records = payload.get("replicate_roots")
    if not isinstance(records, list):
        raise TypeError("calibration replicate_roots must be an array")
    excluded: set[str] = set()
    for value in cast(list[object], records):
        record = _mapping(value, "calibration replicate root")
        initialization = record.get("initialization")
        training_batches = record.get("training_batches")
        if not isinstance(initialization, str) or not isinstance(training_batches, str):
            raise TypeError("calibration named roots must be strings")
        excluded.update((initialization, training_batches))
    if not excluded:
        raise ValueError("calibration panel contains no roots")
    return excluded, digest


def _elect_confirmation_roots(excluded: set[str]) -> list[RunRoots]:
    roots: list[RunRoots] = []
    seen = set(excluded)
    while len(roots) < REPLICATES:
        candidate = RunRoots.elect()
        values = {candidate.initialization, candidate.training_batches}
        if seen.isdisjoint(values):
            roots.append(candidate)
            seen.update(values)
    return roots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration_panel_start", type=Path)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs/log_scaled_complex_training/residual_gain_confirmation_v5"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    calibration_panel_start = cast(Path, args.calibration_panel_start)
    out_dir = cast(Path, args.out)

    root = Path(__file__).resolve().parents[3]
    status = _git(["status", "--porcelain"], root)
    if status:
        raise RuntimeError("residual-gain confirmation checkout must be clean")
    commit = _git(["rev-parse", "HEAD"], root)
    excluded, calibration_digest = _calibration_roots(calibration_panel_start)
    roots = _elect_confirmation_roots(excluded)
    panel_start = _write_artifact(
        out_dir,
        "log_scaled_complex_residual_gain_confirmation_start_v1",
        {
            "schema": "log_scaled_complex_residual_gain_confirmation_start.v1",
            "author": "Carter Schonwald",
            "git_commit": commit,
            "git_status_before": status,
            "invocation": sys.argv,
            "calibration_panel_start": {
                "path": str(calibration_panel_start),
                "sha3_256": calibration_digest,
            },
            "treatment": {
                "updates": UPDATES,
                "depth": DEPTH,
                "residual_gain": RESIDUAL_GAIN,
                "replicates": REPLICATES,
            },
            "hypothesis": (
                "At depth four and residual gain 0.25, positive radial-scale "
                "erasure produces lower final loss than log-scale retention."
            ),
            "primary_statistic": (
                "mean paired final-loss difference, log_scaled minus unit"
            ),
            "replicate_roots": [asdict(item) for item in roots],
        },
    )

    results: list[dict[str, object]] = []
    for replicate, replicate_roots in enumerate(roots):
        result_path = run(
            RunConfig(
                updates=UPDATES,
                depth=DEPTH,
                residual_gain=RESIDUAL_GAIN,
            ),
            out_dir,
            replicate_roots,
        )
        results.append({"replicate": replicate, "result_path": str(result_path)})
        print(result_path, flush=True)

    completion = _write_artifact(
        out_dir,
        "log_scaled_complex_residual_gain_confirmation_completion_v1",
        {
            "schema": "log_scaled_complex_residual_gain_confirmation_completion.v1",
            "author": "Carter Schonwald",
            "git_commit": commit,
            "panel_start_path": str(panel_start),
            "results": results,
        },
    )
    print(completion)


if __name__ == "__main__":
    main()
