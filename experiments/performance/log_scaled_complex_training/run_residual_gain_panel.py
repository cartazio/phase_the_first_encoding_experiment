# pyright: strict

"""Replay a depth panel across fixed positive residual gains.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo

from phase_the_first.log_scaled_complex_training import RunConfig, RunRoots, run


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
        ["git", *arguments], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()


def _mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be an object")
    candidate = cast(dict[object, object], value)
    if not all(isinstance(key, str) for key in candidate):
        raise TypeError(f"{label} must have string keys")
    return cast(dict[str, object], candidate)


def _load_prior_roots(path: Path) -> tuple[list[RunRoots], str]:
    encoded = path.read_bytes()
    digest = hashlib.sha3_256(encoded).hexdigest()
    if path.stem.rsplit("_", maxsplit=1)[-1] != digest[:12]:
        raise ValueError("prior panel-start filename hash mismatch")
    payload = _mapping(json.loads(encoded), "prior panel start")
    if payload.get("schema") != "log_scaled_complex_depth_panel_start.v1":
        raise ValueError("unexpected prior panel-start schema")
    records = payload.get("replicate_roots")
    if not isinstance(records, list):
        raise TypeError("prior replicate_roots must be an array")
    roots: list[RunRoots] = []
    for value in cast(list[object], records):
        record = _mapping(value, "prior replicate root")
        initialization = record.get("initialization")
        training_batches = record.get("training_batches")
        if not isinstance(initialization, str) or not isinstance(training_batches, str):
            raise TypeError("prior named roots must be strings")
        item = RunRoots(
            initialization=initialization,
            training_batches=training_batches,
            provenance="paired replay from v3 depth panel",
        )
        item.validate()
        roots.append(item)
    if not roots:
        raise ValueError("prior panel contains no roots")
    return roots, digest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior_panel_start", type=Path)
    parser.add_argument("--updates", type=int, default=512)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--gains", type=float, nargs="+", default=[1.0, 0.5, 0.25])
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs/log_scaled_complex_training/residual_gain_v4"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prior_panel_start = cast(Path, args.prior_panel_start)
    updates = cast(int, args.updates)
    depth = cast(int, args.depth)
    gains = cast(list[float], args.gains)
    out_dir = cast(Path, args.out)
    if updates < 1 or depth < 1:
        raise SystemExit("updates and depth must be positive")
    if (
        not gains
        or any(not math.isfinite(gain) or gain <= 0 for gain in gains)
        or len(set(gains)) != len(gains)
    ):
        raise SystemExit("gains must be distinct positive finite values")

    root = Path(__file__).resolve().parents[3]
    status = _git(["status", "--porcelain"], root)
    if status:
        raise RuntimeError("residual-gain panel checkout must be clean")
    commit = _git(["rev-parse", "HEAD"], root)
    roots, prior_digest = _load_prior_roots(prior_panel_start)
    panel_start = _write_artifact(
        out_dir,
        "log_scaled_complex_residual_gain_panel_start_v1",
        {
            "schema": "log_scaled_complex_residual_gain_panel_start.v1",
            "author": "Carter Schonwald",
            "git_commit": commit,
            "git_status_before": status,
            "invocation": sys.argv,
            "prior_panel_start": {
                "path": str(prior_panel_start),
                "sha3_256": prior_digest,
            },
            "updates": updates,
            "depth": depth,
            "gains": gains,
            "replicate_roots": [asdict(item) for item in roots],
        },
    )

    results: list[dict[str, object]] = []
    for replicate, replicate_roots in enumerate(roots):
        for gain in gains:
            result_path = run(
                RunConfig(updates=updates, depth=depth, residual_gain=gain),
                out_dir,
                replicate_roots,
            )
            results.append(
                {
                    "replicate": replicate,
                    "residual_gain": gain,
                    "result_path": str(result_path),
                }
            )
            print(result_path, flush=True)

    completion = _write_artifact(
        out_dir,
        "log_scaled_complex_residual_gain_panel_completion_v1",
        {
            "schema": "log_scaled_complex_residual_gain_panel_completion.v1",
            "author": "Carter Schonwald",
            "git_commit": commit,
            "panel_start_path": str(panel_start),
            "results": results,
        },
    )
    print(completion)


if __name__ == "__main__":
    main()
