# pyright: strict

"""Run a prefix-matched depth panel with fresh named roots.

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


def _elect_panel_roots(replicates: int) -> list[RunRoots]:
    roots: list[RunRoots] = []
    seen: set[str] = set()
    while len(roots) < replicates:
        candidate = RunRoots.elect()
        candidate_values = {candidate.initialization, candidate.training_batches}
        if seen.isdisjoint(candidate_values):
            roots.append(candidate)
            seen.update(candidate_values)
    return roots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=512)
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument(
        "--out", type=Path, default=Path("runs/log_scaled_complex_training/depth_v3")
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    updates = cast(int, args.updates)
    depths = cast(list[int], args.depths)
    replicates = cast(int, args.replicates)
    out_dir = cast(Path, args.out)
    if updates < 1 or replicates < 1:
        raise SystemExit("updates and replicates must be positive")
    if (
        not depths
        or any(depth < 1 for depth in depths)
        or len(set(depths)) != len(depths)
    ):
        raise SystemExit("depths must be distinct positive integers")

    root = Path(__file__).resolve().parents[3]
    status = _git(["status", "--porcelain"], root)
    if status:
        raise RuntimeError("depth panel checkout must be clean")
    commit = _git(["rev-parse", "HEAD"], root)
    roots = _elect_panel_roots(replicates)
    panel_start = _write_artifact(
        out_dir,
        "log_scaled_complex_depth_panel_start_v1",
        {
            "schema": "log_scaled_complex_depth_panel_start.v1",
            "author": "Carter Schonwald",
            "git_commit": commit,
            "git_status_before": status,
            "invocation": sys.argv,
            "updates": updates,
            "depths": depths,
            "replicate_roots": [asdict(item) for item in roots],
        },
    )

    results: list[dict[str, object]] = []
    for replicate, replicate_roots in enumerate(roots):
        for depth in depths:
            result_path = run(
                RunConfig(updates=updates, depth=depth), out_dir, replicate_roots
            )
            results.append(
                {
                    "replicate": replicate,
                    "depth": depth,
                    "result_path": str(result_path),
                }
            )
            print(result_path, flush=True)

    completion = _write_artifact(
        out_dir,
        "log_scaled_complex_depth_panel_completion_v1",
        {
            "schema": "log_scaled_complex_depth_panel_completion.v1",
            "author": "Carter Schonwald",
            "git_commit": commit,
            "panel_start_path": str(panel_start),
            "results": results,
        },
    )
    print(completion)


if __name__ == "__main__":
    main()
