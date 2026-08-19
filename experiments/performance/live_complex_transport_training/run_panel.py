# pyright: strict

"""Run the fixed three-root live complex transport screen.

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

from run import LiveRunConfig, run

from phase_the_first.log_scaled_complex_training import RunRoots

UPDATES = 512
REPLICATES = 3
RESIDUAL_GAIN = 0.25


def _timestamp() -> str:
    return datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M%SNYC")


def _git(arguments: list[str], root: Path) -> str:
    return subprocess.run(
        ["git", "-c", "core.longpaths=true", *arguments],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _write_artifact(out_dir: Path, stem: str, payload: dict[str, object]) -> Path:
    encoded = (
        json.dumps(payload, allow_nan=False, indent=2, sort_keys=True).encode("utf-8")
        + b"\n"
    )
    digest = hashlib.sha3_256(encoded).hexdigest()[:12]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stem}_{_timestamp()}_{digest}.json"
    path.write_bytes(encoded)
    return path


def _elect_roots() -> list[RunRoots]:
    roots: list[RunRoots] = []
    seen: set[str] = set()
    while len(roots) < REPLICATES:
        candidate = RunRoots.elect()
        values = {candidate.initialization, candidate.training_batches}
        if seen.isdisjoint(values):
            roots.append(candidate)
            seen.update(values)
    return roots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs/live_complex_transport_training/screen_v1"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = cast(Path, args.out)
    repository = Path(__file__).resolve().parents[3]
    status = _git(["status", "--porcelain"], repository)
    if status:
        raise RuntimeError("live transport panel requires a clean checkout")
    commit = _git(["rev-parse", "HEAD"], repository)
    config = LiveRunConfig(
        updates=UPDATES,
        layers=4,
        residual_gain=RESIDUAL_GAIN,
    )
    roots = _elect_roots()
    panel_start = _write_artifact(
        out_dir,
        "live_complex_transport_panel_start_v1",
        {
            "schema": "live_complex_transport_panel_start.v1",
            "author": "Carter Schonwald",
            "git_commit": commit,
            "git_status_before": status,
            "invocation": sys.argv,
            "config": asdict(config),
            "replicates": REPLICATES,
            "replicate_roots": [asdict(roots_item) for roots_item in roots],
            "treatment_status": "exploratory live-model screen",
            "primary_statistic": (
                "mean paired final-loss difference, log_scaled minus unit"
            ),
            "hypothesis": (
                "The synthetic unit-sphere advantage at depth four and residual "
                "gain 0.25 survives when both arms use the live hierarchical "
                "transformer operators."
            ),
            "fixed_axes": {
                "model": "CausalByteTransformer",
                "model_kind": "phase_score",
                "state_axis": "unit versus log_scaled",
                "execution": "eager native complex",
                "task": "generated 31-symbol modular recurrence",
            },
        },
    )
    results: list[dict[str, object]] = []
    for replicate, roots_item in enumerate(roots):
        result_path = run(config, roots_item, out_dir)
        results.append({"replicate": replicate, "result_path": str(result_path)})
        print(result_path, flush=True)
    completion = _write_artifact(
        out_dir,
        "live_complex_transport_panel_completion_v1",
        {
            "schema": "live_complex_transport_panel_completion.v1",
            "author": "Carter Schonwald",
            "git_commit": commit,
            "panel_start_path": str(panel_start),
            "results": results,
        },
    )
    print(completion)


if __name__ == "__main__":
    main()
