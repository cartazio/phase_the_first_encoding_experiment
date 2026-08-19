# pyright: strict

"""Run the frozen three-root exact GF(257) NTT recurrence panel.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo

AUTHOR = "Carter Schonwald"
REPLICATES = 3
TRAINING_EXAMPLES = 16
EVALUATION_EXAMPLES = 8
ROOT = Path(__file__).resolve().parents[3]
RUNNER = Path(__file__).resolve().with_name("run.py")
VERIFIER = Path(__file__).resolve().with_name("verify.py")


def _timestamp() -> str:
    return datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M%SNYC")


def _git(*arguments: str) -> str:
    return subprocess.run(
        ("git", "-c", "core.longpaths=true", *arguments),
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _json_object(payload: str, *, label: str) -> dict[str, object]:
    value = cast(object, json.loads(payload))
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be a JSON object")
    return cast(dict[str, object], value)


def _load_json(path: Path, *, label: str) -> dict[str, object]:
    return _json_object(path.read_text(encoding="utf-8"), label=label)


def _write_artifact(out_dir: Path, stem: str, payload: dict[str, object]) -> Path:
    encoded = (
        json.dumps(payload, allow_nan=False, indent=2, sort_keys=True).encode("utf-8")
        + b"\n"
    )
    digest = hashlib.sha3_256(encoded).hexdigest()[:12]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stem}_{_timestamp()}_{digest}.json"
    temporary = path.with_name(f".{path.name}.partial")
    temporary.write_bytes(encoded)
    temporary.replace(path)
    return path


def _run_cell(out_dir: Path) -> tuple[Path, Path, dict[str, object]]:
    completed = subprocess.run(
        (
            sys.executable,
            str(RUNNER),
            "--output-root",
            str(out_dir),
            "--training-examples",
            str(TRAINING_EXAMPLES),
            "--evaluation-examples",
            str(EVALUATION_EXAMPLES),
        ),
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    print(completed.stdout, end="", flush=True)
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if len(lines) < 2:
        raise RuntimeError("GF257 runner did not emit start and completion records")
    completion = _json_object(lines[-1], label="runner completion")
    result_value = completion.get("result")
    bundle_value = completion.get("bundle")
    if not isinstance(result_value, str) or not isinstance(bundle_value, str):
        raise TypeError("GF257 runner completion paths must be strings")
    result_path = Path(result_value).resolve(strict=True)
    bundle_path = Path(bundle_value).resolve(strict=True)
    verified = subprocess.run(
        (sys.executable, str(VERIFIER), str(result_path), str(bundle_path)),
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    print(verified.stdout, end="", flush=True)
    return (
        result_path,
        bundle_path,
        _json_object(verified.stdout, label="verifier report"),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/gf257_ntt_recurrence/fresh_root_panel_v1"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = cast(Path, args.out_dir).resolve()
    status = _git("status", "--porcelain")
    if status:
        raise RuntimeError(f"GF257 panel requires a clean worktree:\n{status}")
    commit = _git("rev-parse", "HEAD")
    panel_start = _write_artifact(
        out_dir,
        "gf257_ntt_fresh_root_panel_start_v1",
        {
            "schema": "gf257_ntt_fresh_root_panel_start.v1",
            "author": AUTHOR,
            "git_commit": commit,
            "invocation": sys.argv,
            "replicates": REPLICATES,
            "training_examples_per_length": TRAINING_EXAMPLES,
            "evaluation_examples_per_length": EVALUATION_EXAMPLES,
            "training_lengths": [2, 4, 8, 16],
            "evaluation_lengths": [2, 4, 8, 16, 32, 64, 128, 256],
            "primary_law": (
                "analytic, shared-inferred, and transported-shared remain exact "
                "through length 256 in every fresh-root cell"
            ),
            "negative_control_law": (
                "prefix and balanced stagewise banks first differ at length 32, "
                "stage 4, while retaining exact model-specific round trips"
            ),
            "scope_exclusion": (
                "exact CPU graph-law evidence only; no optimizer, storage, CUDA, "
                "throughput, or bank-orbit claim"
            ),
        },
    )

    cells: list[dict[str, object]] = []
    all_roots: set[str] = set()
    for replicate in range(REPLICATES):
        result_path, bundle_path, report = _run_cell(out_dir)
        result = _load_json(result_path, label=f"result {replicate}")
        roots_value = result.get("seed_roots")
        if not isinstance(roots_value, dict):
            raise TypeError("GF257 result seed_roots must be an object")
        roots = cast(dict[str, object], roots_value)
        if set(roots) != {
            "prefix_initialization",
            "balanced_initialization",
            "training_panels",
            "evaluation_panels",
        } or any(not isinstance(root, str) for root in roots.values()):
            raise ValueError("GF257 result root set differs")
        root_strings = cast(list[str], list(roots.values()))
        if not all_roots.isdisjoint(root_strings):
            raise ValueError("GF257 panel roots must be distinct across cells")
        all_roots.update(root_strings)
        cells.append(
            {
                "replicate": replicate,
                "result": result_path.name,
                "bundle": bundle_path.name,
                "seed_roots": roots,
                "verifier_report": report,
            }
        )

    completion = _write_artifact(
        out_dir,
        "gf257_ntt_fresh_root_panel_completion_v1",
        {
            "schema": "gf257_ntt_fresh_root_panel_completion.v1",
            "author": AUTHOR,
            "git_commit": commit,
            "panel_start": panel_start.name,
            "distinct_root_count": len(all_roots),
            "cells": cells,
        },
    )
    print(completion)


if __name__ == "__main__":
    main()
