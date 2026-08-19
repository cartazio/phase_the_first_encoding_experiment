"""Run the exact GF(257) radix-2 recurrence treatment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
import zipfile
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo

import torch

from phase_the_first.gf257_ntt_experiment import (
    GF257NTTConfig,
    config_from_json_value,
    derive_seed,
    evaluate_gf257_ntt,
    train_gf257_ntt,
)
from phase_the_first.randomness import (
    SEED_PROVENANCE,
    fresh_named_seed_roots,
)

AUTHOR = "Carter Schonwald"
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_ROOT = ROOT / "runs/gf257_ntt_recurrence"
ARTIFACT_VERSION = 1
ROOT_NAMES = (
    "prefix_initialization",
    "balanced_initialization",
    "training_panels",
    "evaluation_panels",
)
SOURCE_PATHS = (
    Path(__file__).resolve(),
    Path(__file__).resolve().with_name("verify.py"),
    Path(__file__).resolve().with_name("run_panel.py"),
    Path(__file__).resolve().with_name("summarize_panel.py"),
    Path(__file__).resolve().with_name("README.md"),
    ROOT / "src/phase_the_first/gf257_ntt.py",
    ROOT / "src/phase_the_first/gf257_ntt_experiment.py",
    ROOT / "src/phase_the_first/randomness.py",
    ROOT / "tests/test_gf257_ntt.py",
    ROOT / "tests/test_gf257_ntt_experiment.py",
)


def sha3_bytes(payload: bytes) -> str:
    return hashlib.sha3_256(payload).hexdigest()


def sha3_file(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def timestamp() -> str:
    return datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M%SNYC")


def artifact_path(
    root: Path,
    description: str,
    stamp: str,
    payload: bytes,
    suffix: str,
) -> Path:
    return root / (
        f"{description}_v{ARTIFACT_VERSION}_{stamp}_{sha3_bytes(payload)[:12]}{suffix}"
    )


def atomic_write(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.partial")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def git_text(*arguments: str) -> str:
    completed = subprocess.run(
        ("git", *arguments),
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def require_clean_tracked_worktree() -> str:
    status = git_text("status", "--porcelain=v1", "--untracked-files=no")
    if status:
        raise RuntimeError(
            f"tracked worktree must be clean before execution:\n{status}"
        )
    return git_text("rev-parse", "HEAD")


def source_hashes() -> dict[str, str]:
    return {
        source.relative_to(ROOT).as_posix(): sha3_file(source)
        for source in SOURCE_PATHS
    }


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _load_replay(path: Path) -> tuple[GF257NTTConfig, dict[str, str], str]:
    value = cast(object, json.loads(path.read_text(encoding="utf-8")))
    if not isinstance(value, dict):
        raise TypeError("GF257 replay record must be a JSON object")
    record = cast(dict[str, object], value)
    config = config_from_json_value(record.get("experiment_config"))
    roots = {
        "prefix_initialization": config.prefix_initialization_root_seed_hex,
        "balanced_initialization": config.balanced_initialization_root_seed_hex,
        "training_panels": config.training_root_seed_hex,
        "evaluation_panels": config.evaluation_root_seed_hex,
    }
    return config, roots, f"explicit replay from {path.resolve()}"


def _fresh_config(
    *,
    training_examples: int,
    evaluation_examples: int,
) -> tuple[GF257NTTConfig, dict[str, str], str]:
    roots = fresh_named_seed_roots(ROOT_NAMES)
    return (
        GF257NTTConfig(
            prefix_initialization_root_seed_hex=roots["prefix_initialization"],
            balanced_initialization_root_seed_hex=roots["balanced_initialization"],
            training_root_seed_hex=roots["training_panels"],
            evaluation_root_seed_hex=roots["evaluation_panels"],
            training_examples_per_length=training_examples,
            evaluation_examples_per_length=evaluation_examples,
        ),
        roots,
        SEED_PROVENANCE,
    )


def derived_seeds(config: GF257NTTConfig) -> dict[str, object]:
    return {
        "prefix_initialization": config.prefix_initialization_seed,
        "balanced_initialization": config.balanced_initialization_seed,
        "training_panels": {
            str(length): derive_seed(
                config.training_root_seed_hex,
                f"local-identification/length-{length}",
            )
            for length in config.training_lengths
        },
        "evaluation_left_panels": {
            str(length): derive_seed(
                config.evaluation_root_seed_hex,
                f"left-operands/length-{length}",
            )
            for length in config.evaluation_lengths
        },
        "evaluation_right_panels": {
            str(length): derive_seed(
                config.evaluation_root_seed_hex,
                f"right-operands/length-{length}",
            )
            for length in config.evaluation_lengths
        },
    }


def snapshot_sources(output_root: Path, stamp: str) -> list[Path]:
    snapshots: list[Path] = []
    for source in SOURCE_PATHS:
        payload = source.read_bytes()
        relative = source.relative_to(ROOT).with_suffix("").as_posix().replace("/", "_")
        target = artifact_path(
            output_root,
            f"gf257_ntt_source_{relative}",
            stamp,
            payload,
            source.suffix,
        )
        atomic_write(target, payload)
        snapshots.append(target)
    return snapshots


def write_bundle(output_root: Path, stamp: str, members: list[Path]) -> Path:
    temporary = output_root / ".gf257_ntt_recurrence_bundle.partial"
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for member in members:
            archive.write(member, arcname=member.name)
    payload = temporary.read_bytes()
    target = artifact_path(
        output_root,
        "gf257_ntt_recurrence_bundle",
        stamp,
        payload,
        ".zip",
    )
    os.replace(temporary, target)
    return target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--training-examples", type=int, default=16)
    parser.add_argument("--evaluation-examples", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output_root = cast(Path, args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    commit = require_clean_tracked_worktree()
    replay = cast(Path | None, args.replay)
    if replay is None:
        config, roots, seed_provenance = _fresh_config(
            training_examples=cast(int, args.training_examples),
            evaluation_examples=cast(int, args.evaluation_examples),
        )
    else:
        config, roots, seed_provenance = _load_replay(replay)
    hashes = source_hashes()
    stamp = timestamp()
    start = {
        "format": "gf257_ntt_recurrence_start.v1",
        "author": AUTHOR,
        "status": "started",
        "experiment_config": asdict(config),
        "seed_roots": roots,
        "seed_provenance": seed_provenance,
        "derived_seeds": derived_seeds(config),
        "git_commit": commit,
        "source_hashes": hashes,
    }
    start_payload = _json_bytes(start)
    start_path = artifact_path(
        output_root,
        "gf257_ntt_recurrence_start",
        stamp,
        start_payload,
        ".json",
    )
    atomic_write(start_path, start_payload)
    print(
        json.dumps(
            {
                "event": "start",
                "seed_provenance": seed_provenance,
                "start_record": str(start_path),
            },
            sort_keys=True,
        ),
        flush=True,
    )

    identification_started = time.perf_counter()
    outcome = train_gf257_ntt(config)
    identification_seconds = time.perf_counter() - identification_started
    evaluation_started = time.perf_counter()
    evaluation = evaluate_gf257_ntt(outcome, config)
    evaluation_seconds = time.perf_counter() - evaluation_started
    result = {
        "format": "gf257_ntt_recurrence_result.v1",
        "author": AUTHOR,
        "status": "complete",
        "experiment_config": asdict(config),
        "treatment": {
            "field": "GF(257) canonical int64 residues",
            "primitive_generator": 3,
            "learned_object": "exact 2x2 local butterfly law",
            "twiddles_and_topology": "analytic radix-2 schedule",
            "identification": "exact finite-field linear solve",
            "held_out_physical_stages": list(
                range(config.trained_stage_count, config.maximum_stage_count)
            ),
        },
        "seed_roots": roots,
        "seed_provenance": seed_provenance,
        "derived_seeds": derived_seeds(config),
        "git_commit": commit,
        "source_hashes": hashes,
        "training": {
            "observation_counts": outcome.observation_counts,
            "exact_identification_wall_seconds": identification_seconds,
        },
        "evaluation": evaluation,
        "evaluation_wall_seconds": evaluation_seconds,
        "start_record": {
            "filename": start_path.name,
            "sha3_256": sha3_file(start_path),
        },
    }
    result_payload = _json_bytes(result)
    result_path = artifact_path(
        output_root,
        "gf257_ntt_recurrence_result",
        stamp,
        result_payload,
        ".json",
    )
    atomic_write(result_path, result_payload)
    snapshots = snapshot_sources(output_root, stamp)
    bundle = write_bundle(
        output_root,
        stamp,
        [*snapshots, start_path, result_path],
    )
    print(
        json.dumps(
            {
                "bundle": str(bundle),
                "result": str(result_path),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
