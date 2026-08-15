#!/usr/bin/env python3
"""Evaluate frozen learned full-adder arguments inside nested multiplication folds.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo

import torch

from phase_the_first.fold_multiplication_artifacts import (
    artifact_path,
    json_object,
    load_verified_source,
    sha3_bytes,
    sha3_file,
)
from phase_the_first.fold_multiplication_experiment import (
    FoldMultiplicationConfig,
    derive_seed,
    evaluate_source_models,
    evaluation_resource_accounting,
)
from phase_the_first.randomness import SEED_PROVENANCE, fresh_named_seed_roots

AUTHOR = "Carter Schonwald"
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_ROOT = ROOT / "runs/fold_multiplication"
SOURCE_MANIFEST = Path(__file__).resolve().with_name("source_runs.json")
UPSTREAM_VERIFIER = (
    ROOT
    / "experiments/phase_circuits/gradient_calculator/verify_balanced_recurrence.py"
)
SOURCE_FILES = (
    Path(__file__).resolve(),
    Path(__file__).resolve().with_name("verify.py"),
    Path(__file__).resolve().with_name("README.md"),
    SOURCE_MANIFEST,
    ROOT / "src/phase_the_first/fold_multiplication.py",
    ROOT / "src/phase_the_first/fold_multiplication_artifacts.py",
    ROOT / "src/phase_the_first/fold_multiplication_experiment.py",
    ROOT / "src/phase_the_first/phase_calculator.py",
    ROOT / "src/phase_the_first/phase_calculator_recurrence.py",
    ROOT / "src/phase_the_first/randomness.py",
    ROOT / "src/phase_the_first/artifact_verification.py",
    UPSTREAM_VERIFIER,
    ROOT / "tests/test_fold_multiplication.py",
)


@dataclass(frozen=True)
class SourceRun:
    label: str
    result_path: Path
    bundle_path: Path


def timestamp() -> str:
    return datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M%SNYC")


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
            f"tracked worktree must be clean before evaluation:\n{status}"
        )
    return git_text("rev-parse", "HEAD")


def source_hashes() -> dict[str, str]:
    return {str(source.relative_to(ROOT)): sha3_file(source) for source in SOURCE_FILES}


def snapshot_sources(output_root: Path, stamp: str) -> list[Path]:
    snapshots: list[Path] = []
    for source in SOURCE_FILES:
        payload = source.read_bytes()
        target = artifact_path(
            output_root,
            f"fold_multiplication_source_{source.stem}",
            stamp,
            sha3_bytes(payload),
            source.suffix,
        )
        atomic_write(target, payload)
        snapshots.append(target)
    return snapshots


def parse_source_manifest(path: Path) -> tuple[SourceRun, ...]:
    record = json_object(path.read_bytes(), label="source manifest")
    if record.get("format") != "fold_multiplication_source_runs.v1":
        raise ValueError("source manifest format differs")
    sources_value = record.get("sources")
    if not isinstance(sources_value, list):
        raise TypeError("source manifest sources must be a list")
    sources: list[SourceRun] = []
    for index, value in enumerate(cast(list[object], sources_value)):
        if not isinstance(value, dict):
            raise TypeError(f"source manifest entry {index} must be an object")
        item = cast(dict[str, object], value)
        if set(item) != {"label", "result", "bundle"}:
            raise ValueError(f"source manifest entry {index} fields differ")
        label = item["label"]
        result = item["result"]
        bundle = item["bundle"]
        if (
            not isinstance(label, str)
            or not isinstance(result, str)
            or not isinstance(bundle, str)
        ):
            raise TypeError(f"source manifest entry {index} fields must be strings")
        result_path = (ROOT / result).resolve()
        bundle_path = (ROOT / bundle).resolve()
        if not result_path.is_relative_to(ROOT) or not bundle_path.is_relative_to(ROOT):
            raise ValueError("source manifest paths must remain inside the repository")
        if not result_path.is_file() or not bundle_path.is_file():
            raise FileNotFoundError(f"source run artifacts are missing for {label}")
        sources.append(SourceRun(label, result_path, bundle_path))
    labels = [source.label for source in sources]
    if not sources or len(labels) != len(set(labels)):
        raise ValueError("source manifest labels must be nonempty and unique")
    return tuple(sources)


def write_start_record(
    config: FoldMultiplicationConfig,
    output_root: Path,
    stamp: str,
    commit: str,
    hashes: dict[str, str],
) -> Path:
    record = {
        "format": "fold_multiplication_start.v1",
        "author": AUTHOR,
        "status": "started",
        "experiment_config": asdict(config),
        "seed_roots": {"multiplication_evaluation": config.evaluation_root_seed_hex},
        "seed_provenance": SEED_PROVENANCE,
        "derived_seeds": {
            f"operand_pairs_width_{width}": derive_seed(
                config.evaluation_root_seed_hex,
                f"operand-pairs/width-{width}",
            )
            for width in config.sampled_widths
        },
        "git_commit": commit,
        "source_hashes": hashes,
    }
    payload = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode()
    target = artifact_path(
        output_root,
        "fold_multiplication_start",
        stamp,
        sha3_bytes(payload),
        ".json",
    )
    atomic_write(target, payload)
    return target


def write_bundle(
    output_root: Path,
    stamp: str,
    members: list[Path],
) -> Path:
    temporary = output_root / ".fold_multiplication_bundle.partial"
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for member in members:
            archive.write(member, arcname=member.name)
    target = artifact_path(
        output_root,
        "fold_multiplication_bundle",
        stamp,
        sha3_file(temporary),
        ".zip",
    )
    os.replace(temporary, target)
    return target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--sampled-pairs", type=int, default=4_096)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output_root = cast(Path, args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    commit = require_clean_tracked_worktree()
    sources = parse_source_manifest(SOURCE_MANIFEST)
    root = fresh_named_seed_roots(("multiplication_evaluation",))[
        "multiplication_evaluation"
    ]
    config = FoldMultiplicationConfig(
        evaluation_root_seed_hex=root,
        sampled_pairs_per_width=cast(int, args.sampled_pairs),
    )
    hashes = source_hashes()
    stamp = timestamp()
    start_record = write_start_record(config, output_root, stamp, commit, hashes)
    print(
        json.dumps(
            {
                "event": "start",
                "seed_provenance": SEED_PROVENANCE,
                "start_record": str(start_record),
            },
            sort_keys=True,
        ),
        flush=True,
    )

    source_records: list[dict[str, object]] = []
    evaluations: dict[str, object] = {}
    for source in sources:
        print(json.dumps({"event": "source_start", "source": source.label}), flush=True)
        models, source_record = load_verified_source(
            source.result_path,
            source.bundle_path,
            verifier_path=UPSTREAM_VERIFIER,
        )
        if source_record["source_maximum_width"] != 30:
            raise ValueError("source calculator bank must contain 30 positions")
        source_records.append(
            {
                "label": source.label,
                "manifest_result_path": str(source.result_path.relative_to(ROOT)),
                "manifest_bundle_path": str(source.bundle_path.relative_to(ROOT)),
                **source_record,
            }
        )
        evaluations[source.label] = evaluate_source_models(models, config)
        print(
            json.dumps({"event": "source_complete", "source": source.label}),
            flush=True,
        )

    start_payload = start_record.read_bytes()
    start = json_object(start_payload, label="start record")
    result: dict[str, object] = {
        "format": "fold_multiplication_result.v1",
        "author": AUTHOR,
        "status": "complete",
        "experiment_config": asdict(config),
        "seed_roots": start["seed_roots"],
        "seed_provenance": start["seed_provenance"],
        "derived_seeds": start["derived_seeds"],
        "git_commit": commit,
        "source_hashes": hashes,
        "learned_object": "frozen full-adder Fourier coefficient arguments",
        "supplied_structure": {
            "inner_fold": "ripple-carry addition over 2w bit positions",
            "outer_fold": "conditional shifted addition over w multiplier bits",
            "shift_gate_and_control": "analytic and unlearned",
        },
        "comparison_definition": {
            "shared": "one learned cell reused at every inner-fold position",
            "prefix_unshared": "fixed position bank with only training-prefix exposure",
            "balanced_independent": "fixed position bank trained under cyclic exposure",
            "balanced_cloned": "fixed position bank cloned and trained under cyclic exposure",
            "transported_shared": "shared learned arguments copied into fixed position storage",
        },
        "evaluation_resources": evaluation_resource_accounting(config),
        "source_runs": source_records,
        "evaluation": evaluations,
        "start_record": {
            "filename": start_record.name,
            "sha3_256": sha3_bytes(start_payload),
        },
    }
    result_payload = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
    result_path = artifact_path(
        output_root,
        "fold_multiplication_result",
        stamp,
        sha3_bytes(result_payload),
        ".json",
    )
    atomic_write(result_path, result_payload)
    snapshots = snapshot_sources(output_root, stamp)
    bundle = write_bundle(
        output_root,
        stamp,
        [
            *snapshots,
            start_record,
            result_path,
            *(source.bundle_path for source in sources),
        ],
    )
    print(
        json.dumps(
            {"bundle": str(bundle), "result": str(result_path)},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
