#!/usr/bin/env python3
"""Verify and exactly regenerate a frozen-argument fold multiplication run.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import io
import json
import tempfile
import zipfile
from pathlib import Path
from typing import cast

import torch

from phase_the_first.artifact_verification import require_semantic_match
from phase_the_first.fold_multiplication_artifacts import (
    artifact_path,
    json_object,
    load_verified_source,
    sha3_bytes,
    sha3_file,
)
from phase_the_first.fold_multiplication_experiment import (
    config_from_json_value,
    derive_seed,
    evaluate_source_models,
    evaluation_resource_accounting,
)
from phase_the_first.randomness import SEED_PROVENANCE, validate_seed_root_hex

ROOT = Path(__file__).resolve().parents[3]
UPSTREAM_VERIFIER = (
    ROOT
    / "experiments/phase_circuits/gradient_calculator/verify_balanced_recurrence.py"
)


def string_mapping(value: object, *, label: str) -> dict[str, str]:
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be a JSON object")
    raw = cast(dict[object, object], value)
    if any(
        not isinstance(key, str) or not isinstance(item, str)
        for key, item in raw.items()
    ):
        raise TypeError(f"{label} keys and values must be strings")
    return {cast(str, key): cast(str, item) for key, item in raw.items()}


def named_file_record(value: object, *, label: str) -> tuple[str, str]:
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be an object")
    record = cast(dict[str, object], value)
    filename = record.get("filename")
    digest = record.get("sha3_256")
    if not isinstance(filename, str) or not isinstance(digest, str):
        raise TypeError(f"{label} filename and digest must be strings")
    if Path(filename).name != filename:
        raise ValueError(f"{label} filename must be a basename")
    return filename, digest


def materialize_source_bundle(
    payload: bytes,
    source_record: dict[str, object],
    temporary_root: Path,
) -> tuple[Path, Path]:
    result_name, result_digest = named_file_record(
        source_record.get("source_result"),
        label="source result",
    )
    checkpoint_name, checkpoint_digest = named_file_record(
        source_record.get("source_checkpoint"),
        label="source checkpoint",
    )
    bundle_name, _ = named_file_record(
        source_record.get("source_bundle"),
        label="source bundle",
    )
    bundle_path = temporary_root / bundle_name
    bundle_path.write_bytes(payload)
    with zipfile.ZipFile(io.BytesIO(payload), "r") as archive:
        if archive.testzip() is not None:
            raise ValueError("nested source bundle CRC failure")
        result_payload = archive.read(result_name)
        checkpoint_payload = archive.read(checkpoint_name)
        if sha3_bytes(result_payload) != result_digest:
            raise ValueError("nested source result digest differs")
        if sha3_bytes(checkpoint_payload) != checkpoint_digest:
            raise ValueError("nested source checkpoint digest differs")
        result = json_object(result_payload, label="nested source result")
        start_name, start_digest = named_file_record(
            result.get("start_record"),
            label="nested source start record",
        )
        start_payload = archive.read(start_name)
        if sha3_bytes(start_payload) != start_digest:
            raise ValueError("nested source start digest differs")
    result_path = temporary_root / result_name
    result_path.write_bytes(result_payload)
    (temporary_root / checkpoint_name).write_bytes(checkpoint_payload)
    (temporary_root / start_name).write_bytes(start_payload)
    return result_path, bundle_path


def verify(result_path: Path, bundle_path: Path) -> dict[str, object]:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result_path = result_path.resolve()
    bundle_path = bundle_path.resolve()
    result_payload = result_path.read_bytes()
    result_digest = sha3_bytes(result_payload)
    bundle_digest = sha3_file(bundle_path)
    expected_result_path = artifact_path(
        result_path.parent,
        "fold_multiplication_result",
        result_path.name.split("_v1_", maxsplit=1)[1].split("_", maxsplit=1)[0],
        result_digest,
        ".json",
    )
    if expected_result_path.name != result_path.name:
        raise ValueError("result content-addressed name differs")
    if not bundle_path.name.endswith(f"_{bundle_digest[:12]}.zip"):
        raise ValueError("bundle content-addressed name differs")
    result = json_object(result_payload, label="result")
    if result.get("format") != "fold_multiplication_result.v1":
        raise ValueError("result format differs")
    if result.get("status") != "complete":
        raise ValueError("result lifecycle is incomplete")
    config = config_from_json_value(result.get("experiment_config"))
    roots = string_mapping(result.get("seed_roots"), label="seed_roots")
    expected_roots = {"multiplication_evaluation": config.evaluation_root_seed_hex}
    if roots != expected_roots:
        raise ValueError("result roots differ from experiment config")
    validate_seed_root_hex(config.evaluation_root_seed_hex)
    if result.get("seed_provenance") != SEED_PROVENANCE:
        raise ValueError("seed provenance differs")
    expected_derived = {
        f"operand_pairs_width_{width}": derive_seed(
            config.evaluation_root_seed_hex,
            f"operand-pairs/width-{width}",
        )
        for width in config.sampled_widths
    }
    require_semantic_match(
        result.get("derived_seeds"),
        expected_derived,
        label="derived_seeds",
    )
    require_semantic_match(
        result.get("evaluation_resources"),
        evaluation_resource_accounting(config),
        label="evaluation_resources",
    )
    source_hashes = string_mapping(result.get("source_hashes"), label="source_hashes")

    start_name, start_digest = named_file_record(
        result.get("start_record"),
        label="start record",
    )
    start_path = result_path.with_name(start_name)
    start_payload = start_path.read_bytes()
    if sha3_bytes(start_payload) != start_digest:
        raise ValueError("start record digest differs")
    start = json_object(start_payload, label="start record")
    if start.get("format") != "fold_multiplication_start.v1":
        raise ValueError("start record format differs")
    if start.get("status") != "started":
        raise ValueError("start record lifecycle differs")
    for name in (
        "experiment_config",
        "seed_roots",
        "seed_provenance",
        "derived_seeds",
        "git_commit",
        "source_hashes",
    ):
        if start.get(name) != result.get(name):
            raise ValueError(f"start/result mismatch for {name}")

    source_runs_value = result.get("source_runs")
    if not isinstance(source_runs_value, list):
        raise TypeError("source_runs must be a list")
    source_runs = cast(list[object], source_runs_value)
    expected_evaluation: dict[str, object] = {}
    input_bundle_names: set[str] = set()
    with zipfile.ZipFile(bundle_path, "r") as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"bundle CRC failure: {bad_member}")
        names = set(archive.namelist())
        if archive.read(result_path.name) != result_payload:
            raise ValueError("bundled result differs from individual result")
        if archive.read(start_name) != start_payload:
            raise ValueError("bundled start differs from individual start")
        for source_value in source_runs:
            if not isinstance(source_value, dict):
                raise TypeError("source run record must be an object")
            source_record = cast(dict[str, object], source_value)
            label = source_record.get("label")
            if not isinstance(label, str) or label in expected_evaluation:
                raise ValueError("source run labels must be unique strings")
            bundle_name, expected_bundle_digest = named_file_record(
                source_record.get("source_bundle"),
                label=f"{label} source bundle",
            )
            nested_payload = archive.read(bundle_name)
            if sha3_bytes(nested_payload) != expected_bundle_digest:
                raise ValueError(f"{label} bundled source digest differs")
            input_bundle_names.add(bundle_name)
            with tempfile.TemporaryDirectory() as temporary:
                source_result_path, source_bundle_path = materialize_source_bundle(
                    nested_payload,
                    source_record,
                    Path(temporary),
                )
                models, regenerated_record = load_verified_source(
                    source_result_path,
                    source_bundle_path,
                    verifier_path=UPSTREAM_VERIFIER,
                )
                for name in (
                    "source_result",
                    "source_bundle",
                    "source_checkpoint",
                    "source_git_commit",
                    "source_seed_roots",
                    "source_experiment_config",
                    "source_maximum_width",
                    "upstream_verification",
                ):
                    require_semantic_match(
                        source_record.get(name),
                        regenerated_record.get(name),
                        label=f"source_runs.{label}.{name}",
                    )
                expected_evaluation[label] = evaluate_source_models(models, config)
        for source_name, expected_digest in source_hashes.items():
            source = Path(source_name)
            prefix = f"fold_multiplication_source_{source.stem}_v1_"
            candidates = tuple(
                name
                for name in names
                if name.startswith(prefix) and name.endswith(source.suffix)
            )
            if len(candidates) != 1:
                raise ValueError(f"bundle source snapshot count differs: {source_name}")
            payload = archive.read(candidates[0])
            if sha3_bytes(payload) != expected_digest:
                raise ValueError(f"bundle source digest differs: {source_name}")
        if not input_bundle_names.issubset(names):
            raise ValueError("bundle is missing a source run bundle")

    require_semantic_match(
        result.get("evaluation"),
        expected_evaluation,
        label="evaluation",
    )
    return {
        "verification": "passed",
        "result_sha3_256": result_digest,
        "bundle_sha3_256": bundle_digest,
        "source_runs": len(source_runs),
        "source_snapshots": len(source_hashes),
        "nested_upstream_verification": "passed",
        "multiplication_semantic_recomputation": "passed",
        "start_result_identity": "passed",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("bundle", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = verify(cast(Path, args.result), cast(Path, args.bundle))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
