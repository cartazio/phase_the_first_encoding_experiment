#!/usr/bin/env python3
"""Verify Fourier recurrence artifacts and recompute checkpoint semantics.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import cast

import torch

from phase_the_first.artifact_verification import require_semantic_match
from phase_the_first.fourier_recurrence_experiment import (
    ROOT_NAMES,
    config_from_json_value,
    derive_seed,
    evaluate_fourier_models,
    resource_accounting,
    restore_fourier_models,
)
from phase_the_first.randomness import validate_seed_root_hex

CONTENT_SUFFIX = re.compile(r"_([0-9a-f]{12})\.(json|pt|py|md|zip)$")


def sha3_bytes(payload: bytes) -> str:
    return hashlib.sha3_256(payload).hexdigest()


def sha3_file(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_content_name(path: Path, digest: str) -> None:
    match = CONTENT_SUFFIX.search(path.name)
    if match is None or match.group(1) != digest[:12]:
        raise ValueError(f"content-address suffix mismatch: {path}")


def json_object(payload: bytes, *, label: str) -> dict[str, object]:
    raw = cast(object, json.loads(payload.decode("utf-8")))
    if not isinstance(raw, dict):
        raise TypeError(f"{label} root must be a JSON object")
    return cast(dict[str, object], raw)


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


def expected_derived_seeds(config: object) -> dict[str, object]:
    typed = config_from_json_value(config)
    return {
        "shared_core": typed.shared_initialization_seed,
        "stagewise_bank": typed.stagewise_initialization_seed,
        "training_panels": {
            str(length): derive_seed(
                typed.training_root_seed_hex,
                f"training-input/length-{length}",
            )
            for length in typed.training_lengths
        },
        "evaluation_left": {
            str(length): derive_seed(
                typed.evaluation_root_seed_hex,
                f"evaluation-left/length-{length}",
            )
            for length in typed.evaluation_lengths
        },
        "evaluation_right": {
            str(length): derive_seed(
                typed.evaluation_root_seed_hex,
                f"evaluation-right/length-{length}",
            )
            for length in typed.evaluation_lengths
        },
    }


def verify(result_path: Path, bundle_path: Path) -> dict[str, object]:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result_path = result_path.resolve()
    bundle_path = bundle_path.resolve()
    result_payload = result_path.read_bytes()
    result_digest = sha3_bytes(result_payload)
    bundle_digest = sha3_file(bundle_path)
    verify_content_name(result_path, result_digest)
    verify_content_name(bundle_path, bundle_digest)
    result = json_object(result_payload, label="result")
    if result.get("format") != "factored_complex_fourier_recurrence_result.v1":
        raise ValueError("Fourier result format differs")
    if result.get("status") != "complete":
        raise ValueError("Fourier result lifecycle is incomplete")
    config = config_from_json_value(result.get("experiment_config"))
    roots = string_mapping(result.get("seed_roots"), label="seed_roots")
    if set(roots) != set(ROOT_NAMES):
        raise ValueError("Fourier result roots use an unknown schema")
    expected_roots = {
        "model_initialization": config.initialization_root_seed_hex,
        "training_panels": config.training_root_seed_hex,
        "evaluation_panels": config.evaluation_root_seed_hex,
    }
    if roots != expected_roots:
        raise ValueError("Fourier result roots differ from config")
    for root in roots.values():
        validate_seed_root_hex(root)
    require_semantic_match(
        result.get("derived_seeds"),
        expected_derived_seeds(result.get("experiment_config")),
        label="derived_seeds",
    )
    require_semantic_match(
        result.get("resource_accounting"),
        resource_accounting(config),
        label="resource_accounting",
    )
    source_hashes = string_mapping(result.get("source_hashes"), label="source_hashes")

    checkpoint_value = result.get("checkpoint")
    if not isinstance(checkpoint_value, dict):
        raise TypeError("Fourier result checkpoint record must be an object")
    checkpoint_record = cast(dict[str, object], checkpoint_value)
    checkpoint_name = checkpoint_record.get("filename")
    checkpoint_digest = checkpoint_record.get("sha3_256")
    if not isinstance(checkpoint_name, str) or not isinstance(checkpoint_digest, str):
        raise TypeError("Fourier checkpoint filename and digest must be strings")
    checkpoint_path = result_path.with_name(checkpoint_name)
    if sha3_file(checkpoint_path) != checkpoint_digest:
        raise ValueError("Fourier checkpoint digest differs from result")
    verify_content_name(checkpoint_path, checkpoint_digest)
    raw_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(raw_checkpoint, dict):
        raise TypeError("Fourier checkpoint root must be a mapping")
    checkpoint = cast(dict[str, object], raw_checkpoint)
    if checkpoint.get("format") != "factored_complex_fourier_recurrence_checkpoint.v1":
        raise ValueError("Fourier checkpoint format differs")
    if checkpoint.get("experiment_config") != asdict(config):
        raise ValueError("Fourier checkpoint config differs from result")
    for name in ("git_commit", "source_hashes", "seed_provenance"):
        if checkpoint.get(name) != result.get(name):
            raise ValueError(f"Fourier checkpoint/result mismatch for {name}")
    models = restore_fourier_models(
        checkpoint.get("model_states"),
        maximum_stage_count=config.maximum_stage_count,
    )
    recomputed_evaluation = evaluate_fourier_models(models, config)
    require_semantic_match(
        result.get("evaluation"),
        recomputed_evaluation,
        label="evaluation",
        relative_tolerance=2.0e-6,
        absolute_tolerance=1.0e-7,
    )

    start_value = result.get("start_record")
    if not isinstance(start_value, dict):
        raise TypeError("Fourier result start record must be an object")
    start_record = cast(dict[str, object], start_value)
    start_name = start_record.get("filename")
    start_digest = start_record.get("sha3_256")
    if not isinstance(start_name, str) or not isinstance(start_digest, str):
        raise TypeError("Fourier start filename and digest must be strings")
    start_path = result_path.with_name(start_name)
    start_payload = start_path.read_bytes()
    if sha3_bytes(start_payload) != start_digest:
        raise ValueError("Fourier start digest differs from result")
    verify_content_name(start_path, start_digest)
    start = json_object(start_payload, label="start")
    if start.get("status") != "started":
        raise ValueError("Fourier start lifecycle differs")
    for name in (
        "experiment_config",
        "seed_roots",
        "derived_seeds",
        "seed_provenance",
        "git_commit",
        "source_hashes",
    ):
        if start.get(name) != result.get(name):
            raise ValueError(f"Fourier start/result mismatch for {name}")

    with zipfile.ZipFile(bundle_path, "r") as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"Fourier bundle CRC failure: {bad_member}")
        names = set(archive.namelist())
        if archive.read(result_path.name) != result_payload:
            raise ValueError("bundled Fourier result differs")
        if sha3_bytes(archive.read(checkpoint_name)) != checkpoint_digest:
            raise ValueError("bundled Fourier checkpoint differs")
        if archive.read(start_name) != start_payload:
            raise ValueError("bundled Fourier start differs")
        for source_name, expected_digest in source_hashes.items():
            source = Path(source_name)
            prefix = f"fourier_recurrence_source_{source.stem}_v1_"
            candidates = tuple(
                name
                for name in names
                if name.startswith(prefix) and name.endswith(source.suffix)
            )
            if len(candidates) != 1:
                raise ValueError(f"Fourier bundle source count differs: {source_name}")
            payload = archive.read(candidates[0])
            if sha3_bytes(payload) != expected_digest:
                raise ValueError(f"Fourier bundle source digest differs: {source_name}")
            verify_content_name(Path(candidates[0]), expected_digest)
    return {
        "verification": "passed",
        "checkpoint_semantic_recomputation": "passed",
        "result_sha3_256": result_digest,
        "checkpoint_sha3_256": checkpoint_digest,
        "bundle_sha3_256": bundle_digest,
        "bundle_members": len(names),
        "source_members": len(source_hashes),
        "named_seed_roots": len(roots),
        "restored_model_count": len(models),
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
