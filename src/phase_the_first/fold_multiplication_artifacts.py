"""Artifact loading for frozen calculator arguments used by fold experiments.

Author: Carter Schonwald
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import torch

from phase_the_first.phase_calculator_recurrence import (
    CalculatorCircuit,
    restricted_restore_models,
)


def sha3_bytes(payload: bytes) -> str:
    return hashlib.sha3_256(payload).hexdigest()


def sha3_file(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def json_object(payload: bytes, *, label: str) -> dict[str, object]:
    raw = cast(object, json.loads(payload.decode("utf-8")))
    if not isinstance(raw, dict):
        raise TypeError(f"{label} root must be a JSON object")
    return cast(dict[str, object], raw)


def artifact_path(
    root: Path,
    description: str,
    stamp: str,
    digest: str,
    suffix: str,
) -> Path:
    return root / f"{description}_v1_{stamp}_{digest[:12]}{suffix}"


def source_maximum_width(result: dict[str, object]) -> int:
    config_value = result.get("experiment_config")
    if not isinstance(config_value, dict):
        raise TypeError("source experiment config must be an object")
    config = cast(dict[str, object], config_value)
    exhaustive = config.get("exhaustive_width")
    sampled_value = config.get("sampled_widths")
    if not isinstance(exhaustive, int) or not isinstance(sampled_value, list):
        raise TypeError("source calculator widths are malformed")
    sampled = cast(list[object], sampled_value)
    if not sampled or any(not isinstance(width, int) for width in sampled):
        raise TypeError("source sampled widths must be nonempty integers")
    return max(exhaustive, *cast(list[int], sampled))


def verify_calculator_source(
    result_path: Path,
    bundle_path: Path,
    *,
    verifier_path: Path,
) -> dict[str, object]:
    completed = subprocess.run(
        (sys.executable, str(verifier_path), str(result_path), str(bundle_path)),
        check=True,
        capture_output=True,
        text=True,
    )
    return json_object(completed.stdout.encode(), label="calculator verification")


def load_verified_source(
    result_path: Path,
    bundle_path: Path,
    *,
    verifier_path: Path,
) -> tuple[dict[str, CalculatorCircuit], dict[str, object]]:
    verification = verify_calculator_source(
        result_path,
        bundle_path,
        verifier_path=verifier_path,
    )
    result_payload = result_path.read_bytes()
    result = json_object(result_payload, label="source calculator result")
    checkpoint_value = result.get("checkpoint")
    if not isinstance(checkpoint_value, dict):
        raise TypeError("source checkpoint record must be an object")
    checkpoint_record = cast(dict[str, object], checkpoint_value)
    checkpoint_name = checkpoint_record.get("filename")
    checkpoint_digest = checkpoint_record.get("sha3_256")
    if not isinstance(checkpoint_name, str) or not isinstance(checkpoint_digest, str):
        raise TypeError("source checkpoint identity must contain strings")
    checkpoint_path = result_path.with_name(checkpoint_name)
    if sha3_file(checkpoint_path) != checkpoint_digest:
        raise ValueError("source checkpoint digest differs")
    raw_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(raw_checkpoint, dict):
        raise TypeError("source checkpoint root must be a mapping")
    checkpoint = cast(dict[str, object], raw_checkpoint)
    if checkpoint.get("format") != (
        "phase_calculator_balanced_recurrence_checkpoint.v1"
    ):
        raise ValueError("source checkpoint format differs")
    maximum_width = source_maximum_width(result)
    models = restricted_restore_models(
        checkpoint.get("model_states"),
        maximum_width=maximum_width,
    )
    return models, {
        "source_result": {
            "filename": result_path.name,
            "sha3_256": sha3_bytes(result_payload),
        },
        "source_bundle": {
            "filename": bundle_path.name,
            "sha3_256": sha3_file(bundle_path),
        },
        "source_checkpoint": {
            "filename": checkpoint_name,
            "sha3_256": checkpoint_digest,
        },
        "source_git_commit": result.get("git_commit"),
        "source_seed_roots": result.get("seed_roots"),
        "source_experiment_config": result.get("experiment_config"),
        "source_maximum_width": maximum_width,
        "upstream_verification": verification,
    }
