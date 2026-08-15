#!/usr/bin/env python3
"""Independently verify typed six-of-64 result artifacts and their bundle.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path
from typing import cast

import torch

from phase_the_first.randomness import validate_seed_root_hex

ROOT = Path(__file__).resolve().parents[3]
ROOT_NAMES = {
    "dictionary",
    "training_data",
    "validation_data",
    "controller_probe_data",
    "evaluation_data",
    "training_initialization",
    "initial_support",
    "typed_controller",
    "random_controller",
    "scalar_controller",
    "diagnostics",
}
CONTENT_SUFFIX = re.compile(r"_([0-9a-f]{12})\.(json|pt|zip)$")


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
    return {
        cast(str, key): cast(str, item) for key, item in raw.items()
    }


def normalized_member(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def verify(result_path: Path, bundle_path: Path) -> dict[str, object]:
    result_path = result_path.resolve()
    bundle_path = bundle_path.resolve()
    result_payload = result_path.read_bytes()
    result_digest = sha3_bytes(result_payload)
    bundle_digest = sha3_file(bundle_path)
    verify_content_name(result_path, result_digest)
    verify_content_name(bundle_path, bundle_digest)
    result = json_object(result_payload, label="result")

    checkpoint_value = result.get("checkpoint")
    if not isinstance(checkpoint_value, dict):
        raise TypeError("result checkpoint record must be an object")
    checkpoint = cast(dict[str, object], checkpoint_value)
    checkpoint_name = checkpoint.get("filename")
    checkpoint_digest = checkpoint.get("sha3_256")
    if not isinstance(checkpoint_name, str) or not isinstance(
        checkpoint_digest, str
    ):
        raise TypeError("checkpoint filename and digest must be strings")
    checkpoint_path = result_path.with_name(checkpoint_name)
    measured_checkpoint_digest = sha3_file(checkpoint_path)
    if measured_checkpoint_digest != checkpoint_digest:
        raise ValueError("checkpoint digest does not match result record")
    verify_content_name(checkpoint_path, measured_checkpoint_digest)
    restricted = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    if not isinstance(restricted, dict):
        raise TypeError("restricted checkpoint root must be a dictionary")

    roots = string_mapping(result.get("seed_roots"), label="seed_roots")
    if set(roots) != ROOT_NAMES or len(set(roots.values())) != len(ROOT_NAMES):
        raise ValueError("result seed roots are missing, extra, or duplicated")
    for root in roots.values():
        validate_seed_root_hex(root)
    source_hashes = string_mapping(
        result.get("source_hashes"), label="source_hashes"
    )

    with zipfile.ZipFile(bundle_path, "r") as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"bundle CRC failure: {bad_member}")
        names = set(archive.namelist())
        result_member = normalized_member(result_path)
        checkpoint_member = normalized_member(checkpoint_path)
        if archive.read(result_member) != result_payload:
            raise ValueError("bundle result differs from individual result")
        if sha3_bytes(archive.read(checkpoint_member)) != checkpoint_digest:
            raise ValueError("bundle checkpoint differs from individual checkpoint")
        for source_name, expected_digest in source_hashes.items():
            member = source_name.replace("\\", "/")
            if member not in names:
                raise ValueError(f"bundle is missing source member: {member}")
            if sha3_bytes(archive.read(member)) != expected_digest:
                raise ValueError(f"bundle source digest mismatch: {member}")
        start_members = tuple(
            name
            for name in names
            if (
                "typed_six_of_64_start_v1_" in name
                or "typed_six_of_64_corrected_start_v1_" in name
            )
            and name.endswith(".json")
        )
        if len(start_members) != 1:
            raise ValueError("bundle must contain exactly one start record")
        start_payload = archive.read(start_members[0])
        start_digest = sha3_bytes(start_payload)
        verify_content_name(Path(start_members[0]), start_digest)
        start = json_object(start_payload, label="start record")

    for field in ("git_commit", "config", "seed_roots", "source_hashes"):
        if start.get(field) != result.get(field):
            raise ValueError(f"start/result mismatch for {field}")
    if start.get("status") != "started" or result.get("status") != "complete":
        raise ValueError("start/result lifecycle states are invalid")
    return {
        "verification": "passed",
        "result_sha3_256": result_digest,
        "checkpoint_sha3_256": checkpoint_digest,
        "bundle_sha3_256": bundle_digest,
        "bundle_members": len(names),
        "source_members": len(source_hashes),
        "named_seed_roots": len(roots),
        "restricted_checkpoint_load": "passed",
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
