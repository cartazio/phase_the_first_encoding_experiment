"""Independently regenerate and verify one GF(257) NTT recurrence artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from typing import cast

import torch

from phase_the_first.gf257_ntt_experiment import (
    config_from_json_value,
    derive_seed,
    evaluate_gf257_ntt,
    train_gf257_ntt,
)

ROOT = Path(__file__).resolve().parents[3]
ROOT_NAMES = (
    "prefix_initialization",
    "balanced_initialization",
    "training_panels",
    "evaluation_panels",
)
SOURCE_PATHS = (
    Path(__file__).resolve().with_name("run.py"),
    Path(__file__).resolve(),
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


def require_content_name(path: Path, digest: str) -> None:
    if not path.name.endswith(f"_{digest[:12]}{path.suffix}"):
        raise ValueError(f"content hash in artifact name differs: {path.name}")


def json_object(payload: bytes, *, label: str) -> dict[str, object]:
    value = cast(object, json.loads(payload))
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be a JSON object")
    return cast(dict[str, object], value)


def derived_seeds(config: object) -> dict[str, object]:
    parsed = config_from_json_value(config)
    return {
        "prefix_initialization": parsed.prefix_initialization_seed,
        "balanced_initialization": parsed.balanced_initialization_seed,
        "training_panels": {
            str(length): derive_seed(
                parsed.training_root_seed_hex,
                f"local-identification/length-{length}",
            )
            for length in parsed.training_lengths
        },
        "evaluation_left_panels": {
            str(length): derive_seed(
                parsed.evaluation_root_seed_hex,
                f"left-operands/length-{length}",
            )
            for length in parsed.evaluation_lengths
        },
        "evaluation_right_panels": {
            str(length): derive_seed(
                parsed.evaluation_root_seed_hex,
                f"right-operands/length-{length}",
            )
            for length in parsed.evaluation_lengths
        },
    }


def _normalized(value: object) -> object:
    return cast(object, json.loads(json.dumps(value, sort_keys=True)))


def _source_snapshot_name(source: Path, names: set[str], digest: str) -> str:
    relative = source.relative_to(ROOT).with_suffix("").as_posix().replace("/", "_")
    prefix = f"gf257_ntt_source_{relative}_v1_"
    matches = [
        name
        for name in names
        if name.startswith(prefix) and name.endswith(f"_{digest[:12]}{source.suffix}")
    ]
    if len(matches) != 1:
        raise ValueError(f"bundle source member differs for {source.relative_to(ROOT)}")
    return matches[0]


def verify(result_path: Path, bundle_path: Path) -> dict[str, object]:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result_path = result_path.resolve()
    bundle_path = bundle_path.resolve()
    result_payload = result_path.read_bytes()
    result_digest = sha3_bytes(result_payload)
    bundle_digest = sha3_file(bundle_path)
    require_content_name(result_path, result_digest)
    require_content_name(bundle_path, bundle_digest)
    result = json_object(result_payload, label="result")
    if result.get("format") != "gf257_ntt_recurrence_result.v1":
        raise ValueError("GF257 result format differs")
    if result.get("status") != "complete":
        raise ValueError("GF257 result lifecycle is incomplete")
    config_value = result.get("experiment_config")
    config = config_from_json_value(config_value)
    expected_roots = {
        "prefix_initialization": config.prefix_initialization_root_seed_hex,
        "balanced_initialization": config.balanced_initialization_root_seed_hex,
        "training_panels": config.training_root_seed_hex,
        "evaluation_panels": config.evaluation_root_seed_hex,
    }
    if result.get("seed_roots") != expected_roots:
        raise ValueError("GF257 result roots differ from its config")
    if result.get("derived_seeds") != derived_seeds(config_value):
        raise ValueError("GF257 derived seeds differ")

    source_hash_value = result.get("source_hashes")
    if not isinstance(source_hash_value, dict):
        raise TypeError("GF257 source_hashes must be an object")
    source_hashes = cast(dict[str, object], source_hash_value)
    expected_source_keys = {
        source.relative_to(ROOT).as_posix() for source in SOURCE_PATHS
    }
    if set(source_hashes) != expected_source_keys:
        raise ValueError("GF257 source set differs")
    for source in SOURCE_PATHS:
        relative = source.relative_to(ROOT).as_posix()
        if source_hashes[relative] != sha3_file(source):
            raise ValueError(f"current GF257 source digest differs: {relative}")

    start_value = result.get("start_record")
    if not isinstance(start_value, dict):
        raise TypeError("GF257 start_record must be an object")
    start_record = cast(dict[str, object], start_value)
    start_name = start_record.get("filename")
    start_digest = start_record.get("sha3_256")
    if not isinstance(start_name, str) or not isinstance(start_digest, str):
        raise TypeError("GF257 start record identity is malformed")
    start_path = result_path.with_name(start_name)
    start_payload = start_path.read_bytes()
    if sha3_bytes(start_payload) != start_digest:
        raise ValueError("GF257 start record digest differs")
    require_content_name(start_path, start_digest)
    start = json_object(start_payload, label="start record")
    if start.get("format") != "gf257_ntt_recurrence_start.v1":
        raise ValueError("GF257 start format differs")
    for field in (
        "author",
        "experiment_config",
        "seed_roots",
        "seed_provenance",
        "derived_seeds",
        "git_commit",
        "source_hashes",
    ):
        if start.get(field) != result.get(field):
            raise ValueError(f"GF257 start/result mismatch for {field}")

    outcome = train_gf257_ntt(config)
    regenerated_evaluation = _normalized(evaluate_gf257_ntt(outcome, config))
    if result.get("evaluation") != regenerated_evaluation:
        raise ValueError("GF257 regenerated evaluation differs")
    training_value = result.get("training")
    if not isinstance(training_value, dict):
        raise TypeError("GF257 training record must be an object")
    training = cast(dict[str, object], training_value)
    if training.get("observation_counts") != _normalized(outcome.observation_counts):
        raise ValueError("GF257 observation counts differ")

    with zipfile.ZipFile(bundle_path, "r") as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"GF257 bundle CRC failure: {bad_member}")
        names = set(archive.namelist())
        if archive.read(result_path.name) != result_payload:
            raise ValueError("bundled GF257 result differs")
        if archive.read(start_name) != start_payload:
            raise ValueError("bundled GF257 start record differs")
        for source in SOURCE_PATHS:
            relative = source.relative_to(ROOT).as_posix()
            digest = cast(str, source_hashes[relative])
            snapshot_name = _source_snapshot_name(source, names, digest)
            payload = archive.read(snapshot_name)
            if sha3_bytes(payload) != digest:
                raise ValueError(f"bundled GF257 source differs: {relative}")
        if len(names) != len(SOURCE_PATHS) + 2:
            raise ValueError("GF257 bundle member count differs")

    return {
        "status": "verified",
        "result_sha3_256": result_digest,
        "bundle_sha3_256": bundle_digest,
        "bundle_members": len(SOURCE_PATHS) + 2,
        "regenerated_evaluation": "exact match",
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
