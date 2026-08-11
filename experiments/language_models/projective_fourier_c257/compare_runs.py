#!/usr/bin/env python3
"""Validate and archive a matched base-versus-Block-AttnRes comparison.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, cast
from zoneinfo import ZoneInfo

AUTHOR = "Carter Schonwald"
FORMAT = "projective_fourier_c257_run_comparison.v1"
ARM_FIELD = "block_attn_res"


def sha3_file(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON at {path}:{line_number}") from error
            if not isinstance(record, dict):
                raise TypeError(f"record at {path}:{line_number} is not an object")
            records.append(cast(dict[str, Any], record))
    if not records or records[0].get("event") != "start":
        raise ValueError(f"{path} lacks a leading start record")
    if records[-1].get("event") != "complete":
        raise ValueError(f"{path} is not complete")
    return records


def measurements(records: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    for record in records:
        if record.get("event") != "measurement":
            continue
        step = record.get("step")
        if not isinstance(step, int) or step in result:
            raise ValueError("measurement steps must be unique integers")
        result[step] = record
    if not result:
        raise ValueError("run has no measurements")
    return result


def validate_match(
    base_records: list[dict[str, Any]], candidate_records: list[dict[str, Any]]
) -> None:
    base = base_records[0]
    candidate = candidate_records[0]
    for key in (
        "architecture_key",
        "architecture_schema_version",
        "corpus_content_hash",
        "spans_content_hash",
        "precision",
        "git_commit",
        "critical_source_sha3_256",
        "training_exposure",
    ):
        if base.get(key) != candidate.get(key):
            raise ValueError(f"runs differ in matched field {key!r}")
    base_config = dict(cast(dict[str, Any], base["config"]))
    candidate_config = dict(cast(dict[str, Any], candidate["config"]))
    if base_config.pop(ARM_FIELD, None) is not False:
        raise ValueError("base run must disable Block AttnRes")
    if candidate_config.pop(ARM_FIELD, None) is not True:
        raise ValueError("candidate run must enable Block AttnRes")
    if base_config != candidate_config:
        raise ValueError("run configurations differ outside the declared arm")
    if base.get("compile", {}).get("enabled") is not False:
        raise ValueError("base comparison run must be eager")
    if candidate.get("compile", {}).get("enabled") is not False:
        raise ValueError("candidate comparison run must be eager")
    if measurements(base_records).keys() != measurements(candidate_records).keys():
        raise ValueError("runs do not have identical measurement steps")


def metric(record: dict[str, Any], key: str) -> float:
    value = record.get(key)
    if not isinstance(value, int | float):
        raise TypeError(f"final measurement lacks numeric metric {key!r}")
    return float(value)


def build_report(
    base_path: Path,
    candidate_path: Path,
    base_records: list[dict[str, Any]],
    candidate_records: list[dict[str, Any]],
    timestamp: str,
) -> dict[str, Any]:
    validate_match(base_records, candidate_records)
    base_measurements = measurements(base_records)
    candidate_measurements = measurements(candidate_records)
    final_step = max(base_measurements)
    base_final = base_measurements[final_step]
    candidate_final = candidate_measurements[final_step]
    metric_keys = (
        "bpb/train",
        "bpb/validation_iid",
        "bpb/validation_ood",
        "performance/steady_targets_per_second",
        "performance/peak_memory_reserved_gib",
        "performance/update_seconds",
        "regularization/radial_group_l1",
        "regularization/depth_query_l1",
    )
    final: dict[str, dict[str, float]] = {}
    for key in metric_keys:
        base_value = metric(base_final, key)
        candidate_value = metric(candidate_final, key)
        final[key] = {
            "base": base_value,
            "block_attn_res": candidate_value,
            "delta_candidate_minus_base": candidate_value - base_value,
        }
    trajectory = [
        {
            "step": step,
            "base_train_bpb": metric(base_measurements[step], "bpb/train"),
            "block_attn_res_train_bpb": metric(
                candidate_measurements[step], "bpb/train"
            ),
            "delta_candidate_minus_base": metric(
                candidate_measurements[step], "bpb/train"
            )
            - metric(base_measurements[step], "bpb/train"),
            "block_attn_res_depth_query_l1": metric(
                candidate_measurements[step], "regularization/depth_query_l1"
            ),
        }
        for step in sorted(base_measurements)
    ]
    return {
        "format": FORMAT,
        "author": AUTHOR,
        "created_at": timestamp,
        "interpretation": (
            "single-seed candidate evidence; replication is required before a win claim"
        ),
        "matched_fields": {
            "git_commit": base_records[0]["git_commit"],
            "config_except": ARM_FIELD,
            "measurement_steps": sorted(base_measurements),
        },
        "inputs": {
            "base": {
                "name": base_path.name,
                "sha3_256": sha3_file(base_path),
                "checkpoint": base_records[-1]["checkpoint"],
                "checkpoint_sha3_256": base_records[-1]["checkpoint_sha3_256"],
            },
            "block_attn_res": {
                "name": candidate_path.name,
                "sha3_256": sha3_file(candidate_path),
                "checkpoint": candidate_records[-1]["checkpoint"],
                "checkpoint_sha3_256": candidate_records[-1][
                    "checkpoint_sha3_256"
                ],
            },
        },
        "final_step": final_step,
        "final_metrics": final,
        "trajectory": trajectory,
    }


def atomic_write(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.partial")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--block-attn-res", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    arguments = parser.parse_args()
    base_path = cast(Path, arguments.base).resolve()
    candidate_path = cast(Path, arguments.block_attn_res).resolve()
    output_directory = cast(Path, arguments.output_directory).resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(ZoneInfo("America/New_York")).strftime(
        "%Y%m%dT%H%M00NYC"
    )
    report = build_report(
        base_path,
        candidate_path,
        load_jsonl(base_path),
        load_jsonl(candidate_path),
        timestamp,
    )
    payload = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    report_hash = hashlib.sha3_256(payload).hexdigest()
    report_path = output_directory / (
        f"projective_c257_block_attnres_comparison_v1_{timestamp}_"
        f"{report_hash[:12]}.json"
    )
    atomic_write(report_path, payload)

    temporary_bundle = output_directory / ".comparison_bundle.partial"
    with zipfile.ZipFile(
        temporary_bundle, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for path in (Path(__file__).resolve(), base_path, candidate_path, report_path):
            archive.write(path, arcname=path.name)
    bundle_hash = sha3_file(temporary_bundle)
    bundle_path = output_directory / (
        f"projective_c257_block_attnres_comparison_bundle_v1_{timestamp}_"
        f"{bundle_hash[:12]}.zip"
    )
    os.replace(temporary_bundle, bundle_path)
    print(
        json.dumps(
            {
                "report": str(report_path),
                "report_sha3_256": report_hash,
                "bundle": str(bundle_path),
                "bundle_sha3_256": bundle_hash,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
