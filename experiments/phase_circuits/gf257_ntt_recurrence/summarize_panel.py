# pyright: strict

"""Regenerate, verify, and summarize the exact GF(257) fresh-root panel.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from datetime import datetime
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo

from verify import verify

AUTHOR = "Carter Schonwald"
LENGTHS = (2, 4, 8, 16, 32, 64, 128, 256)
PRIMARY_ARMS = ("exact_analytic", "shared_inferred", "transported_shared")
NEGATIVE_ARMS = ("prefix_stagewise", "balanced_seen_stagewise")
ROOT_NAMES = {
    "prefix_initialization",
    "balanced_initialization",
    "training_panels",
    "evaluation_panels",
}


def _mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be an object")
    candidate = cast(dict[object, object], value)
    if not all(isinstance(key, str) for key in candidate):
        raise TypeError(f"{label} must have string keys")
    return cast(dict[str, object], candidate)


def _sequence(value: object, label: str) -> list[object]:
    if not isinstance(value, list):
        raise TypeError(f"{label} must be an array")
    return cast(list[object], value)


def _string(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string")
    return value


def _integer(value: object, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{label} must be an integer")
    return value


def _number(value: object, label: str) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise TypeError(f"{label} must be numeric")
    return float(value)


def _boolean(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{label} must be boolean")
    return value


def _sha3_file(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _require_content_name(path: Path) -> str:
    digest = _sha3_file(path)
    if not path.name.endswith(f"_{digest[:12]}{path.suffix}"):
        raise ValueError(f"content-address mismatch: {path}")
    return digest


def _load_json(path: Path, label: str) -> dict[str, object]:
    return _mapping(cast(object, json.loads(path.read_text(encoding="utf-8"))), label)


def _metric_all_exact(value: object, label: str) -> bool:
    return _boolean(_mapping(value, label).get("all_exact"), f"{label}.all_exact")


def _arm_summary(result: dict[str, object], arm_name: str) -> dict[str, object]:
    evaluation = _mapping(result.get("evaluation"), "result.evaluation")
    arm = _mapping(evaluation.get(arm_name), f"evaluation.{arm_name}")
    lengths = _mapping(arm.get("lengths"), f"evaluation.{arm_name}.lengths")
    first_bad_length: int | None = None
    for length in LENGTHS:
        record = _mapping(lengths.get(str(length)), f"{arm_name}.lengths.{length}")
        if not _boolean(record.get("all_laws_exact"), f"{arm_name}.{length}.exact"):
            first_bad_length = length
            break

    length_32 = _mapping(lengths.get("32"), f"{arm_name}.lengths.32")
    stages = _sequence(length_32.get("stagewise_forward"), f"{arm_name}.stages.32")
    first_bad_stage: int | None = None
    for stage, measurement_value in enumerate(stages):
        measurement = _mapping(measurement_value, f"{arm_name}.stage.{stage}")
        if _integer(
            measurement.get("mismatched_values"),
            f"{arm_name}.stage.{stage}.mismatched_values",
        ):
            first_bad_stage = stage
            break

    length_256 = _mapping(lengths.get("256"), f"{arm_name}.lengths.256")
    coefficients = _mapping(arm.get("coefficients"), f"{arm_name}.coefficients")
    exact_flags = [
        _boolean(value, f"{arm_name}.exact_core_by_stage")
        for value in _sequence(
            coefficients.get("exact_core_by_stage"),
            f"{arm_name}.exact_core_by_stage",
        )
    ]
    coefficient_values = _sequence(
        coefficients.get("coefficients_by_stage"),
        f"{arm_name}.coefficients_by_stage",
    )
    return {
        "all_laws_exact": _boolean(
            arm.get("all_laws_exact"), f"{arm_name}.all_laws_exact"
        ),
        "first_bad_length": first_bad_length,
        "first_bad_stage_at_length_32": first_bad_stage,
        "roundtrip_length_256_exact": _metric_all_exact(
            length_256.get("roundtrip"), f"{arm_name}.roundtrip.256"
        ),
        "forward_length_256_exact": _metric_all_exact(
            length_256.get("forward_vs_direct"), f"{arm_name}.forward.256"
        ),
        "exact_core_by_stage": exact_flags,
        "coefficients_by_stage": coefficient_values,
        "local_observations_by_stage": arm.get("local_observations_by_stage"),
    }


def _validate_cell_laws(arms: dict[str, dict[str, object]]) -> None:
    for name in PRIMARY_ARMS:
        arm = arms[name]
        if arm["all_laws_exact"] is not True:
            raise ValueError(f"primary GF257 arm is not exact: {name}")
        if arm["exact_core_by_stage"] != [True] * 8:
            raise ValueError(f"primary GF257 coefficients differ: {name}")
    for name in NEGATIVE_ARMS:
        arm = arms[name]
        if arm["first_bad_length"] != 32:
            raise ValueError(f"GF257 negative control failure length differs: {name}")
        if arm["first_bad_stage_at_length_32"] != 4:
            raise ValueError(f"GF257 negative control failure stage differs: {name}")
        if arm["roundtrip_length_256_exact"] is not True:
            raise ValueError(f"GF257 negative control roundtrip differs: {name}")
        if arm["exact_core_by_stage"] != [True] * 4 + [False] * 4:
            raise ValueError(
                f"GF257 negative control exposure boundary differs: {name}"
            )


def summarize(panel_start_path: Path, completion_path: Path) -> dict[str, object]:
    panel_start_path = panel_start_path.resolve(strict=True)
    completion_path = completion_path.resolve(strict=True)
    panel_digest = _require_content_name(panel_start_path)
    completion_digest = _require_content_name(completion_path)
    panel = _load_json(panel_start_path, "panel start")
    completion = _load_json(completion_path, "panel completion")
    if panel.get("schema") != "gf257_ntt_fresh_root_panel_start.v1":
        raise ValueError("GF257 panel-start schema differs")
    if completion.get("schema") != "gf257_ntt_fresh_root_panel_completion.v1":
        raise ValueError("GF257 panel-completion schema differs")
    if panel.get("author") != AUTHOR or completion.get("author") != AUTHOR:
        raise ValueError("GF257 panel author differs")
    commit = _string(panel.get("git_commit"), "panel git_commit")
    if completion.get("git_commit") != commit:
        raise ValueError("GF257 panel commit differs")
    if completion.get("panel_start") != panel_start_path.name:
        raise ValueError("GF257 completion references another panel start")
    replicates = _integer(panel.get("replicates"), "panel replicates")
    if replicates != 3:
        raise ValueError("GF257 panel replicate count differs from frozen treatment")
    cells_value = _sequence(completion.get("cells"), "completion.cells")
    if len(cells_value) != replicates:
        raise ValueError("GF257 completion cell count differs")

    all_roots: set[str] = set()
    cells: list[dict[str, object]] = []
    heldout_signatures: set[str] = set()
    identification_seconds: list[float] = []
    evaluation_seconds: list[float] = []
    for expected_replicate, cell_value in enumerate(cells_value):
        cell = _mapping(cell_value, f"cell {expected_replicate}")
        if _integer(cell.get("replicate"), "cell.replicate") != expected_replicate:
            raise ValueError("GF257 panel replicate order differs")
        result_path = completion_path.parent / _string(cell.get("result"), "result")
        bundle_path = completion_path.parent / _string(cell.get("bundle"), "bundle")
        report = verify(result_path, bundle_path)
        if report != cell.get("verifier_report"):
            raise ValueError("GF257 stored verifier report differs")
        result = _load_json(result_path, f"result {expected_replicate}")
        if result.get("git_commit") != commit:
            raise ValueError("GF257 result commit differs from panel")
        config = _mapping(result.get("experiment_config"), "result config")
        if _integer(
            config.get("training_examples_per_length"), "training examples"
        ) != _integer(panel.get("training_examples_per_length"), "panel training"):
            raise ValueError("GF257 training panel size differs")
        if _integer(
            config.get("evaluation_examples_per_length"), "evaluation examples"
        ) != _integer(panel.get("evaluation_examples_per_length"), "panel evaluation"):
            raise ValueError("GF257 evaluation panel size differs")
        if config.get("training_lengths") != panel.get("training_lengths"):
            raise ValueError("GF257 training lengths differ")
        if config.get("evaluation_lengths") != panel.get("evaluation_lengths"):
            raise ValueError("GF257 evaluation lengths differ")
        roots = _mapping(result.get("seed_roots"), "result roots")
        if set(roots) != ROOT_NAMES or roots != cell.get("seed_roots"):
            raise ValueError("GF257 cell roots differ")
        root_strings = [_string(root, "root") for root in roots.values()]
        if not all_roots.isdisjoint(root_strings):
            raise ValueError("GF257 roots repeat across cells")
        all_roots.update(root_strings)

        arms = {
            name: _arm_summary(result, name) for name in (*PRIMARY_ARMS, *NEGATIVE_ARMS)
        }
        _validate_cell_laws(arms)
        for name in NEGATIVE_ARMS:
            coefficients = cast(list[object], arms[name]["coefficients_by_stage"])
            for coefficient in coefficients[4:]:
                encoded = json.dumps(coefficient, sort_keys=True).encode("utf-8")
                heldout_signatures.add(hashlib.sha3_256(encoded).hexdigest())
        training = _mapping(result.get("training"), "result.training")
        identification_seconds.append(
            _number(
                training.get("exact_identification_wall_seconds"),
                "identification seconds",
            )
        )
        evaluation_seconds.append(
            _number(result.get("evaluation_wall_seconds"), "evaluation seconds")
        )
        cells.append(
            {
                "replicate": expected_replicate,
                "result": result_path.name,
                "result_sha3_256": report["result_sha3_256"],
                "bundle": bundle_path.name,
                "bundle_sha3_256": report["bundle_sha3_256"],
                "seed_roots": roots,
                "arms": arms,
                "exact_identification_wall_seconds": identification_seconds[-1],
                "evaluation_wall_seconds": evaluation_seconds[-1],
            }
        )

    if len(all_roots) != 12 or completion.get("distinct_root_count") != 12:
        raise ValueError("GF257 panel does not contain 12 distinct roots")
    return {
        "schema": "gf257_ntt_fresh_root_panel_summary.v1",
        "author": AUTHOR,
        "git_commit": commit,
        "panel_start": {
            "path": str(panel_start_path),
            "sha3_256": panel_digest,
        },
        "panel_completion": {
            "path": str(completion_path),
            "sha3_256": completion_digest,
        },
        "cells": cells,
        "aggregate": {
            "replicates": replicates,
            "distinct_named_roots": len(all_roots),
            "primary_law_exact_cells": replicates,
            "negative_controls_localized_cells": replicates,
            "heldout_random_core_count": replicates * len(NEGATIVE_ARMS) * 4,
            "distinct_heldout_random_core_signatures": len(heldout_signatures),
            "mean_exact_identification_wall_seconds": statistics.fmean(
                identification_seconds
            ),
            "mean_evaluation_wall_seconds": statistics.fmean(evaluation_seconds),
        },
        "scope": panel.get("scope_exclusion"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel_start", type=Path)
    parser.add_argument("panel_completion", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = summarize(cast(Path, args.panel_start), cast(Path, args.panel_completion))
    encoded = (
        json.dumps(payload, allow_nan=False, indent=2, sort_keys=True).encode("utf-8")
        + b"\n"
    )
    digest = hashlib.sha3_256(encoded).hexdigest()[:12]
    stamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M%SNYC")
    out_dir = cast(Path, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"gf257_ntt_fresh_root_panel_summary_v1_{stamp}_{digest}.json"
    path.write_bytes(encoded)
    print(path)


if __name__ == "__main__":
    main()
