#!/usr/bin/env python3
"""Independently verify balanced calculator recurrence artifacts.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import cast

import torch

from phase_the_first.phase_calculator import (
    PhaseFullAdderCircuit,
    PositionwisePhaseFullAdderCircuit,
    transport_shared_cell_to_positionwise,
)
from phase_the_first.phase_calculator_recurrence import (
    CalculatorCircuit,
    CalculatorRecurrenceConfig,
    coefficient_max_abs_difference,
    coefficient_metrics,
    evaluate_circuit,
    restricted_load_model_states,
    restricted_restore_models,
    sampled_operand_pairs,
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


def recurrence_config(value: object) -> CalculatorRecurrenceConfig:
    if not isinstance(value, dict):
        raise TypeError("experiment_config must be a JSON object")
    raw = cast(dict[str, object], value)
    training_root = raw.get("training_root_seed_hex")
    evaluation_root = raw.get("evaluation_root_seed_hex")
    if not isinstance(training_root, str) or not isinstance(evaluation_root, str):
        raise TypeError("experiment root fields must be strings")
    integer_names = (
        "steps",
        "exhaustive_width",
        "sampled_pairs",
    )
    integers: dict[str, int] = {}
    for name in integer_names:
        item = raw.get(name)
        if not isinstance(item, int):
            raise TypeError(f"experiment_config.{name} must be an integer")
        integers[name] = item
    learning_rate = raw.get("learning_rate")
    if not isinstance(learning_rate, int | float):
        raise TypeError("experiment_config.learning_rate must be numeric")
    tuple_values: dict[str, tuple[int, ...]] = {}
    for name in ("training_widths", "sampled_widths"):
        item = raw.get(name)
        if not isinstance(item, list):
            raise TypeError(f"experiment_config.{name} must be an integer list")
        elements = cast(list[object], item)
        if any(not isinstance(element, int) for element in elements):
            raise TypeError(f"experiment_config.{name} must be an integer list")
        tuple_values[name] = tuple(cast(list[int], elements))
    return CalculatorRecurrenceConfig(
        training_root_seed_hex=training_root,
        evaluation_root_seed_hex=evaluation_root,
        steps=integers["steps"],
        learning_rate=float(learning_rate),
        training_widths=tuple_values["training_widths"],
        exhaustive_width=integers["exhaustive_width"],
        sampled_widths=tuple_values["sampled_widths"],
        sampled_pairs=integers["sampled_pairs"],
    )


def require_semantic_match(
    expected: object,
    actual: object,
    *,
    label: str,
    relative_tolerance: float = 1.0e-6,
    absolute_tolerance: float = 1.0e-8,
) -> None:
    """Recursively compare recomputed metrics with exact discrete structure."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            raise TypeError(f"{label} type differs")
        expected_mapping = cast(dict[object, object], expected)
        actual_mapping = cast(dict[object, object], actual)
        if set(expected_mapping) != set(actual_mapping):
            raise ValueError(f"{label} keys differ")
        for key, expected_value in expected_mapping.items():
            require_semantic_match(
                expected_value,
                actual_mapping[key],
                label=f"{label}.{key}",
                relative_tolerance=relative_tolerance,
                absolute_tolerance=absolute_tolerance,
            )
        return
    if isinstance(expected, list):
        if not isinstance(actual, list):
            raise TypeError(f"{label} type differs")
        expected_values = cast(list[object], expected)
        actual_values = cast(list[object], actual)
        if len(expected_values) != len(actual_values):
            raise ValueError(f"{label} list shape differs")
        for index, (expected_value, actual_value) in enumerate(
            zip(expected_values, actual_values, strict=True)
        ):
            require_semantic_match(
                expected_value,
                actual_value,
                label=f"{label}[{index}]",
                relative_tolerance=relative_tolerance,
                absolute_tolerance=absolute_tolerance,
            )
        return
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        if actual != expected or type(actual) is not type(expected):
            raise ValueError(f"{label} differs: {actual!r} != {expected!r}")
        return
    if isinstance(expected, int):
        if (
            not isinstance(actual, int)
            or isinstance(actual, bool)
            or actual != expected
        ):
            raise ValueError(f"{label} differs: {actual!r} != {expected!r}")
        return
    if isinstance(expected, float):
        if not isinstance(actual, int | float) or isinstance(actual, bool):
            raise TypeError(f"{label} numeric type differs")
        if not math.isclose(
            float(actual),
            expected,
            rel_tol=relative_tolerance,
            abs_tol=absolute_tolerance,
        ):
            raise ValueError(f"{label} differs: {actual!r} != {expected!r}")
        return
    raise TypeError(f"{label} contains unsupported value {expected!r}")


def recompute_semantic_metrics(
    model_states: object,
    config: CalculatorRecurrenceConfig,
) -> tuple[dict[str, object], dict[str, float]]:
    """Re-evaluate checkpoint states rather than trusting result metrics."""
    models = restricted_restore_models(
        model_states,
        maximum_width=config.maximum_width,
    )
    initial_shared = PhaseFullAdderCircuit(seed=config.initialization_seed)
    initials: dict[str, CalculatorCircuit | None] = {
        "shared": initial_shared,
        "prefix_unshared": PositionwisePhaseFullAdderCircuit(
            config.maximum_width, seed=config.initialization_seed
        ),
        "balanced_independent": PositionwisePhaseFullAdderCircuit(
            config.maximum_width, seed=config.initialization_seed
        ),
        "balanced_cloned": transport_shared_cell_to_positionwise(
            initial_shared,
            maximum_width=config.maximum_width,
        ),
        "transported_shared": None,
    }
    samples = sampled_operand_pairs(config)
    evaluation: dict[str, object] = {
        name: {
            **evaluate_circuit(model, config, samples),
            "coefficients": coefficient_metrics(model, initials[name]),
        }
        for name, model in models.items()
    }
    shared = models["shared"]
    balanced_cloned = models["balanced_cloned"]
    transported = models["transported_shared"]
    if not isinstance(shared, PhaseFullAdderCircuit):
        raise TypeError("restored shared model has the wrong type")
    if not isinstance(balanced_cloned, PositionwisePhaseFullAdderCircuit):
        raise TypeError("restored balanced-cloned model has the wrong type")
    if not isinstance(transported, PositionwisePhaseFullAdderCircuit):
        raise TypeError("restored transported model has the wrong type")
    expanded_shared = shared.coefficients.expand(config.maximum_width, -1, -1)
    law_checks = {
        "balanced_cloned_to_shared_coefficient_max_abs": (
            coefficient_max_abs_difference(
                balanced_cloned.coefficients,
                expanded_shared,
            )
        ),
        "transported_to_shared_coefficient_max_abs": (
            coefficient_max_abs_difference(
                transported.coefficients,
                expanded_shared,
            )
        ),
    }
    return evaluation, law_checks


def verify(
    result_path: Path,
    bundle_path: Path,
) -> dict[str, object]:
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
    if result.get("format") != "phase_calculator_balanced_recurrence_result.v1":
        raise ValueError("result format mismatch")
    if result.get("status") != "complete":
        raise ValueError("result lifecycle is incomplete")
    config = recurrence_config(result.get("experiment_config"))
    roots = string_mapping(result.get("seed_roots"), label="seed_roots")
    expected_roots = {
        "training_initialization": config.training_root_seed_hex,
        "evaluation_pairs": config.evaluation_root_seed_hex,
    }
    if roots != expected_roots:
        raise ValueError("result roots differ from experiment config")
    for root in roots.values():
        validate_seed_root_hex(root)
    source_hashes = string_mapping(result.get("source_hashes"), label="source_hashes")

    checkpoint_value = result.get("checkpoint")
    if not isinstance(checkpoint_value, dict):
        raise TypeError("result checkpoint record must be an object")
    checkpoint_record = cast(dict[str, object], checkpoint_value)
    checkpoint_name = checkpoint_record.get("filename")
    checkpoint_digest = checkpoint_record.get("sha3_256")
    if not isinstance(checkpoint_name, str) or not isinstance(checkpoint_digest, str):
        raise TypeError("checkpoint filename and digest must be strings")
    checkpoint_path = result_path.with_name(checkpoint_name)
    if sha3_file(checkpoint_path) != checkpoint_digest:
        raise ValueError("checkpoint digest differs from result")
    verify_content_name(checkpoint_path, checkpoint_digest)
    raw_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(raw_checkpoint, dict):
        raise TypeError("checkpoint root must be a mapping")
    checkpoint = cast(dict[str, object], raw_checkpoint)
    if checkpoint.get("format") != (
        "phase_calculator_balanced_recurrence_checkpoint.v1"
    ):
        raise ValueError("checkpoint format mismatch")
    if checkpoint.get("experiment_config") != asdict(config):
        raise ValueError("checkpoint config differs from result")
    for name in ("git_commit", "source_hashes", "seed_provenance"):
        if checkpoint.get(name) != result.get(name):
            raise ValueError(f"checkpoint/result mismatch for {name}")
    loaded_counts = restricted_load_model_states(
        checkpoint.get("model_states"),
        maximum_width=config.maximum_width,
    )
    recomputed_evaluation, recomputed_law_checks = recompute_semantic_metrics(
        checkpoint.get("model_states"),
        config,
    )
    require_semantic_match(
        result.get("evaluation"),
        recomputed_evaluation,
        label="evaluation",
    )
    require_semantic_match(
        result.get("executable_law_checks"),
        recomputed_law_checks,
        label="executable_law_checks",
    )

    start_value = result.get("start_record")
    if not isinstance(start_value, dict):
        raise TypeError("result start record must be an object")
    start_record = cast(dict[str, object], start_value)
    start_name = start_record.get("filename")
    start_digest = start_record.get("sha3_256")
    if not isinstance(start_name, str) or not isinstance(start_digest, str):
        raise TypeError("start filename and digest must be strings")
    start_path = result_path.with_name(start_name)
    start_payload = start_path.read_bytes()
    if sha3_bytes(start_payload) != start_digest:
        raise ValueError("start digest differs from result")
    verify_content_name(start_path, start_digest)
    start = json_object(start_payload, label="start")
    if start.get("status") != "started":
        raise ValueError("start lifecycle is invalid")
    for name in (
        "experiment_config",
        "seed_roots",
        "derived_seeds",
        "seed_provenance",
        "git_commit",
        "source_hashes",
    ):
        if start.get(name) != result.get(name):
            raise ValueError(f"start/result mismatch for {name}")

    with zipfile.ZipFile(bundle_path, "r") as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"bundle CRC failure: {bad_member}")
        names = set(archive.namelist())
        if archive.read(result_path.name) != result_payload:
            raise ValueError("bundled result differs from individual result")
        if sha3_bytes(archive.read(checkpoint_name)) != checkpoint_digest:
            raise ValueError("bundled checkpoint differs from individual checkpoint")
        if archive.read(start_name) != start_payload:
            raise ValueError("bundled start differs from individual start")
        for source_name, expected_digest in source_hashes.items():
            source = Path(source_name)
            prefix = f"phase_calculator_balanced_recurrence_source_{source.stem}_v1_"
            candidates = tuple(
                name
                for name in names
                if name.startswith(prefix) and name.endswith(source.suffix)
            )
            if len(candidates) != 1:
                raise ValueError(f"bundle source snapshot count differs: {source_name}")
            payload = archive.read(candidates[0])
            if sha3_bytes(payload) != expected_digest:
                raise ValueError(f"bundle source digest mismatch: {source_name}")
            verify_content_name(Path(candidates[0]), expected_digest)
    return {
        "verification": "passed",
        "result_sha3_256": result_digest,
        "checkpoint_sha3_256": checkpoint_digest,
        "bundle_sha3_256": bundle_digest,
        "bundle_members": len(names),
        "source_members": len(source_hashes),
        "named_seed_roots": len(roots),
        "restricted_model_counts": loaded_counts,
        "checkpoint_semantic_recomputation": "passed",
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
