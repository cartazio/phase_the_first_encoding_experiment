#!/usr/bin/env python3
"""Compare shared and positionwise Fourier full-adder cells end to end.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import time
import zipfile
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo

import torch

from phase_the_first.phase_calculator import (
    EndToEndPhaseAdderTrainingConfig,
    PhaseFullAdderCircuit,
    PositionwisePhaseFullAdderCircuit,
    cyclic_role_exposure_counts,
    train_balanced_positionwise_phase_adder_end_to_end,
    train_phase_adder_end_to_end,
    train_positionwise_phase_adder_end_to_end,
    transport_shared_cell_to_positionwise,
)
from phase_the_first.phase_calculator_recurrence import (
    CalculatorCircuit,
    CalculatorRecurrenceConfig,
    coefficient_metrics,
    evaluate_circuit,
    load_or_elect_roots,
    restricted_load_model_states,
    sampled_operand_pairs,
    teacher_input_triple_counts,
)

AUTHOR = "Carter Schonwald"
ROOT = Path(__file__).resolve().parents[3]
MODULE_SOURCE = ROOT / "src/phase_the_first/phase_calculator.py"
RECURRENCE_SOURCE = ROOT / "src/phase_the_first/phase_calculator_recurrence.py"
RANDOMNESS_SOURCE = ROOT / "src/phase_the_first/randomness.py"
README_SOURCE = Path(__file__).resolve().with_name("README.md")
VERIFIER_SOURCE = Path(__file__).resolve().with_name("verify_balanced_recurrence.py")
DEFAULT_OUTPUT_ROOT = ROOT / "runs/phase_circuit_calculator"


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
    digest: str,
    suffix: str,
) -> Path:
    return root / f"{description}_v1_{stamp}_{digest[:12]}{suffix}"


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
        raise RuntimeError(f"tracked worktree must be clean before training:\n{status}")
    return git_text("rev-parse", "HEAD")


def source_hashes() -> dict[str, str]:
    sources = (
        Path(__file__).resolve(),
        MODULE_SOURCE,
        RECURRENCE_SOURCE,
        RANDOMNESS_SOURCE,
        README_SOURCE,
        VERIFIER_SOURCE,
    )
    return {str(source.relative_to(ROOT)): sha3_file(source) for source in sources}


def snapshot_sources(output_root: Path, stamp: str) -> list[Path]:
    snapshots: list[Path] = []
    for source in (
        Path(__file__).resolve(),
        MODULE_SOURCE,
        RECURRENCE_SOURCE,
        RANDOMNESS_SOURCE,
        README_SOURCE,
        VERIFIER_SOURCE,
    ):
        payload = source.read_bytes()
        target = artifact_path(
            output_root,
            f"phase_calculator_balanced_recurrence_source_{source.stem}",
            stamp,
            sha3_bytes(payload),
            source.suffix,
        )
        atomic_write(target, payload)
        snapshots.append(target)
    return snapshots


def write_start_record(
    config: CalculatorRecurrenceConfig,
    output_root: Path,
    stamp: str,
    commit: str,
    hashes: dict[str, str],
    seed_provenance: str,
) -> Path:
    record = {
        "format": "phase_calculator_balanced_recurrence_start.v1",
        "author": AUTHOR,
        "status": "started",
        "experiment_config": asdict(config),
        "seed_roots": {
            "training_initialization": config.training_root_seed_hex,
            "evaluation_pairs": config.evaluation_root_seed_hex,
        },
        "seed_provenance": seed_provenance,
        "derived_seeds": {
            "matched_model_initialization": config.initialization_seed,
            "evaluation_operand_pairs": config.evaluation_seed,
        },
        "git_commit": commit,
        "source_hashes": hashes,
    }
    payload = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode()
    target = artifact_path(
        output_root,
        "phase_calculator_balanced_recurrence_start",
        stamp,
        sha3_bytes(payload),
        ".json",
    )
    atomic_write(target, payload)
    return target


def write_checkpoint(
    models: dict[str, CalculatorCircuit],
    config: CalculatorRecurrenceConfig,
    output_root: Path,
    stamp: str,
    commit: str,
    hashes: dict[str, str],
    seed_provenance: str,
) -> Path:
    payload = {
        "format": "phase_calculator_balanced_recurrence_checkpoint.v1",
        "author": AUTHOR,
        "experiment_config": asdict(config),
        "seed_provenance": seed_provenance,
        "git_commit": commit,
        "source_hashes": hashes,
        "model_states": {name: model.state_dict() for name, model in models.items()},
    }
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    encoded = buffer.getvalue()
    target = artifact_path(
        output_root,
        "phase_calculator_balanced_recurrence_checkpoint",
        stamp,
        sha3_bytes(encoded),
        ".pt",
    )
    atomic_write(target, encoded)
    return target


def verify_checkpoint(
    path: Path,
    config: CalculatorRecurrenceConfig,
    commit: str,
    hashes: dict[str, str],
    seed_provenance: str,
) -> dict[str, object]:
    raw_payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(raw_payload, dict):
        raise TypeError("comparison checkpoint must contain a mapping")
    payload = cast(dict[str, object], raw_payload)
    if payload.get("format") != "phase_calculator_balanced_recurrence_checkpoint.v1":
        raise ValueError("comparison checkpoint format differs")
    if payload.get("author") != AUTHOR:
        raise ValueError("comparison checkpoint author differs")
    if payload.get("experiment_config") != asdict(config):
        raise ValueError("comparison checkpoint config differs")
    if payload.get("seed_provenance") != seed_provenance:
        raise ValueError("comparison checkpoint seed provenance differs")
    if payload.get("git_commit") != commit:
        raise ValueError("comparison checkpoint commit differs")
    if payload.get("source_hashes") != hashes:
        raise ValueError("comparison checkpoint source hashes differ")
    loaded_counts = restricted_load_model_states(
        payload.get("model_states"),
        maximum_width=config.maximum_width,
    )
    return {
        "restricted_load": "passed",
        "parameter_counts": loaded_counts,
    }


def write_bundle(
    output_root: Path,
    stamp: str,
    members: list[Path],
) -> Path:
    temporary = output_root / ".phase_calculator_balanced_bundle.partial"
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for member in members:
            archive.write(member, arcname=member.name)
    target = artifact_path(
        output_root,
        "phase_calculator_balanced_recurrence_bundle",
        stamp,
        sha3_file(temporary),
        ".zip",
    )
    os.replace(temporary, target)
    return target


def timed_arm[T](name: str, operation: Callable[[], T]) -> tuple[T, float]:
    print(json.dumps({"event": "arm_start", "arm": name}), flush=True)
    start = time.perf_counter()
    value = operation()
    elapsed = time.perf_counter() - start
    print(
        json.dumps({"event": "arm_complete", "arm": name, "seconds": elapsed}),
        flush=True,
    )
    return value, elapsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--replay-roots", type=Path)
    parser.add_argument("--steps", type=int, default=5_000)
    parser.add_argument("--sampled-pairs", type=int, default=4_096)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output_root = cast(Path, args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    commit = require_clean_tracked_worktree()
    roots, seed_provenance = load_or_elect_roots(cast(Path | None, args.replay_roots))
    config = CalculatorRecurrenceConfig(
        training_root_seed_hex=roots["training_initialization"],
        evaluation_root_seed_hex=roots["evaluation_pairs"],
        steps=cast(int, args.steps),
        sampled_pairs=cast(int, args.sampled_pairs),
    )
    hashes = source_hashes()
    stamp = timestamp()
    start_record = write_start_record(
        config,
        output_root,
        stamp,
        commit,
        hashes,
        seed_provenance,
    )
    print(
        json.dumps(
            {
                "event": "start",
                "seed_provenance": seed_provenance,
                "start_record": str(start_record),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    training = EndToEndPhaseAdderTrainingConfig(
        steps=config.steps,
        learning_rate=config.learning_rate,
        seed=config.initialization_seed,
        training_widths=config.training_widths,
    )
    initial_shared = PhaseFullAdderCircuit(seed=config.initialization_seed)
    initial_prefix = PositionwisePhaseFullAdderCircuit(
        config.maximum_width, seed=config.initialization_seed
    )
    initial_balanced_independent = PositionwisePhaseFullAdderCircuit(
        config.maximum_width, seed=config.initialization_seed
    )
    initial_balanced_cloned = transport_shared_cell_to_positionwise(
        initial_shared,
        maximum_width=config.maximum_width,
    )
    (shared, shared_losses), shared_seconds = timed_arm(
        "shared",
        lambda: train_phase_adder_end_to_end(training),
    )
    (prefix, prefix_losses), prefix_seconds = timed_arm(
        "prefix_unshared",
        lambda: train_positionwise_phase_adder_end_to_end(
            training,
            maximum_width=config.maximum_width,
        ),
    )
    (
        (balanced_independent, balanced_independent_losses),
        balanced_independent_seconds,
    ) = timed_arm(
        "balanced_independent",
        lambda: train_balanced_positionwise_phase_adder_end_to_end(
            training,
            maximum_width=config.maximum_width,
            clone_shared_initialization=False,
        ),
    )
    (balanced_cloned, balanced_cloned_losses), balanced_cloned_seconds = timed_arm(
        "balanced_cloned",
        lambda: train_balanced_positionwise_phase_adder_end_to_end(
            training,
            maximum_width=config.maximum_width,
            clone_shared_initialization=True,
        ),
    )
    transported = transport_shared_cell_to_positionwise(
        shared,
        maximum_width=config.maximum_width,
    )
    models: dict[str, CalculatorCircuit] = {
        "shared": shared,
        "prefix_unshared": prefix,
        "balanced_independent": balanced_independent,
        "balanced_cloned": balanced_cloned,
        "transported_shared": transported,
    }
    initials: dict[str, CalculatorCircuit | None] = {
        "shared": initial_shared,
        "prefix_unshared": initial_prefix,
        "balanced_independent": initial_balanced_independent,
        "balanced_cloned": initial_balanced_cloned,
        "transported_shared": None,
    }
    samples = sampled_operand_pairs(config)
    evaluation = {
        name: {
            **evaluate_circuit(model, config, samples),
            "coefficients": coefficient_metrics(model, initials[name]),
        }
        for name, model in models.items()
    }
    checkpoint = write_checkpoint(
        models,
        config,
        output_root,
        stamp,
        commit,
        hashes,
        seed_provenance,
    )
    checkpoint_verification = verify_checkpoint(
        checkpoint,
        config,
        commit,
        hashes,
        seed_provenance,
    )
    panel_pairs = {str(width): (1 << width) ** 2 for width in config.training_widths}
    unique_targets_per_step = sum(panel_pairs.values())
    shared_local_applications = sum(
        width * panel_pairs[str(width)] for width in config.training_widths
    )
    prefix_local_applications = [
        sum(
            panel_pairs[str(width)]
            for width in config.training_widths
            if width > position
        )
        for position in range(config.maximum_width)
    ]
    result: dict[str, object] = {
        "format": "phase_calculator_balanced_recurrence_result.v1",
        "author": AUTHOR,
        "status": "complete",
        "experiment_config": asdict(config),
        "seed_provenance": seed_provenance,
        "seed_roots": roots,
        "derived_seeds": {
            "matched_model_initialization": config.initialization_seed,
            "evaluation_operand_pairs": config.evaluation_seed,
        },
        "precision": "float32",
        "git_commit": commit,
        "source_hashes": hashes,
        "comparison_law": {
            "shared": "one 2x8 Walsh coefficient cell reused at every bit",
            "prefix_unshared": (
                "old independent bank with only prefix positions exposed"
            ),
            "balanced_independent": (
                "independent cells cyclically rotated through every logical role"
            ),
            "balanced_cloned": (
                "same cyclic exposure with every cell cloned from shared initialization"
            ),
            "transported_shared": (
                "learned shared coefficients copied into untied inference storage"
            ),
            "fixed_across_trained_arms": [
                "complete whole-addition panels at widths 2, 3, and 4",
                "latent scalar carry and two outputs per logical bit",
                "Adam optimizer, learning rate, steps, and initialization root",
                "evaluation operands and threshold decoder",
            ],
        },
        "parameter_counts": {
            name: sum(parameter.numel() for parameter in model.parameters())
            for name, model in models.items()
        },
        "training_exposure": {
            "unique_whole_addition_targets_per_step": unique_targets_per_step,
            "panels_per_step": panel_pairs,
            "shared_local_cell_applications_per_step": shared_local_applications,
            "prefix_local_cell_applications_by_position_per_step": (
                prefix_local_applications
            ),
            "prefix_logical_role_uses_by_position_per_step": [
                sum(width > position for width in config.training_widths)
                for position in range(config.maximum_width)
            ],
            "cyclic_logical_role_counts_by_position_per_step": (
                cyclic_role_exposure_counts(
                    config.training_widths,
                    maximum_width=config.maximum_width,
                ).tolist()
            ),
            "cyclic_local_cell_applications_per_position_per_step": (
                shared_local_applications
            ),
            "whole_target_queries_per_step": {
                "shared": unique_targets_per_step,
                "prefix_unshared": unique_targets_per_step,
                "balanced_independent": (
                    unique_targets_per_step * config.maximum_width
                ),
                "balanced_cloned": (unique_targets_per_step * config.maximum_width),
            },
            "teacher_input_triples": teacher_input_triple_counts(
                config.training_widths,
                maximum_width=config.maximum_width,
            ),
        },
        "training": {
            "shared_loss": shared_losses,
            "prefix_unshared_loss": prefix_losses,
            "balanced_independent_loss": balanced_independent_losses,
            "balanced_cloned_loss": balanced_cloned_losses,
            "optimizer_steps_per_trained_arm": config.steps,
            "wall_seconds": {
                "shared": shared_seconds,
                "prefix_unshared": prefix_seconds,
                "balanced_independent": balanced_independent_seconds,
                "balanced_cloned": balanced_cloned_seconds,
            },
        },
        "executable_law_checks": {
            "balanced_cloned_to_shared_coefficient_max_abs": float(
                torch.max(
                    torch.abs(
                        balanced_cloned.coefficients
                        - shared.coefficients.expand(config.maximum_width, -1, -1)
                    )
                )
            ),
            "transported_to_shared_coefficient_max_abs": float(
                torch.max(
                    torch.abs(
                        transported.coefficients
                        - shared.coefficients.expand(config.maximum_width, -1, -1)
                    )
                )
            ),
        },
        "evaluation": evaluation,
        "checkpoint": {
            "filename": checkpoint.name,
            "sha3_256": sha3_file(checkpoint),
            **checkpoint_verification,
        },
        "start_record": {
            "filename": start_record.name,
            "sha3_256": sha3_file(start_record),
        },
    }
    result_payload = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
    result_path = artifact_path(
        output_root,
        "phase_calculator_balanced_recurrence_result",
        stamp,
        sha3_bytes(result_payload),
        ".json",
    )
    atomic_write(result_path, result_payload)
    snapshots = snapshot_sources(output_root, stamp)
    bundle = write_bundle(
        output_root,
        stamp,
        [*snapshots, start_record, checkpoint, result_path],
    )
    print(
        json.dumps(
            {
                "bundle": str(bundle),
                "checkpoint": str(checkpoint),
                "result": str(result_path),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
