#!/usr/bin/env python3
"""Train, evaluate, and archive the Fourier-phase full-adder circuit.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import NotRequired, TypedDict, cast
from zoneinfo import ZoneInfo

import torch
from torch import Tensor

from phase_the_first.phase_calculator import (
    EndToEndPhaseAdderTrainingConfig,
    PhaseAdderTrainingConfig,
    PhaseFullAdderCircuit,
    add_unsigned,
    exact_full_adder_coefficients,
    full_adder_truth_table,
    snap_full_adder_to_half_grid_,
    train_phase_adder_end_to_end,
    train_phase_full_adder,
)

AUTHOR = "Carter Schonwald"
ROOT = Path(__file__).resolve().parents[3]
MODULE_SOURCE = ROOT / "src/phase_the_first/phase_calculator.py"
README_SOURCE = Path(__file__).resolve().with_name("README.md")
DEFAULT_OUTPUT_ROOT = ROOT / "runs/phase_circuit_calculator"


@dataclass(frozen=True)
class ExperimentConfig:
    objective: str = "local_truth_table"
    steps: int = 1_000
    learning_rate: float = 0.05
    seed: int = 1847293651
    exhaustive_width: int = 8
    sampled_widths: tuple[int, ...] = (9, 16, 30)
    sampled_pairs: int = 4_096
    training_widths: tuple[int, ...] = (2, 3, 4)


class CheckpointRecord(TypedDict):
    format: str
    author: str
    experiment_config: dict[str, object]
    model_state: dict[str, Tensor]
    git_commit: str
    source_hashes: dict[str, str]
    certification: NotRequired[dict[str, object]]


def sha3_bytes(payload: bytes) -> str:
    return hashlib.sha3_256(payload).hexdigest()


def sha3_file(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_timestamp() -> str:
    now = datetime.now(ZoneInfo("America/New_York"))
    return now.strftime("%Y%m%dT%H%M00NYC")


def atomic_write(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.partial")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def artifact_path(
    root: Path,
    description: str,
    timestamp: str,
    content_hash: str,
    suffix: str,
) -> Path:
    return root / f"{description}_v1_{timestamp}_{content_hash[:12]}{suffix}"


def git_text(*arguments: str) -> str:
    completed = subprocess.run(
        ("git", *arguments),
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def source_hashes() -> dict[str, str]:
    return {
        str(Path(__file__).resolve().relative_to(ROOT)): sha3_file(
            Path(__file__).resolve()
        ),
        str(MODULE_SOURCE.relative_to(ROOT)): sha3_file(MODULE_SOURCE),
        str(README_SOURCE.relative_to(ROOT)): sha3_file(README_SOURCE),
    }


def load_circuit(path: Path) -> tuple[PhaseFullAdderCircuit, CheckpointRecord]:
    record = cast(
        CheckpointRecord,
        torch.load(path, map_location="cpu", weights_only=True),
    )
    if record["format"] != "phase_fourier_full_adder.v1":
        raise ValueError(f"unsupported checkpoint format: {record['format']}")
    circuit = PhaseFullAdderCircuit()
    circuit.load_state_dict(record["model_state"])
    circuit.eval()
    return circuit, record


@torch.no_grad()
def evaluate(
    circuit: PhaseFullAdderCircuit,
    config: ExperimentConfig,
) -> dict[str, object]:
    inputs, targets = full_adder_truth_table()
    signed_outputs = circuit(inputs)
    local_correct = int(((signed_outputs >= 0.0) == (targets >= 0.0)).all(dim=-1).sum())
    exact_coefficients = exact_full_adder_coefficients()
    coefficient_max_error = float(
        (circuit.coefficients - exact_coefficients).abs().max()
    )

    count = 1 << config.exhaustive_width
    values = torch.arange(count, dtype=torch.int64)
    left, right = torch.meshgrid(values, values, indexing="ij")
    flat_left = left.flatten()
    flat_right = right.flatten()
    exhaustive_prediction = add_unsigned(
        circuit,
        flat_left,
        flat_right,
        width=config.exhaustive_width,
    )
    exhaustive_correct = int((exhaustive_prediction == flat_left + flat_right).sum())

    generator = torch.Generator(device="cpu").manual_seed(config.seed + 1)
    sampled: dict[str, object] = {}
    for width in config.sampled_widths:
        limit = 1 << width
        sample_left = torch.randint(
            limit, (config.sampled_pairs,), generator=generator, dtype=torch.int64
        )
        sample_right = torch.randint(
            limit, (config.sampled_pairs,), generator=generator, dtype=torch.int64
        )
        prediction = add_unsigned(circuit, sample_left, sample_right, width=width)
        sampled[str(width)] = {
            "correct": int((prediction == sample_left + sample_right).sum()),
            "pairs": config.sampled_pairs,
        }

    return {
        "local_truth_table": {"correct": local_correct, "cases": 8},
        "exact_walsh_coefficient_max_abs_error": coefficient_max_error,
        "learned_coefficients": circuit.coefficients.detach().tolist(),
        "exhaustive_unsigned_addition": {
            "width": config.exhaustive_width,
            "correct": exhaustive_correct,
            "pairs": count * count,
        },
        "sampled_width_extrapolation": sampled,
    }


def snapshot_sources(
    output_root: Path,
    timestamp: str,
) -> list[Path]:
    snapshots: list[Path] = []
    for source in (Path(__file__).resolve(), MODULE_SOURCE, README_SOURCE):
        payload = source.read_bytes()
        target = artifact_path(
            output_root,
            f"phase_calculator_source_{source.stem}",
            timestamp,
            sha3_bytes(payload),
            source.suffix,
        )
        atomic_write(target, payload)
        snapshots.append(target)
    return snapshots


def write_checkpoint(
    circuit: PhaseFullAdderCircuit,
    config: ExperimentConfig,
    output_root: Path,
    timestamp: str,
    hashes: dict[str, str],
    git_commit: str,
    *,
    certification: dict[str, object] | None = None,
) -> Path:
    record: CheckpointRecord = {
        "format": "phase_fourier_full_adder.v1",
        "author": AUTHOR,
        "experiment_config": cast(dict[str, object], asdict(config)),
        "model_state": circuit.state_dict(),
        "git_commit": git_commit,
        "source_hashes": hashes,
    }
    if certification is not None:
        record["certification"] = certification
    temporary = output_root / ".phase_calculator_checkpoint.partial"
    torch.save(record, temporary)
    content_hash = sha3_file(temporary)
    target = artifact_path(
        output_root,
        (
            f"phase_fourier_certified_{config.objective}_adder_checkpoint"
            if certification is not None
            else f"phase_fourier_{config.objective}_adder_checkpoint"
        ),
        timestamp,
        content_hash,
        ".pt",
    )
    os.replace(temporary, target)
    return target


def write_bundle(
    output_root: Path,
    timestamp: str,
    members: list[Path],
    objective: str,
) -> Path:
    temporary = output_root / ".phase_calculator_bundle.partial"
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for member in members:
            archive.write(member, arcname=member.name)
    content_hash = sha3_file(temporary)
    target = artifact_path(
        output_root,
        f"phase_fourier_{objective}_adder_bundle",
        timestamp,
        content_hash,
        ".zip",
    )
    os.replace(temporary, target)
    return target


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--objective",
        choices=("local_truth_table", "end_to_end_addition"),
        default="local_truth_table",
    )
    parser.add_argument("--steps", type=int, default=1_000)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1847293651)
    parser.add_argument("--exhaustive-width", type=int, default=8)
    parser.add_argument("--sampled-widths", type=int, nargs="+", default=[9, 16, 30])
    parser.add_argument("--sampled-pairs", type=int, default=4_096)
    parser.add_argument("--training-widths", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--snap-half-grid", action="store_true")
    parser.add_argument("--snap-tolerance", type=float, default=1.0e-3)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    config = ExperimentConfig(
        objective=cast(str, arguments.objective),
        steps=cast(int, arguments.steps),
        learning_rate=cast(float, arguments.learning_rate),
        seed=cast(int, arguments.seed),
        exhaustive_width=cast(int, arguments.exhaustive_width),
        sampled_widths=tuple(cast(list[int], arguments.sampled_widths)),
        sampled_pairs=cast(int, arguments.sampled_pairs),
        training_widths=tuple(cast(list[int], arguments.training_widths)),
    )
    output_root = cast(Path, arguments.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = artifact_timestamp()
    hashes = source_hashes()
    commit = git_text("rev-parse", "HEAD")
    dirty_fingerprint = sha3_bytes(git_text("status", "--porcelain=v1").encode())

    checkpoint_argument = cast(Path | None, arguments.checkpoint)
    snap_half_grid = cast(bool, arguments.snap_half_grid)
    snap_tolerance = cast(float, arguments.snap_tolerance)
    losses: tuple[float, ...] | None = None
    certification: dict[str, object] | None = None
    source_checkpoint: Path | None = None
    if checkpoint_argument is None:
        if snap_half_grid:
            raise ValueError("--snap-half-grid requires --checkpoint")
        if config.objective == "local_truth_table":
            circuit, losses = train_phase_full_adder(
                PhaseAdderTrainingConfig(
                    steps=config.steps,
                    learning_rate=config.learning_rate,
                    seed=config.seed,
                )
            )
        else:
            circuit, losses = train_phase_adder_end_to_end(
                EndToEndPhaseAdderTrainingConfig(
                    steps=config.steps,
                    learning_rate=config.learning_rate,
                    seed=config.seed,
                    training_widths=config.training_widths,
                )
            )
        checkpoint = write_checkpoint(
            circuit,
            config,
            output_root,
            timestamp,
            hashes,
            commit,
        )
    else:
        source_checkpoint = checkpoint_argument.resolve()
        circuit, source_record = load_circuit(source_checkpoint)
        if snap_half_grid:
            displacement = snap_full_adder_to_half_grid_(
                circuit,
                tolerance=snap_tolerance,
            )
            certification = {
                "format": "phase_fourier_full_adder_half_grid_certificate.v1",
                "source_checkpoint": str(source_checkpoint),
                "source_checkpoint_sha3_256": sha3_file(source_checkpoint),
                "source_checkpoint_git_commit": source_record["git_commit"],
                "coefficient_quantum": 0.5,
                "max_abs_snap_displacement": displacement,
                "snap_tolerance": snap_tolerance,
                "exact_walsh_coefficients_match": True,
                "inductive_contract": {
                    "base": "carry into the least-significant bit is zero",
                    "step": (
                        "the shared cell exhaustively agrees with sum and carry "
                        "for all eight (left_bit, right_bit, carry_in) cases"
                    ),
                    "conclusion": (
                        "ripple reuse of the same cell computes unsigned addition "
                        "for every finite bit width"
                    ),
                },
            }
            checkpoint = write_checkpoint(
                circuit,
                config,
                output_root,
                timestamp,
                hashes,
                commit,
                certification=certification,
            )
        else:
            checkpoint = source_checkpoint

    metrics = evaluate(circuit, config)
    result: dict[str, object] = {
        "format": "phase_fourier_full_adder_result.v1",
        "author": AUTHOR,
        "experiment_config": asdict(config),
        "precision": "float32",
        "git_commit": commit,
        "git_dirty_fingerprint_sha3_256": dirty_fingerprint,
        "source_hashes": hashes,
        "checkpoint": str(checkpoint),
        "checkpoint_sha3_256": sha3_file(checkpoint),
        "training": (
            None
            if losses is None
            else {
                "initial_loss": losses[0],
                "terminal_loss": losses[-1],
                "steps": len(losses),
            }
        ),
        "certification": certification,
        "evaluation": metrics,
    }
    payload = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
    result_path = artifact_path(
        output_root,
        f"phase_fourier_{config.objective}_adder_result",
        timestamp,
        sha3_bytes(payload),
        ".json",
    )
    atomic_write(result_path, payload)
    source_snapshots = snapshot_sources(output_root, timestamp)
    bundle_members = [*source_snapshots, checkpoint, result_path]
    if source_checkpoint is not None and source_checkpoint != checkpoint:
        bundle_members.append(source_checkpoint)
    bundle = write_bundle(
        output_root,
        timestamp,
        bundle_members,
        config.objective,
    )
    print(
        json.dumps(
            {
                "result": str(result_path),
                "checkpoint": str(checkpoint),
                "bundle": str(bundle),
                "evaluation": metrics,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
