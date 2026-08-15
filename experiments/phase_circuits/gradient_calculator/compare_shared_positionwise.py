#!/usr/bin/env python3
"""Compare shared and positionwise Fourier full-adder cells end to end.

Author: Carter Schonwald
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo

import torch
from torch import Tensor

from phase_the_first.phase_calculator import (
    EndToEndPhaseAdderTrainingConfig,
    PhaseFullAdderCircuit,
    PositionwisePhaseFullAdderCircuit,
    add_unsigned,
    add_unsigned_positionwise,
    exact_full_adder_coefficients,
    full_adder_truth_table,
    train_phase_adder_end_to_end,
    train_positionwise_phase_adder_end_to_end,
)
from phase_the_first.randomness import (
    SEED_PROVENANCE,
    fresh_named_seed_roots,
    validate_seed_root_hex,
)

AUTHOR = "Carter Schonwald"
ROOT = Path(__file__).resolve().parents[3]
MODULE_SOURCE = ROOT / "src/phase_the_first/phase_calculator.py"
README_SOURCE = Path(__file__).resolve().with_name("README.md")
DEFAULT_OUTPUT_ROOT = ROOT / "runs/phase_circuit_calculator"


@dataclass(frozen=True)
class ComparisonConfig:
    training_root_seed_hex: str
    evaluation_root_seed_hex: str
    steps: int = 5_000
    learning_rate: float = 0.01
    training_widths: tuple[int, ...] = (2, 3, 4)
    exhaustive_width: int = 8
    sampled_widths: tuple[int, ...] = (9, 16, 30)
    sampled_pairs: int = 4_096

    @property
    def maximum_width(self) -> int:
        return max(self.exhaustive_width, *self.sampled_widths)

    @property
    def initialization_seed(self) -> int:
        return derive_seed(
            self.training_root_seed_hex, "matched-model-initialization"
        )

    @property
    def evaluation_seed(self) -> int:
        return derive_seed(self.evaluation_root_seed_hex, "evaluation-operand-pairs")


Circuit = PhaseFullAdderCircuit | PositionwisePhaseFullAdderCircuit


def sha3_bytes(payload: bytes) -> str:
    return hashlib.sha3_256(payload).hexdigest()


def sha3_file(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def derive_seed(root_hex: str, domain: str) -> int:
    validate_seed_root_hex(root_hex)
    root = bytes.fromhex(root_hex)
    digest = hashlib.sha3_256(
        b"phase-fourier-shared-positionwise/v1\0"
        + domain.encode("utf-8")
        + b"\0"
        + root
    ).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def timestamp() -> str:
    return datetime.now(ZoneInfo("America/New_York")).strftime(
        "%Y%m%dT%H%M%SNYC"
    )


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
    sources = (Path(__file__).resolve(), MODULE_SOURCE, README_SOURCE)
    return {
        str(source.relative_to(ROOT)): sha3_file(source)
        for source in sources
    }


def prediction(
    circuit: Circuit,
    left: Tensor,
    right: Tensor,
    *,
    width: int,
) -> Tensor:
    if isinstance(circuit, PositionwisePhaseFullAdderCircuit):
        return add_unsigned_positionwise(circuit, left, right, width=width)
    return add_unsigned(circuit, left, right, width=width)


@torch.no_grad()
def local_cell_metrics(circuit: Circuit) -> dict[str, object]:
    inputs, targets = full_adder_truth_table()
    exact = exact_full_adder_coefficients()
    if isinstance(circuit, PositionwisePhaseFullAdderCircuit):
        outputs = torch.stack(
            tuple(
                circuit(inputs, position=position)
                for position in range(circuit.maximum_width)
            )
        )
        correct = (
            (outputs >= 0.0) == (targets[None, ...] >= 0.0)
        ).all(dim=-1).sum(dim=-1)
        coefficient_error = (circuit.coefficients - exact[None, ...]).abs().amax(
            dim=(-2, -1)
        )
        return {
            "correct_cases_by_position": correct.tolist(),
            "coefficient_max_abs_error_by_position": coefficient_error.tolist(),
        }
    outputs = circuit(inputs)
    return {
        "correct_cases": int(
            ((outputs >= 0.0) == (targets >= 0.0)).all(dim=-1).sum()
        ),
        "coefficient_max_abs_error": float(
            (circuit.coefficients - exact).abs().max()
        ),
    }


def exhaustive_width_metrics(circuit: Circuit, width: int) -> dict[str, int]:
    values = torch.arange(1 << width, dtype=torch.int64)
    left, right = torch.meshgrid(values, values, indexing="ij")
    flat_left = left.flatten()
    flat_right = right.flatten()
    predicted = prediction(circuit, flat_left, flat_right, width=width)
    return {
        "correct": int((predicted == flat_left + flat_right).sum()),
        "pairs": flat_left.numel(),
    }


def sampled_pairs(config: ComparisonConfig) -> dict[int, tuple[Tensor, Tensor]]:
    generator = torch.Generator(device="cpu").manual_seed(config.evaluation_seed)
    result: dict[int, tuple[Tensor, Tensor]] = {}
    for width in config.sampled_widths:
        limit = 1 << width
        result[width] = (
            torch.randint(
                limit,
                (config.sampled_pairs,),
                generator=generator,
                dtype=torch.int64,
            ),
            torch.randint(
                limit,
                (config.sampled_pairs,),
                generator=generator,
                dtype=torch.int64,
            ),
        )
    return result


def evaluate(
    circuit: Circuit,
    config: ComparisonConfig,
    samples: dict[int, tuple[Tensor, Tensor]],
) -> dict[str, object]:
    in_range = {
        str(width): exhaustive_width_metrics(circuit, width)
        for width in config.training_widths
    }
    extrapolation: dict[str, dict[str, int]] = {}
    for width, (left, right) in samples.items():
        predicted = prediction(circuit, left, right, width=width)
        extrapolation[str(width)] = {
            "correct": int((predicted == left + right).sum()),
            "pairs": left.numel(),
        }
    return {
        "local_cells": local_cell_metrics(circuit),
        "training_widths": in_range,
        "exhaustive_unseen_width": {
            "width": config.exhaustive_width,
            **exhaustive_width_metrics(circuit, config.exhaustive_width),
        },
        "sampled_unseen_widths": extrapolation,
    }


def snapshot_sources(output_root: Path, stamp: str) -> list[Path]:
    snapshots: list[Path] = []
    for source in (Path(__file__).resolve(), MODULE_SOURCE, README_SOURCE):
        payload = source.read_bytes()
        target = artifact_path(
            output_root,
            f"phase_calculator_comparison_source_{source.stem}",
            stamp,
            sha3_bytes(payload),
            source.suffix,
        )
        atomic_write(target, payload)
        snapshots.append(target)
    return snapshots


def write_start_record(
    config: ComparisonConfig,
    output_root: Path,
    stamp: str,
    commit: str,
    hashes: dict[str, str],
) -> Path:
    record = {
        "format": "phase_fourier_shared_positionwise_start.v1",
        "author": AUTHOR,
        "experiment_config": asdict(config),
        "seed_provenance": SEED_PROVENANCE,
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
        "phase_fourier_shared_positionwise_start",
        stamp,
        sha3_bytes(payload),
        ".json",
    )
    atomic_write(target, payload)
    return target


def write_checkpoint(
    shared: PhaseFullAdderCircuit,
    positionwise: PositionwisePhaseFullAdderCircuit,
    config: ComparisonConfig,
    output_root: Path,
    stamp: str,
    commit: str,
    hashes: dict[str, str],
) -> Path:
    payload = {
        "format": "phase_fourier_shared_positionwise_comparison.v1",
        "author": AUTHOR,
        "experiment_config": asdict(config),
        "seed_provenance": SEED_PROVENANCE,
        "git_commit": commit,
        "source_hashes": hashes,
        "shared_model_state": shared.state_dict(),
        "positionwise_model_state": positionwise.state_dict(),
    }
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    encoded = buffer.getvalue()
    target = artifact_path(
        output_root,
        "phase_fourier_shared_positionwise_checkpoint",
        stamp,
        sha3_bytes(encoded),
        ".pt",
    )
    atomic_write(target, encoded)
    return target


def verify_checkpoint(
    path: Path,
    config: ComparisonConfig,
    commit: str,
    hashes: dict[str, str],
) -> dict[str, object]:
    raw_payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(raw_payload, dict):
        raise TypeError("comparison checkpoint must contain a mapping")
    payload = cast(dict[str, object], raw_payload)
    if payload.get("format") != "phase_fourier_shared_positionwise_comparison.v1":
        raise ValueError("comparison checkpoint format differs")
    if payload.get("author") != AUTHOR:
        raise ValueError("comparison checkpoint author differs")
    if payload.get("experiment_config") != asdict(config):
        raise ValueError("comparison checkpoint config differs")
    if payload.get("seed_provenance") != SEED_PROVENANCE:
        raise ValueError("comparison checkpoint seed provenance differs")
    if payload.get("git_commit") != commit:
        raise ValueError("comparison checkpoint commit differs")
    if payload.get("source_hashes") != hashes:
        raise ValueError("comparison checkpoint source hashes differ")
    shared_state = payload.get("shared_model_state")
    positionwise_state = payload.get("positionwise_model_state")
    if not isinstance(shared_state, dict) or not isinstance(positionwise_state, dict):
        raise TypeError("comparison checkpoint model state is missing")
    typed_shared_state = cast(dict[str, Tensor], shared_state)
    typed_positionwise_state = cast(dict[str, Tensor], positionwise_state)
    shared = PhaseFullAdderCircuit()
    positionwise = PositionwisePhaseFullAdderCircuit(config.maximum_width)
    shared.load_state_dict(typed_shared_state)
    positionwise.load_state_dict(typed_positionwise_state)
    return {
        "restricted_load": "passed",
        "shared_parameters": sum(
            parameter.numel() for parameter in shared.parameters()
        ),
        "positionwise_parameters": sum(
            parameter.numel() for parameter in positionwise.parameters()
        ),
    }


def write_bundle(
    output_root: Path,
    stamp: str,
    members: list[Path],
) -> Path:
    temporary = output_root / ".phase_calculator_comparison_bundle.partial"
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for member in members:
            archive.write(member, arcname=member.name)
    target = artifact_path(
        output_root,
        "phase_fourier_shared_positionwise_bundle",
        stamp,
        sha3_file(temporary),
        ".zip",
    )
    os.replace(temporary, target)
    return target


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output_root = DEFAULT_OUTPUT_ROOT.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    commit = require_clean_tracked_worktree()
    roots = fresh_named_seed_roots(("training", "evaluation"))
    config = ComparisonConfig(
        training_root_seed_hex=roots["training"],
        evaluation_root_seed_hex=roots["evaluation"],
    )
    hashes = source_hashes()
    stamp = timestamp()
    start_record = write_start_record(config, output_root, stamp, commit, hashes)
    print(
        json.dumps(
            {
                "event": "start",
                "seed_provenance": SEED_PROVENANCE,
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
    shared, shared_losses = train_phase_adder_end_to_end(training)
    positionwise, positionwise_losses = train_positionwise_phase_adder_end_to_end(
        training,
        maximum_width=config.maximum_width,
    )
    samples = sampled_pairs(config)
    evaluation = {
        "shared": evaluate(shared, config, samples),
        "positionwise": evaluate(positionwise, config, samples),
    }
    checkpoint = write_checkpoint(
        shared,
        positionwise,
        config,
        output_root,
        stamp,
        commit,
        hashes,
    )
    checkpoint_verification = verify_checkpoint(
        checkpoint,
        config,
        commit,
        hashes,
    )
    result = {
        "format": "phase_fourier_shared_positionwise_result.v1",
        "author": AUTHOR,
        "experiment_config": asdict(config),
        "seed_provenance": SEED_PROVENANCE,
        "derived_seeds": {
            "matched_model_initialization": config.initialization_seed,
            "evaluation_operand_pairs": config.evaluation_seed,
        },
        "precision": "float32",
        "git_commit": commit,
        "source_hashes": hashes,
        "comparison_law": {
            "shared": "one 2x8 Walsh coefficient cell reused at every bit",
            "positionwise": "one independent 2x8 Walsh coefficient cell per bit",
            "matched": [
                "whole-addition training panels",
                "latent scalar carry and two outputs per bit",
                "Adam optimizer, learning rate, steps, and initialization seed",
                "evaluation operand pairs and threshold decoder",
            ],
            "intentional_difference": "coefficient tying and resulting parameter count",
        },
        "parameter_counts": {
            "shared": sum(parameter.numel() for parameter in shared.parameters()),
            "positionwise": sum(
                parameter.numel() for parameter in positionwise.parameters()
            ),
        },
        "training_exposure": {
            "panels_per_step": {
                str(width): (1 << width) ** 2 for width in config.training_widths
            },
            "bit_positions_per_step": sum(config.training_widths),
            "positionwise_panel_uses_per_step": [
                sum(width > position for width in config.training_widths)
                for position in range(config.maximum_width)
            ],
        },
        "training": {
            "shared_loss": shared_losses,
            "positionwise_loss": positionwise_losses,
        },
        "evaluation": evaluation,
        "checkpoint": str(checkpoint),
        "checkpoint_sha3_256": sha3_file(checkpoint),
        "checkpoint_verification": checkpoint_verification,
        "start_record": str(start_record),
        "start_record_sha3_256": sha3_file(start_record),
    }
    result_payload = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
    result_path = artifact_path(
        output_root,
        "phase_fourier_shared_positionwise_result",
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
                "evaluation": evaluation,
                "result": str(result_path),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
