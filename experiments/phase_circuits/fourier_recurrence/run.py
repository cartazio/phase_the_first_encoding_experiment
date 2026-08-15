#!/usr/bin/env python3
"""Run the held-out-stage complex Fourier recurrence treatment.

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
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo

import torch

from phase_the_first.fourier_recurrence_experiment import (
    LEARNED_MODEL_NAMES,
    ROOT_NAMES,
    FourierRecurrenceConfig,
    LearnedFourierModel,
    derive_seed,
    evaluate_final_fourier_recurrence,
    evaluate_fourier_recurrence,
    evaluate_training_objectives,
    load_or_elect_roots,
    resource_accounting,
    restore_fourier_models,
    train_fourier_recurrence,
)

AUTHOR = "Carter Schonwald"
ROOT = Path(__file__).resolve().parents[3]
MECHANISM_SOURCE = ROOT / "src/phase_the_first/fourier_recurrence.py"
EXPERIMENT_SOURCE = ROOT / "src/phase_the_first/fourier_recurrence_experiment.py"
RANDOMNESS_SOURCE = ROOT / "src/phase_the_first/randomness.py"
VERIFICATION_SOURCE = ROOT / "src/phase_the_first/artifact_verification.py"
README_SOURCE = Path(__file__).resolve().with_name("README.md")
VERIFIER_SOURCE = Path(__file__).resolve().with_name("verify.py")
DEFAULT_OUTPUT_ROOT = ROOT / "runs/fourier_recurrence"
ARTIFACT_VERSION = 2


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
    return root / (f"{description}_v{ARTIFACT_VERSION}_{stamp}_{digest[:12]}{suffix}")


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


def source_paths() -> tuple[Path, ...]:
    return (
        Path(__file__).resolve(),
        MECHANISM_SOURCE,
        EXPERIMENT_SOURCE,
        RANDOMNESS_SOURCE,
        VERIFICATION_SOURCE,
        README_SOURCE,
        VERIFIER_SOURCE,
    )


def source_hashes() -> dict[str, str]:
    return {
        str(source.relative_to(ROOT)): sha3_file(source) for source in source_paths()
    }


def snapshot_sources(output_root: Path, stamp: str) -> list[Path]:
    snapshots: list[Path] = []
    for source in source_paths():
        payload = source.read_bytes()
        target = artifact_path(
            output_root,
            f"fourier_recurrence_source_{source.stem}",
            stamp,
            sha3_bytes(payload),
            source.suffix,
        )
        atomic_write(target, payload)
        snapshots.append(target)
    return snapshots


def derived_seeds(config: FourierRecurrenceConfig) -> dict[str, object]:
    return {
        "shared_core": config.shared_initialization_seed,
        "stagewise_bank": config.stagewise_initialization_seed,
        "training_panels": {
            str(length): derive_seed(
                config.training_root_seed_hex,
                f"training-input/length-{length}",
            )
            for length in config.training_lengths
        },
        "evaluation_left": {
            str(length): derive_seed(
                config.evaluation_root_seed_hex,
                f"evaluation-left/length-{length}",
            )
            for length in config.evaluation_lengths
        },
        "evaluation_right": {
            str(length): derive_seed(
                config.evaluation_root_seed_hex,
                f"evaluation-right/length-{length}",
            )
            for length in config.evaluation_lengths
        },
    }


def write_start_record(
    config: FourierRecurrenceConfig,
    roots: dict[str, str],
    seed_provenance: str,
    output_root: Path,
    stamp: str,
    commit: str,
    hashes: dict[str, str],
) -> Path:
    record = {
        "format": "factored_complex_fourier_recurrence_start.v2",
        "author": AUTHOR,
        "status": "started",
        "experiment_config": asdict(config),
        "seed_roots": roots,
        "seed_provenance": seed_provenance,
        "derived_seeds": derived_seeds(config),
        "git_commit": commit,
        "source_hashes": hashes,
    }
    payload = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode()
    target = artifact_path(
        output_root,
        "factored_complex_fourier_recurrence_start",
        stamp,
        sha3_bytes(payload),
        ".json",
    )
    atomic_write(target, payload)
    return target


def write_checkpoint(
    selected_models: dict[str, LearnedFourierModel],
    final_models: dict[str, LearnedFourierModel],
    selection: dict[str, object],
    config: FourierRecurrenceConfig,
    seed_provenance: str,
    output_root: Path,
    stamp: str,
    commit: str,
    hashes: dict[str, str],
) -> Path:
    payload = {
        "format": "factored_complex_fourier_recurrence_checkpoint.v2",
        "author": AUTHOR,
        "experiment_config": asdict(config),
        "seed_provenance": seed_provenance,
        "git_commit": commit,
        "source_hashes": hashes,
        "selection": selection,
        "selected_model_states": {
            name: model.state_dict() for name, model in selected_models.items()
        },
        "final_model_states": {
            name: model.state_dict() for name, model in final_models.items()
        },
    }
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    encoded = buffer.getvalue()
    target = artifact_path(
        output_root,
        "factored_complex_fourier_recurrence_checkpoint",
        stamp,
        sha3_bytes(encoded),
        ".pt",
    )
    atomic_write(target, encoded)
    return target


def verify_checkpoint(
    path: Path,
    config: FourierRecurrenceConfig,
    commit: str,
    hashes: dict[str, str],
    seed_provenance: str,
    selection: dict[str, object],
) -> dict[str, object]:
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        raise TypeError("Fourier checkpoint must contain a mapping")
    payload = cast(dict[str, object], raw)
    if payload.get("format") != "factored_complex_fourier_recurrence_checkpoint.v2":
        raise ValueError("Fourier checkpoint format differs")
    if payload.get("experiment_config") != asdict(config):
        raise ValueError("Fourier checkpoint config differs")
    for name, expected in (
        ("git_commit", commit),
        ("source_hashes", hashes),
        ("seed_provenance", seed_provenance),
    ):
        if payload.get(name) != expected:
            raise ValueError(f"Fourier checkpoint {name} differs")
    if payload.get("selection") != selection:
        raise ValueError("Fourier checkpoint selection differs")
    selected_models = restore_fourier_models(
        payload.get("selected_model_states"),
        maximum_stage_count=config.maximum_stage_count,
    )
    final_models = restore_fourier_models(
        payload.get("final_model_states"),
        maximum_stage_count=config.maximum_stage_count,
    )
    return {
        "restricted_load": "passed",
        "real_scalar_counts": {
            name: 2 * sum(parameter.numel() for parameter in model.parameters())
            for name, model in selected_models.items()
        },
        "selected_model_count": len(selected_models),
        "final_model_count": len(final_models),
    }


def write_bundle(output_root: Path, stamp: str, members: list[Path]) -> Path:
    temporary = output_root / ".fourier_recurrence_bundle.partial"
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for member in members:
            archive.write(member, arcname=member.name)
    target = artifact_path(
        output_root,
        "factored_complex_fourier_recurrence_bundle",
        stamp,
        sha3_file(temporary),
        ".zip",
    )
    os.replace(temporary, target)
    return target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--replay-roots", type=Path)
    parser.add_argument("--steps", type=int, default=2_000)
    parser.add_argument("--training-examples", type=int, default=64)
    parser.add_argument("--evaluation-examples", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output_root = cast(Path, args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    commit = require_clean_tracked_worktree()
    roots, seed_provenance = load_or_elect_roots(cast(Path | None, args.replay_roots))
    if set(roots) != set(ROOT_NAMES):
        raise ValueError("Fourier root election returned the wrong domains")
    config = FourierRecurrenceConfig(
        initialization_root_seed_hex=roots["model_initialization"],
        training_root_seed_hex=roots["training_panels"],
        evaluation_root_seed_hex=roots["evaluation_panels"],
        steps=cast(int, args.steps),
        training_examples_per_length=cast(int, args.training_examples),
        evaluation_examples_per_length=cast(int, args.evaluation_examples),
    )
    hashes = source_hashes()
    stamp = timestamp()
    start_record = write_start_record(
        config,
        roots,
        seed_provenance,
        output_root,
        stamp,
        commit,
        hashes,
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
    training_start = time.perf_counter()
    outcome = train_fourier_recurrence(config)
    training_seconds = time.perf_counter() - training_start
    print(
        json.dumps({"event": "training_complete", "seconds": training_seconds}),
        flush=True,
    )
    evaluation_start = time.perf_counter()
    evaluation = evaluate_fourier_recurrence(outcome, config)
    final_evaluation = evaluate_final_fourier_recurrence(outcome, config)
    evaluation_seconds = time.perf_counter() - evaluation_start
    selected_models = {
        name: model
        for name, model in outcome.models().items()
        if name in LEARNED_MODEL_NAMES and model is not None
    }
    final_models = {
        name: model
        for name, model in outcome.final_models().items()
        if name in LEARNED_MODEL_NAMES and model is not None
    }
    selected_trained_models = {
        name: model
        for name, model in selected_models.items()
        if name != "transported_shared"
    }
    final_trained_models = {
        name: model
        for name, model in final_models.items()
        if name != "transported_shared"
    }
    selection: dict[str, object] = {
        "policy": "minimum full-batch training objective before optimizer update",
        "uses_evaluation_data": False,
        "best_preupdate_loss_by_model": outcome.best_preupdate_losses,
        "best_preupdate_step_by_model": outcome.best_preupdate_steps,
        "selected_state_objective_by_model": evaluate_training_objectives(
            selected_trained_models,
            config,
        ),
        "final_state_objective_by_model": evaluate_training_objectives(
            final_trained_models,
            config,
        ),
        "final_postupdate_step": config.steps,
    }
    checkpoint = write_checkpoint(
        selected_models,
        final_models,
        selection,
        config,
        seed_provenance,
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
        seed_provenance,
        selection,
    )
    result: dict[str, object] = {
        "format": "factored_complex_fourier_recurrence_result.v2",
        "author": AUTHOR,
        "status": "complete",
        "experiment_config": asdict(config),
        "treatment_axes": {
            "storage": "native complex64",
            "twiddles": "analytic forward radix-2 schedule",
            "learned_object": "complex 2x2 butterfly core",
            "checkpoint_selection": selection["policy"],
            "held_out_physical_stages": list(
                range(config.trained_stage_count, config.maximum_stage_count)
            ),
        },
        "seed_roots": roots,
        "seed_provenance": seed_provenance,
        "derived_seeds": derived_seeds(config),
        "git_commit": commit,
        "source_hashes": hashes,
        "resource_accounting": resource_accounting(config),
        "training": {
            "losses": outcome.losses,
            "optimizer_steps_per_learned_arm": config.steps,
            "wall_seconds": training_seconds,
            "selection": selection,
        },
        "evaluation": evaluation,
        "final_evaluation": final_evaluation,
        "evaluation_wall_seconds": evaluation_seconds,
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
        "factored_complex_fourier_recurrence_result",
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
