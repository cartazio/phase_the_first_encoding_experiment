#!/usr/bin/env python3
"""Run an exploratory typed six-of-64 recovery comparison.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import time
import zipfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo

import torch
from torch import Tensor, nn

from phase_the_first.randomness import (
    SEED_PROVENANCE,
    fresh_named_seed_roots,
    validate_seed_root_hex,
)
from phase_the_first.typed_program_controllers import (
    ContinuousFitConfig,
    ScalarCMLConfig,
    ScalarControllerResult,
    SparseFitConfig,
    TypedControllerResult,
    fit_dense_typed,
    fit_matched_mlp,
    run_scalar_cml,
    run_typed_controller,
)
from phase_the_first.typed_program_models import (
    DenseTypedWord,
    HardTypedWord,
    MatchedRecurrentMLP,
    ScalarCoordinateWord,
)
from phase_the_first.typed_program_recovery import (
    RecoveryDataset,
    RecoveryDatasetConfig,
    TypedProgramDictionary,
    apply_transition_depths,
    build_typed_program_dictionary,
    generate_recovery_dataset,
    support_metrics,
    teacher_matrix,
)

AUTHOR = "Carter Schonwald"
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_ROOT = ROOT / "runs/typed_program_recovery"
README_SOURCE = Path(__file__).resolve().with_name("README.md")
SOURCE_PATHS = (
    Path(__file__).resolve(),
    README_SOURCE,
    ROOT / "src/phase_the_first/randomness.py",
    ROOT / "src/phase_the_first/typed_program_recovery.py",
    ROOT / "src/phase_the_first/typed_program_models.py",
    ROOT / "src/phase_the_first/typed_program_controllers.py",
)
ROOT_NAMES = (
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
)


type EndpointModel = (
    DenseTypedWord | HardTypedWord | ScalarCoordinateWord | MatchedRecurrentMLP
)


@dataclass(frozen=True)
class ExploratoryConfig:
    training_samples: int = 32
    validation_samples: int = 32
    probe_samples: int = 4
    evaluation_samples: int = 64
    training_maximum_depth: int = 8
    training_noise_standard_deviation: float = 1.0e-3
    continuous_steps: int = 300
    sparse_initial_steps: int = 80
    sparse_probation_steps: int = 40
    sparse_final_steps: int = 80
    sparse_events: int = 8
    exhaustive_swap_diagnostics: bool = True
    scalar_collection_steps: int = 20
    learning_rate: float = 2.0e-2
    group_shrinkage: float = 1.0e-3


def sha3_bytes(payload: bytes) -> str:
    return hashlib.sha3_256(payload).hexdigest()


def sha3_file(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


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


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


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
    return {
        str(path.relative_to(ROOT)): sha3_file(path)
        for path in SOURCE_PATHS
    }


def load_or_elect_roots(replay_path: Path | None) -> tuple[dict[str, str], str]:
    if replay_path is None:
        return fresh_named_seed_roots(ROOT_NAMES), SEED_PROVENANCE
    raw = cast(object, json.loads(replay_path.read_text(encoding="utf-8")))
    if not isinstance(raw, dict):
        raise TypeError("replay roots file must contain a JSON object")
    typed_raw = cast(dict[str, object], raw)
    roots_value = typed_raw.get("seed_roots", typed_raw)
    if not isinstance(roots_value, dict):
        raise TypeError("replay seed_roots must be a JSON object")
    typed_roots = cast(dict[object, object], roots_value)
    if any(
        not isinstance(name, str) or not isinstance(value, str)
        for name, value in typed_roots.items()
    ):
        raise TypeError("replay root names and values must be strings")
    roots = {
        cast(str, name): cast(str, value)
        for name, value in typed_roots.items()
    }
    if set(roots) != set(ROOT_NAMES):
        raise ValueError("replay roots must provide exactly the declared root names")
    for root in roots.values():
        validate_seed_root_hex(root)
    if len(set(roots.values())) != len(roots):
        raise ValueError("replay roots must remain pairwise distinct")
    return roots, f"explicit replay from {replay_path.resolve()}"


def write_json_artifact(
    output_root: Path,
    description: str,
    stamp: str,
    value: object,
) -> Path:
    payload = json_bytes(value)
    target = artifact_path(
        output_root, description, stamp, sha3_bytes(payload), ".json"
    )
    atomic_write(target, payload)
    return target


def fixed_depth_dataset(
    dictionary: TypedProgramDictionary,
    *,
    dataset_root_seed_hex: str,
    sample_count: int,
    depth: int,
) -> RecoveryDataset:
    base = generate_recovery_dataset(
        dictionary,
        RecoveryDatasetConfig(
            dataset_root_seed_hex=dataset_root_seed_hex,
            sample_count=sample_count,
            maximum_depth=1,
        ),
    )
    depths = torch.full((sample_count,), depth, dtype=torch.int64)
    targets = apply_transition_depths(
        base.initial, teacher_matrix(dictionary), depths
    )
    return RecoveryDataset(initial=base.initial, depths=depths, targets=targets)


@torch.no_grad()
def endpoint_metrics(model: EndpointModel, dataset: RecoveryDataset) -> dict[str, float]:
    prediction = model(dataset.initial, dataset.depths)
    residual = prediction - dataset.targets
    mse = float(torch.mean(residual.square()))
    target_energy = float(torch.mean(dataset.targets.square()))
    return {
        "mse": mse,
        "normalized_mse": mse / max(target_energy, torch.finfo(torch.float64).tiny),
        "maximum_absolute_error": float(torch.max(torch.abs(residual))),
        "target_mean_square": target_energy,
    }


def runtime_record() -> dict[str, object]:
    return {
        "platform": platform.platform(),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cuda_device": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
        "torch_threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


def timed_arm[T](name: str, operation: Callable[[], T]) -> tuple[T, float]:
    print(json.dumps({"event": "arm_start", "arm": name}), flush=True)
    start = time.perf_counter()
    result = operation()
    elapsed = time.perf_counter() - start
    print(
        json.dumps({"event": "arm_complete", "arm": name, "seconds": elapsed}),
        flush=True,
    )
    return result, elapsed


def state_dict_payload(model: nn.Module) -> dict[str, Tensor]:
    return {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
    }


def checkpoint_bytes(
    *,
    config: ExploratoryConfig,
    roots: dict[str, str],
    commit: str,
    dense: DenseTypedWord,
    shrinkage: DenseTypedWord,
    typed: HardTypedWord,
    random: HardTypedWord,
    scalar: ScalarCoordinateWord,
    mlp: MatchedRecurrentMLP,
) -> bytes:
    payload = {
        "format": "typed_six_of_64_corrected_checkpoint.v1",
        "author": AUTHOR,
        "config": asdict(config),
        "seed_roots": roots,
        "git_commit": commit,
        "models": {
            "dense_typed": state_dict_payload(dense),
            "group_shrinkage": state_dict_payload(shrinkage),
            "typed_cml": state_dict_payload(typed),
            "random_birth_death": state_dict_payload(random),
            "scalar_cml": state_dict_payload(scalar),
            "matched_mlp": state_dict_payload(mlp),
        },
        "supports": {
            "typed_cml": typed.support,
            "random_birth_death": random.support,
            "scalar_cml": scalar.support,
        },
    }
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    return buffer.getvalue()


def verify_checkpoint(path: Path, commit: str) -> dict[str, object]:
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict):
        raise TypeError("restricted checkpoint root must be a dictionary")
    typed = cast(dict[str, object], loaded)
    if typed.get("format") != "typed_six_of_64_corrected_checkpoint.v1":
        raise ValueError("restricted checkpoint format mismatch")
    if typed.get("git_commit") != commit:
        raise ValueError("restricted checkpoint commit mismatch")
    models = typed.get("models")
    if not isinstance(models, dict):
        raise TypeError("restricted checkpoint models must be a dictionary")
    typed_models = cast(dict[str, object], models)
    if set(typed_models) != {
        "dense_typed",
        "group_shrinkage",
        "typed_cml",
        "random_birth_death",
        "scalar_cml",
        "matched_mlp",
    }:
        raise ValueError("restricted checkpoint model set mismatch")
    return {"restricted_load": "passed", "model_count": len(typed_models)}


def write_bundle(
    output_root: Path,
    stamp: str,
    members: tuple[Path, ...],
) -> Path:
    temporary = output_root / ".typed_program_recovery_bundle.partial"
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for member in members:
            arcname = (
                str(member.relative_to(ROOT))
                if member.is_relative_to(ROOT)
                else member.name
            )
            archive.write(member, arcname=arcname)
    target = artifact_path(
        output_root,
        "typed_six_of_64_corrected_bundle",
        stamp,
        sha3_file(temporary),
        ".zip",
    )
    os.replace(temporary, target)
    return target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--replay-roots",
        type=Path,
        help="explicit prior start/result JSON; omitted means fresh OS-entropy roots",
    )
    parser.add_argument("--continuous-steps", type=int, default=300)
    parser.add_argument("--sparse-events", type=int, default=8)
    parser.add_argument("--group-shrinkage", type=float, default=1.0e-3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output_root = cast(Path, args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    commit = require_clean_tracked_worktree()
    replay_path = cast(Path | None, args.replay_roots)
    roots, seed_provenance = load_or_elect_roots(replay_path)
    config = ExploratoryConfig(
        continuous_steps=cast(int, args.continuous_steps),
        sparse_events=cast(int, args.sparse_events),
        group_shrinkage=cast(float, args.group_shrinkage),
    )
    hashes = source_hashes()
    stamp = timestamp()
    start_record_value = {
        "format": "typed_six_of_64_corrected_start.v1",
        "author": AUTHOR,
        "status": "started",
        "timestamp_nyc": stamp,
        "git_commit": commit,
        "tracked_worktree": "clean",
        "config": asdict(config),
        "seed_roots": roots,
        "seed_provenance": seed_provenance,
        "source_hashes": hashes,
        "runtime": runtime_record(),
    }
    start_record = write_json_artifact(
        output_root, "typed_six_of_64_corrected_start", stamp, start_record_value
    )
    print(
        json.dumps(
            {"event": "start", "start_record": str(start_record)},
            sort_keys=True,
        ),
        flush=True,
    )

    dictionary = build_typed_program_dictionary(roots["dictionary"])
    training = generate_recovery_dataset(
        dictionary,
        RecoveryDatasetConfig(
            roots["training_data"],
            sample_count=config.training_samples,
            maximum_depth=config.training_maximum_depth,
            noise_standard_deviation=config.training_noise_standard_deviation,
        ),
    )
    admission = generate_recovery_dataset(
        dictionary,
        RecoveryDatasetConfig(
            roots["validation_data"],
            sample_count=config.validation_samples,
            maximum_depth=config.training_maximum_depth,
        ),
    )
    probe = generate_recovery_dataset(
        dictionary,
        RecoveryDatasetConfig(
            roots["controller_probe_data"],
            sample_count=config.probe_samples,
            maximum_depth=config.training_maximum_depth,
        ),
    )
    untouched_test = generate_recovery_dataset(
        dictionary,
        RecoveryDatasetConfig(
            roots["diagnostics"],
            sample_count=config.validation_samples,
            maximum_depth=config.training_maximum_depth,
        ),
    )
    depth_64 = fixed_depth_dataset(
        dictionary,
        dataset_root_seed_hex=roots["evaluation_data"],
        sample_count=config.evaluation_samples,
        depth=64,
    )
    depth_128 = fixed_depth_dataset(
        dictionary,
        dataset_root_seed_hex=roots["evaluation_data"],
        sample_count=config.evaluation_samples,
        depth=128,
    )
    continuous_config = ContinuousFitConfig(
        steps=config.continuous_steps,
        learning_rate=config.learning_rate,
    )
    shrinkage_config = ContinuousFitConfig(
        steps=config.continuous_steps,
        learning_rate=config.learning_rate,
        group_shrinkage=config.group_shrinkage,
    )
    sparse_config = SparseFitConfig(
        initial_steps=config.sparse_initial_steps,
        probation_steps=config.sparse_probation_steps,
        final_steps=config.sparse_final_steps,
        event_count=config.sparse_events,
        learning_rate=config.learning_rate,
        exhaustive_swap_diagnostics=config.exhaustive_swap_diagnostics,
    )
    scalar_config = ScalarCMLConfig(
        initial_steps=config.sparse_initial_steps,
        collection_steps=config.scalar_collection_steps,
        final_steps=config.sparse_final_steps,
        event_count=config.sparse_events,
        learning_rate=config.learning_rate,
    )

    def train_dense() -> DenseTypedWord:
        model = DenseTypedWord(
            dictionary,
            training_root_seed_hex=roots["training_initialization"],
        )
        fit_dense_typed(model, training, config=continuous_config)
        return model

    def train_shrinkage() -> DenseTypedWord:
        model = DenseTypedWord(
            dictionary,
            training_root_seed_hex=roots["training_initialization"],
        )
        fit_dense_typed(model, training, config=shrinkage_config)
        return model

    def train_typed() -> TypedControllerResult:
        return run_typed_controller(
            dictionary,
            training,
            admission,
            probe,
            training_root_seed_hex=roots["training_initialization"],
            support_root_seed_hex=roots["initial_support"],
            controller_root_seed_hex=roots["typed_controller"],
            config=sparse_config,
            policy="typed_cml",
        )

    def train_random() -> TypedControllerResult:
        return run_typed_controller(
            dictionary,
            training,
            admission,
            probe,
            training_root_seed_hex=roots["training_initialization"],
            support_root_seed_hex=roots["initial_support"],
            controller_root_seed_hex=roots["random_controller"],
            config=sparse_config,
            policy="random_birth_death",
        )

    def train_scalar() -> ScalarControllerResult:
        return run_scalar_cml(
            dictionary,
            training,
            probe,
            training_root_seed_hex=roots["training_initialization"],
            support_root_seed_hex=roots["initial_support"],
            controller_root_seed_hex=roots["scalar_controller"],
            config=scalar_config,
        )

    def train_mlp() -> MatchedRecurrentMLP:
        model = MatchedRecurrentMLP(
            training_root_seed_hex=roots["training_initialization"]
        )
        fit_matched_mlp(model, training, config=continuous_config)
        return model

    dense, dense_seconds = timed_arm("dense_typed", train_dense)
    shrinkage, shrinkage_seconds = timed_arm(
        "group_shrinkage", train_shrinkage
    )
    typed_result, typed_seconds = timed_arm(
        "typed_cml", train_typed
    )
    random_result, random_seconds = timed_arm(
        "random_birth_death", train_random
    )
    scalar_result, scalar_seconds = timed_arm(
        "scalar_cml", train_scalar
    )
    mlp, mlp_seconds = timed_arm("matched_mlp", train_mlp)

    models: dict[str, EndpointModel] = {
        "dense_typed": dense,
        "group_shrinkage": shrinkage,
        "typed_cml": typed_result.model,
        "random_birth_death": random_result.model,
        "scalar_cml": scalar_result.model,
        "matched_mlp": mlp,
    }
    elapsed: dict[str, float] = {
        "dense_typed": dense_seconds,
        "group_shrinkage": shrinkage_seconds,
        "typed_cml": typed_seconds,
        "random_birth_death": random_seconds,
        "scalar_cml": scalar_seconds,
        "matched_mlp": mlp_seconds,
    }
    evaluations: dict[str, object] = {
        name: {
            "untouched_test_depth_1_to_8": endpoint_metrics(
                model, untouched_test
            ),
            "fixed_depth_64": endpoint_metrics(model, depth_64),
            "fixed_depth_128": endpoint_metrics(model, depth_128),
        }
        for name, model in models.items()
    }
    support_records: dict[str, object] = {
        "dense_typed": asdict(
            support_metrics(dictionary, dense.strongest_atom_per_family())
        ),
        "group_shrinkage": asdict(
            support_metrics(dictionary, shrinkage.strongest_atom_per_family())
        ),
        "typed_cml": asdict(
            support_metrics(dictionary, typed_result.model.support)
        ),
        "random_birth_death": asdict(
            support_metrics(dictionary, random_result.model.support)
        ),
        "scalar_cml": asdict(
            support_metrics(
                dictionary, scalar_result.model.selected_atom_ids()
            )
        ),
        "matched_mlp": None,
    }
    checkpoint_payload = checkpoint_bytes(
        config=config,
        roots=roots,
        commit=commit,
        dense=dense,
        shrinkage=shrinkage,
        typed=typed_result.model,
        random=random_result.model,
        scalar=scalar_result.model,
        mlp=mlp,
    )
    checkpoint = artifact_path(
        output_root,
        "typed_six_of_64_corrected_checkpoint",
        stamp,
        sha3_bytes(checkpoint_payload),
        ".pt",
    )
    atomic_write(checkpoint, checkpoint_payload)
    checkpoint_verification = verify_checkpoint(checkpoint, commit)
    result_value: dict[str, object] = {
        "format": "typed_six_of_64_corrected_result.v1",
        "author": AUTHOR,
        "status": "complete",
        "timestamp_nyc": stamp,
        "git_commit": commit,
        "tracked_worktree_at_start": "clean",
        "config": asdict(config),
        "seed_roots": roots,
        "seed_provenance": seed_provenance,
        "source_hashes": hashes,
        "dictionary": {
            "legal_atoms": len(dictionary.legal_atoms),
            "illegal_sentinels": len(dictionary.illegal_sentinels),
            "teacher_atom_ids": dictionary.teacher_atom_ids,
            "teacher_equivalence_classes": sorted(
                dictionary.teacher_equivalence_classes
            ),
            "physical_representation": "paired-real float64",
            "native_complex_reference": "forward/VJP exact; SGD frozen tolerance",
        },
        "evaluations": evaluations,
        "support_metrics": support_records,
        "controller_accounting": {
            "typed_cml": {
                "initial_support": typed_result.initial_support,
                "final_support": typed_result.model.support,
                "optimizer_steps": typed_result.optimizer_steps,
                "attempted_optimizer_steps": typed_result.attempted_optimizer_steps,
                "branch_optimizer_steps": typed_result.branch_optimizer_steps,
                "candidate_branch_trials": typed_result.candidate_branch_trials,
                "selector_probes": typed_result.selector_probes,
                "birth_vjp_evaluations": typed_result.birth_vjp_evaluations,
                "deletion_interventions": typed_result.deletion_interventions,
                "probe_target_queries": typed_result.probe_target_queries,
                "admission_target_queries": typed_result.admission_target_queries,
                "training_target_exposures": typed_result.training_target_exposures,
                "retained_training_target_exposures": (
                    typed_result.retained_training_target_exposures
                ),
                "accepted_events": typed_result.accepted_events,
                "events": [asdict(event) for event in typed_result.events],
            },
            "random_birth_death": {
                "initial_support": random_result.initial_support,
                "final_support": random_result.model.support,
                "optimizer_steps": random_result.optimizer_steps,
                "attempted_optimizer_steps": random_result.attempted_optimizer_steps,
                "branch_optimizer_steps": random_result.branch_optimizer_steps,
                "candidate_branch_trials": random_result.candidate_branch_trials,
                "selector_probes": random_result.selector_probes,
                "birth_vjp_evaluations": random_result.birth_vjp_evaluations,
                "deletion_interventions": random_result.deletion_interventions,
                "probe_target_queries": random_result.probe_target_queries,
                "admission_target_queries": random_result.admission_target_queries,
                "training_target_exposures": random_result.training_target_exposures,
                "retained_training_target_exposures": (
                    random_result.retained_training_target_exposures
                ),
                "accepted_events": random_result.accepted_events,
                "events": [asdict(event) for event in random_result.events],
            },
            "scalar_cml": {
                "initial_support": scalar_result.initial_support,
                "final_support": scalar_result.model.support,
                "optimizer_steps": scalar_result.optimizer_steps,
                "selector_probes": scalar_result.selector_probes,
                "events": [asdict(event) for event in scalar_result.events],
            },
        },
        "resource_accounting": {
            "mutable_real_scalars": {
                "dense_typed": dense.mutable_parameter_count,
                "group_shrinkage": shrinkage.mutable_parameter_count,
                "typed_cml": typed_result.model.mutable_parameter_count,
                "random_birth_death": random_result.model.mutable_parameter_count,
                "scalar_cml": scalar_result.model.mutable_parameter_count,
                "matched_mlp": mlp.mutable_parameter_count,
            },
            "wall_seconds": elapsed,
            "scalar_contribution_semantics": "mean per-example gradient square",
        },
        "checkpoint": {
            "filename": checkpoint.name,
            "sha3_256": sha3_file(checkpoint),
            **checkpoint_verification,
        },
        "runtime": runtime_record(),
    }
    result_path = write_json_artifact(
        output_root,
        "typed_six_of_64_corrected_result",
        stamp,
        result_value,
    )
    bundle = write_bundle(
        output_root,
        stamp,
        (*SOURCE_PATHS, start_record, checkpoint, result_path),
    )
    print(
        json.dumps(
            {
                "event": "complete",
                "result": str(result_path),
                "checkpoint": str(checkpoint),
                "bundle": str(bundle),
                "bundle_sha3_256": sha3_file(bundle),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
