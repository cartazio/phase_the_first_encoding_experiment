"""Run the exact GF(257) radix-2 recurrence treatment with v2 evidence."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, cast

from phase_the_first.evidence import (
    BundleMember,
    CheckpointHeader,
    ExecutionIdentity,
    atomic_write,
    canonical_json_bytes,
    content_addressed_path,
    sha3_file,
    snapshot_source_closure,
    timestamp_nyc,
    write_bundle,
)
from phase_the_first.toolchains import admit_local_patched_torch

if TYPE_CHECKING:
    from phase_the_first.gf257_ntt_experiment import GF257NTTConfig

AUTHOR = "Carter Schonwald"
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_ROOT = ROOT / "runs/gf257_ntt_recurrence"
ARTIFACT_VERSION = 2
START_FORMAT = "gf257_ntt_recurrence_start.v2"
RESULT_FORMAT = "gf257_ntt_recurrence_result.v2"
ROOT_NAMES = (
    "prefix_initialization",
    "balanced_initialization",
    "training_panels",
    "evaluation_panels",
)
SOURCE_PATHS = (
    Path("experiments/phase_circuits/gf257_ntt_recurrence/run.py"),
    Path("experiments/phase_circuits/gf257_ntt_recurrence/verify.py"),
    Path("experiments/phase_circuits/gf257_ntt_recurrence/README.md"),
    Path("pyproject.toml"),
    Path("uv.lock"),
    Path("scripts/verify_patched_torch.py"),
    Path("toolchains/pytorch/patched_torch.toml"),
    Path("src/phase_the_first/__init__.py"),
    Path("src/phase_the_first/gf257_ntt.py"),
    Path("src/phase_the_first/gf257_ntt_experiment.py"),
    Path("src/phase_the_first/randomness.py"),
    Path("src/phase_the_first/evidence/__init__.py"),
    Path("src/phase_the_first/evidence/artifact.py"),
    Path("src/phase_the_first/evidence/checkpoint.py"),
    Path("src/phase_the_first/evidence/git.py"),
    Path("src/phase_the_first/evidence/identity.py"),
    Path("src/phase_the_first/evidence/source.py"),
    Path("src/phase_the_first/toolchains/__init__.py"),
    Path("src/phase_the_first/toolchains/patched_torch.py"),
    Path("tests/test_evidence_artifacts.py"),
    Path("tests/test_evidence_headers.py"),
    Path("tests/test_gf257_ntt.py"),
    Path("tests/test_gf257_ntt_experiment.py"),
    Path("tests/test_toolchain_admission.py"),
    Path("tests/test_verify_patched_torch.py"),
)


def _load_replay(
    path: Path,
) -> tuple[GF257NTTConfig, dict[str, str], str, str]:
    from phase_the_first.gf257_ntt_experiment import config_from_json_value

    payload = path.read_bytes()
    value = cast(object, json.loads(payload))
    if not isinstance(value, dict):
        raise TypeError("GF257 replay record must be a JSON object")
    record = cast(dict[str, object], value)
    if record.get("format") not in {START_FORMAT, RESULT_FORMAT}:
        raise ValueError("GF257 replay record must use a v2 start or result format")
    config = config_from_json_value(record.get("experiment_config"))
    roots = {
        "prefix_initialization": config.prefix_initialization_root_seed_hex,
        "balanced_initialization": config.balanced_initialization_root_seed_hex,
        "training_panels": config.training_root_seed_hex,
        "evaluation_panels": config.evaluation_root_seed_hex,
    }
    return config, roots, f"explicit replay from {path.resolve()}", sha3_file(path)


def _fresh_config(
    *,
    training_examples: int,
    evaluation_examples: int,
) -> tuple[GF257NTTConfig, dict[str, str], str, None]:
    from phase_the_first.gf257_ntt_experiment import GF257NTTConfig
    from phase_the_first.randomness import SEED_PROVENANCE, fresh_named_seed_roots

    roots = fresh_named_seed_roots(ROOT_NAMES)
    return (
        GF257NTTConfig(
            prefix_initialization_root_seed_hex=roots["prefix_initialization"],
            balanced_initialization_root_seed_hex=roots["balanced_initialization"],
            training_root_seed_hex=roots["training_panels"],
            evaluation_root_seed_hex=roots["evaluation_panels"],
            training_examples_per_length=training_examples,
            evaluation_examples_per_length=evaluation_examples,
        ),
        roots,
        SEED_PROVENANCE,
        None,
    )


def derived_seeds(config: GF257NTTConfig) -> dict[str, object]:
    from phase_the_first.gf257_ntt_experiment import derive_seed

    return {
        "prefix_initialization": config.prefix_initialization_seed,
        "balanced_initialization": config.balanced_initialization_seed,
        "training_panels": {
            str(length): derive_seed(
                config.training_root_seed_hex,
                f"local-identification/length-{length}",
            )
            for length in config.training_lengths
        },
        "evaluation_left_panels": {
            str(length): derive_seed(
                config.evaluation_root_seed_hex,
                f"left-operands/length-{length}",
            )
            for length in config.evaluation_lengths
        },
        "evaluation_right_panels": {
            str(length): derive_seed(
                config.evaluation_root_seed_hex,
                f"right-operands/length-{length}",
            )
            for length in config.evaluation_lengths
        },
    }


def _write_json_artifact(
    output_root: Path,
    *,
    description: str,
    stamp: str,
    value: object,
) -> tuple[Path, bytes]:
    payload = canonical_json_bytes(value)
    path = content_addressed_path(
        output_root,
        description=description,
        format_version=ARTIFACT_VERSION,
        stamp=stamp,
        payload=payload,
        suffix=".json",
    )
    atomic_write(path, payload)
    return path, payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--training-examples", type=int, default=16)
    parser.add_argument("--evaluation-examples", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = cast(Path, args.output_root).resolve()
    execution = ExecutionIdentity.capture(
        ROOT,
        SOURCE_PATHS,
        command=(sys.executable, *sys.argv),
        working_directory=Path.cwd(),
    )
    toolchain_admission = admit_local_patched_torch(ROOT)

    import torch

    from phase_the_first.gf257_ntt_experiment import (
        evaluate_gf257_ntt,
        train_gf257_ntt,
    )

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    runtime_policy: dict[str, object] = {
        "device": "cpu",
        "torch_intraop_threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    replay = cast(Path | None, args.replay)
    if replay is None:
        config, roots, seed_provenance, parent_artifact_sha3 = _fresh_config(
            training_examples=cast(int, args.training_examples),
            evaluation_examples=cast(int, args.evaluation_examples),
        )
    else:
        config, roots, seed_provenance, parent_artifact_sha3 = _load_replay(
            replay.resolve(strict=True)
        )
    stamp = timestamp_nyc()
    seeds = derived_seeds(config)
    start = {
        "format": START_FORMAT,
        "author": AUTHOR,
        "status": "started",
        "experiment_config": asdict(config),
        "seed_roots": roots,
        "seed_provenance": seed_provenance,
        "derived_seeds": seeds,
        "execution": execution.payload(),
        "toolchain_admission": toolchain_admission,
        "runtime_policy": runtime_policy,
        "replay_parent_artifact_sha3_256": parent_artifact_sha3,
    }
    start_path, start_payload = _write_json_artifact(
        output_root,
        description="gf257_ntt_recurrence_start",
        stamp=stamp,
        value=start,
    )
    print(
        json.dumps(
            {
                "event": "start",
                "execution_id": execution.execution_id,
                "seed_provenance": seed_provenance,
                "start_record": str(start_path),
            },
            sort_keys=True,
        ),
        flush=True,
    )

    identification_started = time.perf_counter()
    outcome = train_gf257_ntt(config)
    identification_seconds = time.perf_counter() - identification_started
    evaluation_started = time.perf_counter()
    evaluation = evaluate_gf257_ntt(outcome, config)
    evaluation_seconds = time.perf_counter() - evaluation_started

    header = CheckpointHeader.capture(
        format_id=RESULT_FORMAT,
        format_version=ARTIFACT_VERSION,
        checkpoint_kind="evidence_snapshot",
        execution=execution,
        repository_root=ROOT,
        source_paths=SOURCE_PATHS,
        parent_checkpoint_sha3_256=parent_artifact_sha3,
    )
    if not header.git_unchanged_during_execution:
        raise RuntimeError("Git checkout state changed during GF257 execution")
    if not header.source_unchanged_during_execution:
        raise RuntimeError("causal source changed during GF257 execution")
    snapshots = snapshot_source_closure(
        output_root,
        ROOT,
        header.publication_source_closure,
        description_prefix="gf257_ntt_source",
        format_version=ARTIFACT_VERSION,
        stamp=stamp,
    )
    result = {
        "format": RESULT_FORMAT,
        "author": AUTHOR,
        "status": "complete",
        "checkpoint_header": header.payload(),
        "experiment_config": asdict(config),
        "treatment": {
            "field": "GF(257) canonical int64 residues",
            "primitive_generator": 3,
            "learned_object": "exact 2x2 local butterfly circuit",
            "twiddles_and_topology": "analytic radix-2 schedule",
            "identification": "exact finite-field linear solve",
            "held_out_physical_stages": list(
                range(config.trained_stage_count, config.maximum_stage_count)
            ),
        },
        "seed_roots": roots,
        "seed_provenance": seed_provenance,
        "derived_seeds": seeds,
        "toolchain_admission": toolchain_admission,
        "runtime_policy": runtime_policy,
        "replay_parent_artifact_sha3_256": parent_artifact_sha3,
        "training": {
            "observation_counts": outcome.observation_counts,
            "exact_identification_wall_seconds": identification_seconds,
        },
        "evaluation": evaluation,
        "evaluation_wall_seconds": evaluation_seconds,
        "start_record": {
            "filename": start_path.name,
            "sha3_256": sha3_file(start_path),
        },
        "source_snapshots": [snapshot.payload() for snapshot in snapshots],
    }
    result_path, result_payload = _write_json_artifact(
        output_root,
        description="gf257_ntt_recurrence_result",
        stamp=stamp,
        value=result,
    )
    bundle_members = [
        BundleMember(
            f"source/{snapshot.repository_path}",
            snapshot.artifact_path.read_bytes(),
        )
        for snapshot in snapshots
    ]
    bundle_members.extend(
        (
            BundleMember(f"artifacts/{start_path.name}", start_payload),
            BundleMember(f"artifacts/{result_path.name}", result_payload),
        )
    )
    bundle = write_bundle(
        output_root,
        description="gf257_ntt_recurrence_bundle",
        format_version=ARTIFACT_VERSION,
        stamp=stamp,
        members=bundle_members,
    )
    print(
        json.dumps(
            {
                "bundle": str(bundle),
                "result": str(result_path),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
