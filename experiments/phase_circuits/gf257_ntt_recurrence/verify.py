"""Verify GF(257) v2 evidence and replay its bundled exact implementation."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import cast

from phase_the_first.evidence import (
    CheckpointHeader,
    SourceClosure,
    atomic_write,
    canonical_json_bytes,
    read_bundle,
    require_content_addressed_name,
    sha3_bytes,
)
from phase_the_first.toolchains import (
    admit_local_patched_torch,
    validate_patched_torch_admission,
)

ROOT = Path(__file__).resolve().parents[3]
START_FORMAT = "gf257_ntt_recurrence_start.v2"
RESULT_FORMAT = "gf257_ntt_recurrence_result.v2"
ARTIFACT_VERSION = 2
MAXIMUM_BUNDLE_MEMBERS = 128
MAXIMUM_BUNDLE_BYTES = 64 * 1024 * 1024
REPLAY_MODULE_PATHS = {
    "phase_the_first.gf257_ntt": "src/phase_the_first/gf257_ntt.py",
    "phase_the_first.gf257_ntt_experiment": (
        "src/phase_the_first/gf257_ntt_experiment.py"
    ),
    "phase_the_first.randomness": "src/phase_the_first/randomness.py",
}


def _json_object(payload: bytes, *, label: str) -> dict[str, object]:
    value = cast(object, json.loads(payload))
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be a JSON object")
    return cast(dict[str, object], value)


def _normalized(value: object) -> object:
    return cast(object, json.loads(json.dumps(value, allow_nan=False, sort_keys=True)))


def _required_string(record: dict[str, object], key: str, *, label: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value:
        raise TypeError(f"{label}.{key} must be a nonempty string")
    return value


def _admission_digest(record: dict[str, object]) -> str:
    validated = validate_patched_torch_admission(record)
    digest = validated.get("admission_identity_sha3_256")
    if not isinstance(digest, str):
        raise TypeError("patched-Torch admission digest must be a string")
    return digest


def _scientific_identity(result: dict[str, object]) -> dict[str, object]:
    training_value = result.get("training")
    if not isinstance(training_value, dict):
        raise TypeError("GF257 training record must be a JSON object")
    training = cast(dict[str, object], training_value)
    toolchain_value = result.get("toolchain_admission")
    if not isinstance(toolchain_value, dict):
        raise TypeError("GF257 toolchain admission must be a JSON object")
    toolchain = validate_patched_torch_admission(
        cast(dict[str, object], toolchain_value)
    )
    return {
        "experiment_config": result.get("experiment_config"),
        "treatment": result.get("treatment"),
        "seed_roots": result.get("seed_roots"),
        "derived_seeds": result.get("derived_seeds"),
        "runtime_policy": result.get("runtime_policy"),
        "toolchain_admission_sha3_256": _admission_digest(toolchain),
        "observation_counts": training.get("observation_counts"),
        "evaluation": result.get("evaluation"),
    }


def _verify_expected_replay(
    replay: dict[str, object], original_path: Path
) -> dict[str, object]:
    original_path = original_path.resolve(strict=True)
    original_payload = original_path.read_bytes()
    require_content_addressed_name(original_path, original_payload)
    original_digest = sha3_bytes(original_payload)
    if replay.get("replay_parent_artifact_sha3_256") != original_digest:
        raise ValueError("GF257 replay parent does not identify expected original")
    original = _json_object(original_payload, label="original result")
    if original.get("format") != RESULT_FORMAT or original.get("status") != "complete":
        raise ValueError("GF257 expected original format or lifecycle differs")
    original_identity = _scientific_identity(original)
    replay_identity = _scientific_identity(replay)
    if replay_identity != original_identity:
        raise ValueError("GF257 same-input replay scientific payload differs")
    identity_digest = sha3_bytes(canonical_json_bytes(replay_identity))
    return {
        "status": "exact match",
        "original_result_sha3_256": original_digest,
        "scientific_identity_sha3_256": identity_digest,
    }


def _source_closure_from_header(
    result: dict[str, object],
) -> tuple[CheckpointHeader, SourceClosure]:
    header = CheckpointHeader.from_payload(result.get("checkpoint_header"))
    if header.format_id != RESULT_FORMAT:
        raise ValueError("GF257 checkpoint format ID differs")
    if header.format_version != ARTIFACT_VERSION:
        raise ValueError("GF257 checkpoint format version differs")
    if header.checkpoint_kind != "evidence_snapshot":
        raise ValueError("GF257 result must be an evidence snapshot")
    if not header.git_unchanged_during_execution:
        raise ValueError("GF257 Git checkout changed during execution")
    if not header.source_unchanged_during_execution:
        raise ValueError("GF257 causal source changed during execution")
    parent = result.get("replay_parent_artifact_sha3_256")
    if parent != header.parent_checkpoint_sha3_256:
        raise ValueError("GF257 replay parent differs from checkpoint header")
    return header, header.publication_source_closure


def _verify_start(
    result_path: Path,
    result: dict[str, object],
    members: dict[str, bytes],
    header: CheckpointHeader,
) -> tuple[Path, bytes, dict[str, object]]:
    start_value = result.get("start_record")
    if not isinstance(start_value, dict):
        raise TypeError("GF257 start_record must be a JSON object")
    start_record = cast(dict[str, object], start_value)
    start_name = _required_string(start_record, "filename", label="start_record")
    if Path(start_name).name != start_name:
        raise ValueError("GF257 start_record filename must be a basename")
    start_digest = _required_string(start_record, "sha3_256", label="start_record")
    start_path = result_path.with_name(start_name)
    start_payload = start_path.read_bytes()
    require_content_addressed_name(start_path, start_payload)
    if sha3_bytes(start_payload) != start_digest:
        raise ValueError("GF257 start record digest differs")
    archive_name = f"artifacts/{start_name}"
    if members.get(archive_name) != start_payload:
        raise ValueError("bundled GF257 start record differs")
    start = _json_object(start_payload, label="start record")
    if start.get("format") != START_FORMAT or start.get("status") != "started":
        raise ValueError("GF257 start lifecycle differs")
    for field in (
        "author",
        "experiment_config",
        "seed_roots",
        "seed_provenance",
        "derived_seeds",
        "toolchain_admission",
        "runtime_policy",
        "replay_parent_artifact_sha3_256",
    ):
        if start.get(field) != result.get(field):
            raise ValueError(f"GF257 start/result mismatch for {field}")
    if start.get("execution") != header.execution.payload():
        raise ValueError("GF257 start execution differs from checkpoint header")
    return start_path, start_payload, start


def _verify_sources(
    result_path: Path,
    result: dict[str, object],
    members: dict[str, bytes],
    closure: SourceClosure,
) -> dict[str, bytes]:
    snapshots_value = result.get("source_snapshots")
    if not isinstance(snapshots_value, list):
        raise TypeError("GF257 source_snapshots must be a JSON array")
    snapshot_by_path: dict[str, dict[str, object]] = {}
    for index, item in enumerate(cast(list[object], snapshots_value)):
        if not isinstance(item, dict):
            raise TypeError(f"GF257 source snapshot {index} must be an object")
        snapshot = cast(dict[str, object], item)
        repository_path = _required_string(
            snapshot,
            "repository_path",
            label=f"source_snapshots[{index}]",
        )
        if repository_path in snapshot_by_path:
            raise ValueError(f"duplicate GF257 source snapshot: {repository_path}")
        snapshot_by_path[repository_path] = snapshot
    expected_paths = {binding.path for binding in closure.files}
    if set(snapshot_by_path) != expected_paths:
        raise ValueError("GF257 source snapshot set differs from source closure")

    source_payloads: dict[str, bytes] = {}
    for binding in closure.files:
        snapshot = snapshot_by_path[binding.path]
        filename = _required_string(
            snapshot, "artifact_filename", label=f"snapshot {binding.path}"
        )
        if Path(filename).name != filename:
            raise ValueError("GF257 source artifact filename must be a basename")
        if snapshot.get("sha3_256") != binding.sha3_256:
            raise ValueError(f"GF257 source snapshot digest differs: {binding.path}")
        if snapshot.get("size_bytes") != binding.size_bytes:
            raise ValueError(f"GF257 source snapshot size differs: {binding.path}")
        individual_path = result_path.with_name(filename)
        individual_payload = individual_path.read_bytes()
        require_content_addressed_name(individual_path, individual_payload)
        if (
            len(individual_payload) != binding.size_bytes
            or sha3_bytes(individual_payload) != binding.sha3_256
        ):
            raise ValueError(f"individual GF257 source differs: {binding.path}")
        archive_name = f"source/{binding.path}"
        if members.get(archive_name) != individual_payload:
            raise ValueError(f"bundled GF257 source differs: {binding.path}")
        source_payloads[binding.path] = individual_payload
    return source_payloads


def _write_replay_tree(source_root: Path, source_payloads: dict[str, bytes]) -> None:
    for relative, payload in source_payloads.items():
        target = (source_root / Path(relative)).resolve()
        if not target.is_relative_to(source_root):
            raise ValueError(f"GF257 replay source path escapes root: {relative}")
        atomic_write(target, payload)


def _run_bundled_regeneration(
    result_path: Path,
    source_payloads: dict[str, bytes],
    *,
    scratch_parent: Path,
) -> dict[str, object]:
    scratch_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="gf257_v2_replay_", dir=scratch_parent
    ) as temporary_name:
        source_root = Path(temporary_name) / "source"
        source_root.mkdir()
        _write_replay_tree(source_root, source_payloads)
        worker = (
            source_root / "experiments/phase_circuits/gf257_ntt_recurrence/verify.py"
        )
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(source_root / "src")
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        completed = subprocess.run(
            (
                sys.executable,
                "-P",
                "-B",
                str(worker),
                "--regenerate-only",
                str(result_path),
                "--source-root",
                str(source_root),
            ),
            cwd=source_root,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
            timeout=10 * 60,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "bundled GF257 regeneration failed "
                f"with exit code {completed.returncode}: {completed.stderr.strip()}"
            )
        return _json_object(
            completed.stdout.encode("utf-8"), label="bundled regeneration"
        )


def _verify_regeneration(
    result: dict[str, object],
    regenerated: dict[str, object],
    toolchain: dict[str, object],
) -> None:
    if regenerated.get("evaluation") != result.get("evaluation"):
        raise ValueError("GF257 bundled regenerated evaluation differs")
    training_value = result.get("training")
    if not isinstance(training_value, dict):
        raise TypeError("GF257 training record must be a JSON object")
    training = cast(dict[str, object], training_value)
    if regenerated.get("observation_counts") != training.get("observation_counts"):
        raise ValueError("GF257 bundled observation counts differ")
    if regenerated.get("derived_seeds") != result.get("derived_seeds"):
        raise ValueError("GF257 bundled derived seeds differ")
    if regenerated.get("runtime_policy") != result.get("runtime_policy"):
        raise ValueError("GF257 bundled runtime policy differs")
    if regenerated.get("loaded_sources") != REPLAY_MODULE_PATHS:
        raise ValueError("GF257 regeneration did not load the bundled modules")
    identity_value = toolchain.get("admission_identity")
    if not isinstance(identity_value, dict):
        raise TypeError("patched-Torch admission identity must be an object")
    identity = cast(dict[str, object], identity_value)
    if regenerated.get("torch_version") != identity.get("torch_version"):
        raise ValueError("GF257 replay Torch version differs from admission")
    if regenerated.get("torch_git_commit") != identity.get("git_commit"):
        raise ValueError("GF257 replay Torch commit differs from admission")


def verify(
    result_path: Path,
    bundle_path: Path,
    *,
    toolchain_root: Path,
    expected_replay_of: Path | None = None,
) -> dict[str, object]:
    result_path = result_path.resolve(strict=True)
    bundle_path = bundle_path.resolve(strict=True)
    result_payload = result_path.read_bytes()
    require_content_addressed_name(result_path, result_payload)
    result = _json_object(result_payload, label="result")
    if result.get("format") != RESULT_FORMAT or result.get("status") != "complete":
        raise ValueError("GF257 result format or lifecycle differs")
    header, closure = _source_closure_from_header(result)

    members = read_bundle(
        bundle_path,
        maximum_members=MAXIMUM_BUNDLE_MEMBERS,
        maximum_total_uncompressed_bytes=MAXIMUM_BUNDLE_BYTES,
    )
    result_archive_name = f"artifacts/{result_path.name}"
    if members.get(result_archive_name) != result_payload:
        raise ValueError("bundled GF257 result differs")
    _start_path, _start_payload, _start = _verify_start(
        result_path, result, members, header
    )
    source_payloads = _verify_sources(result_path, result, members, closure)
    expected_members = {
        result_archive_name,
        f"artifacts/{cast(dict[str, object], result['start_record'])['filename']}",
        *(f"source/{binding.path}" for binding in closure.files),
    }
    if set(members) != expected_members:
        raise ValueError("GF257 bundle member set differs")

    recorded_toolchain_value = result.get("toolchain_admission")
    if not isinstance(recorded_toolchain_value, dict):
        raise TypeError("GF257 toolchain admission must be a JSON object")
    recorded_toolchain = validate_patched_torch_admission(
        cast(dict[str, object], recorded_toolchain_value)
    )
    current_toolchain = admit_local_patched_torch(toolchain_root)
    if _admission_digest(current_toolchain) != _admission_digest(recorded_toolchain):
        raise ValueError("current patched-Torch admission differs from GF257 result")

    regenerated = _run_bundled_regeneration(
        result_path,
        source_payloads,
        scratch_parent=toolchain_root / ".local-artifacts" / "verification-tmp",
    )
    _verify_regeneration(result, regenerated, recorded_toolchain)
    replay_comparison = (
        None
        if expected_replay_of is None
        else _verify_expected_replay(result, expected_replay_of)
    )
    return {
        "status": "verified",
        "result_sha3_256": sha3_bytes(result_payload),
        "bundle_sha3_256": sha3_bytes(bundle_path.read_bytes()),
        "bundle_members": len(members),
        "execution_id": header.execution.execution_id,
        "execution_git_head": header.execution.git.head_commit,
        "execution_git_clean": header.execution.git.clean,
        "toolchain_admission_sha3_256": _admission_digest(recorded_toolchain),
        "regenerated_evaluation": "exact match",
        "regeneration_source": "verified bundled source closure",
        "start_result_identity": "passed",
        "same_input_replay": replay_comparison,
    }


def _regenerate_only(result_path: Path, source_root: Path) -> dict[str, object]:
    import torch

    import phase_the_first.gf257_ntt as ntt_module
    import phase_the_first.gf257_ntt_experiment as experiment_module
    import phase_the_first.randomness as randomness_module
    from phase_the_first.gf257_ntt_experiment import (
        config_from_json_value,
        derive_seed,
        evaluate_gf257_ntt,
        train_gf257_ntt,
    )

    source_root = source_root.resolve(strict=True)
    loaded_modules = {
        "phase_the_first.gf257_ntt": ntt_module,
        "phase_the_first.gf257_ntt_experiment": experiment_module,
        "phase_the_first.randomness": randomness_module,
    }
    loaded_sources: dict[str, str] = {}
    for name, module in loaded_modules.items():
        module_file_value = module.__file__
        if module_file_value is None:
            raise RuntimeError(f"GF257 replay module has no source path: {name}")
        module_file = Path(module_file_value).resolve(strict=True)
        try:
            relative = module_file.relative_to(source_root).as_posix()
        except ValueError as error:
            raise RuntimeError(
                f"GF257 replay loaded non-bundled module: {name}"
            ) from error
        if relative != REPLAY_MODULE_PATHS[name]:
            raise RuntimeError(f"GF257 replay module path differs: {name}")
        loaded_sources[name] = relative

    result = _json_object(result_path.read_bytes(), label="replay result")
    config = config_from_json_value(result.get("experiment_config"))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    outcome = train_gf257_ntt(config)
    evaluation = _normalized(evaluate_gf257_ntt(outcome, config))
    derived_seeds: dict[str, object] = {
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
    return {
        "evaluation": evaluation,
        "observation_counts": _normalized(outcome.observation_counts),
        "derived_seeds": derived_seeds,
        "loaded_sources": loaded_sources,
        "runtime_policy": {
            "device": "cpu",
            "torch_intraop_threads": torch.get_num_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
        "torch_version": torch.__version__,
        "torch_git_commit": torch.version.git_version,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", nargs="?", type=Path)
    parser.add_argument("bundle", nargs="?", type=Path)
    parser.add_argument("--toolchain-root", type=Path, default=ROOT)
    parser.add_argument("--expected-replay-of", type=Path)
    parser.add_argument("--regenerate-only", type=Path)
    parser.add_argument("--source-root", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    regenerate_path = cast(Path | None, args.regenerate_only)
    source_root = cast(Path | None, args.source_root)
    if regenerate_path is not None:
        if source_root is None:
            raise ValueError("--regenerate-only requires --source-root")
        print(
            json.dumps(
                _regenerate_only(regenerate_path.resolve(strict=True), source_root),
                allow_nan=False,
                sort_keys=True,
            )
        )
        return
    result_path = cast(Path | None, args.result)
    bundle_path = cast(Path | None, args.bundle)
    if result_path is None or bundle_path is None:
        raise ValueError("verification requires RESULT.json and BUNDLE.zip")
    if source_root is not None:
        raise ValueError("--source-root is only valid with --regenerate-only")
    report = verify(
        result_path,
        bundle_path,
        toolchain_root=cast(Path, args.toolchain_root),
        expected_replay_of=cast(Path | None, args.expected_replay_of),
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
