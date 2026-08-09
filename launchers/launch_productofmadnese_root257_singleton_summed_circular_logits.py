"""Launch the admitted root-257 singleton summed-circular FP32 treatment.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "src"
sys.path.insert(0, str(SOURCE_ROOT))

from phase_the_first.experiment_board import ExperimentBoard, utc_now

PINNED_ENVIRONMENT = Path(r"C:\tmp\phase_prime_1k_worktree\.venv")
UV = shutil.which("uv")
CORPUS = Path(
    r"C:\Users\carte\Documents\training_data_generated\training_corpora"
    r"\gitenberg_math_scifi_v1.bin"
)
SPANS = Path(
    r"C:\Users\carte\Documents\training_data_generated\training_corpora"
    r"\gitenberg_math_scifi_semantic_spans_v1_20260807T222100NYC_3680046bce6d.tsv"
)
SEMANTIC_INDEX = ROOT / (
    "data/phase_prime_inputs_v1/"
    "semantic_coordinates_cp1252_benchmark_v2_20260807T223000NYC_9395794150f3.sqlite3"
)
BOARD_PATH = ROOT / "runs/productofmadnese/experiment_board.json"
RUN_ROOT = ROOT / "runs/productofmadnese/launches"
CHECKPOINT_ROOT = ROOT / "runs/productofmadnese/checkpoints"
LOG_ROOT = ROOT / "logs/productofmadnese"

TREATMENT_ID = "root257-singleton-summed-circular-logits"
EXPECTED_BRANCH = "carter/wip/productofmadnese/root257-singleton-summed-circular-logits"
SEED = 1_847_293_651
ADMITTED_UPDATES = 10_000
LOGICAL_BATCH_SIZE = 41
SEQUENCE_LENGTH = 257
TARGETS_PER_UPDATE = LOGICAL_BATCH_SIZE * SEQUENCE_LENGTH
ADMITTED_TARGET_BYTES = ADMITTED_UPDATES * TARGETS_PER_UPDATE
PHYSICAL_CAP = 18
HOST_SLOTS = 2
VALIDATION_INTERVAL = 25
EVALUATION_BATCHES = 4
BYTE_INPUT = "repeated_root257"
BYTE_OUTPUT: str = "summed_root257_circular_logits"
SCALE_LAW = "learned_raw_inverse_residual"
PROJECTIVE_READOUT_INITIALIZATION = "uniform_logits_zero"
PREFLIGHT_EXPECTED_SCALE = 1.0 / 263.0
MATRIX_PARAMETERIZATION = "euclidean"
PHASE_DTYPE = "float32"


def file_sha3_256(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_output(*arguments: str) -> str:
    completed = subprocess.run(
        ("git", *arguments),
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def require_committed_treatment_source() -> tuple[str, str]:
    branch = git_output("branch", "--show-current")
    if branch != EXPECTED_BRANCH:
        raise RuntimeError(f"expected branch {EXPECTED_BRANCH!r}, found {branch!r}")
    tracked_status = git_output("status", "--porcelain", "--untracked-files=no")
    if tracked_status:
        raise RuntimeError(f"tracked worktree is dirty:\n{tracked_status}")
    return branch, git_output("rev-parse", "HEAD")


def stage_arguments(
    output: Path,
    checkpoint: Path,
    steps: int,
    evaluation_batches: int,
) -> list[str]:
    if UV is None:
        raise FileNotFoundError("uv is not available on PATH")
    return [
        UV,
        "run",
        "--active",
        "--no-sync",
        "python",
        "-m",
        "phase_the_first.prime_phase_training",
        "--corpus",
        str(CORPUS),
        "--spans",
        str(SPANS),
        "--semantic-index",
        str(SEMANTIC_INDEX),
        "--output",
        str(output),
        "--checkpoint",
        str(checkpoint),
        "--steps",
        str(steps),
        "--seed",
        str(SEED),
        "--physical-cap",
        str(PHYSICAL_CAP),
        "--host-slots",
        str(HOST_SLOTS),
        "--eval-batches",
        str(evaluation_batches),
        "--validation-interval",
        str(VALIDATION_INTERVAL),
        "--matrix-parameterization",
        MATRIX_PARAMETERIZATION,
        "--phase-dtype",
        PHASE_DTYPE,
        "--byte-input",
        BYTE_INPUT,
        "--byte-output",
        BYTE_OUTPUT,
        "--root257-scale-law",
        SCALE_LAW,
        "--projective-readout-initialization",
        PROJECTIVE_READOUT_INITIALIZATION,
    ]


def child_environment() -> dict[str, str]:
    if UV is None:
        raise FileNotFoundError("uv is not available on PATH")
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    environment["PYTHONPATH"] = str(SOURCE_ROOT)
    environment["VIRTUAL_ENV"] = str(PINNED_ENVIRONMENT)
    environment["UV_EXECUTABLE"] = UV
    # The pinned custom Torch build has a proven mixed-OpenMP eager CPU
    # reduction defect above its parallel threshold. CUDA reductions are sound;
    # one host thread keeps data preparation and checkpoint inspection safe.
    environment["OMP_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    return environment


def parse_journal(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid journal JSON at {path}:{line_number}"
                ) from error
            if not isinstance(record, dict):
                raise TypeError(
                    f"journal record is not an object at {path}:{line_number}"
                )
            records.append(cast(dict[str, object], record))
    return records


def finite_metric(record: dict[str, object], name: str) -> float:
    value = record.get(name)
    if not isinstance(value, int | float) or not math.isfinite(float(value)):
        raise ValueError(f"journal metric {name!r} is not finite: {value!r}")
    return float(value)


def verify_checkpoint(path: Path, expected_step: int) -> dict[str, object]:
    import torch

    payload = cast(
        dict[str, object], torch.load(path, map_location="cpu", weights_only=True)
    )
    if payload.get("step") != expected_step:
        raise ValueError("restricted checkpoint step differs")
    config = payload.get("config")
    if not isinstance(config, dict):
        raise TypeError("restricted checkpoint config is not an object")
    expected = {
        "steps": expected_step,
        "byte_input": BYTE_INPUT,
        "byte_output": BYTE_OUTPUT,
        "root257_scale_law": SCALE_LAW,
        "projective_readout_initialization": PROJECTIVE_READOUT_INITIALIZATION,
        "phase_dtype": PHASE_DTYPE,
        "matrix_parameterization": MATRIX_PARAMETERIZATION,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"restricted checkpoint config differs at {key}")
    return {
        "path": str(path),
        "sha3_256": file_sha3_256(path),
        "restricted_load": "passed",
        "step": expected_step,
    }


def verify_stage(
    journal: Path,
    checkpoint: Path,
    expected_steps: int,
    expected_commit: str,
) -> dict[str, object]:
    records = parse_journal(journal)
    starts = [record for record in records if record.get("event") == "start"]
    measurements = [
        record for record in records if record.get("event") == "measurement"
    ]
    completions = [record for record in records if record.get("event") == "complete"]
    if len(starts) != 1 or len(completions) != 1:
        raise ValueError("stage journal lacks exactly one start and complete record")
    if len(measurements) != expected_steps:
        raise ValueError(
            f"stage journal has {len(measurements)} measurements, expected {expected_steps}"
        )
    steps = [record.get("step") for record in measurements]
    if steps != list(range(1, expected_steps + 1)):
        raise ValueError("stage journal measurement steps are not contiguous")
    start = starts[0]
    if start.get("git_commit") != expected_commit:
        raise ValueError("stage journal Git commit differs from admitted commit")
    for key, value in {
        "byte_input": BYTE_INPUT,
        "byte_output": BYTE_OUTPUT,
        "root257_scale_law": SCALE_LAW,
        "projective_readout_initialization": PROJECTIVE_READOUT_INITIALIZATION,
        "matrix_parameterization": MATRIX_PARAMETERIZATION,
    }.items():
        if start.get(key) != value:
            raise ValueError(f"stage start record differs at {key}")
    if not isinstance(start.get("input_byte_codebook"), dict):
        raise TypeError("stage start record lacks input codebook provenance")
    if not isinstance(start.get("output_byte_codebook"), dict):
        raise TypeError("stage start record lacks output codebook provenance")

    required_metrics = (
        "bpb/train",
        "optimization/gradient_norm",
        "readout/resultant_magnitude",
        "readout/normalized_coherence",
        "readout/effective_concentration",
        "readout/logit_rms",
        "readout/entropy_nats",
        "readout/logit_scale",
    )
    for measurement in measurements:
        for name in required_metrics:
            finite_metric(measurement, name)
    final_measurement = measurements[-1]
    if (
        final_measurement.get("data/targets_seen")
        != expected_steps * TARGETS_PER_UPDATE
    ):
        raise ValueError("stage target-byte exposure differs")
    validation_steps = [
        cast(int, record["step"])
        for record in measurements
        if "bpb/validation_iid" in record or "bpb/validation_ood" in record
    ]
    expected_validation_steps = [
        1,
        *range(VALIDATION_INTERVAL, expected_steps + 1, VALIDATION_INTERVAL),
    ]
    if validation_steps != expected_validation_steps:
        raise ValueError("stage validation cadence differs")
    for record in measurements:
        if "bpb/validation_iid" in record:
            finite_metric(record, "bpb/validation_iid")
            finite_metric(record, "bpb/validation_ood")
    checkpoint_record = verify_checkpoint(checkpoint, expected_steps)
    terminal = completions[0]
    if terminal.get("checkpoint_sha3_256") != checkpoint_record["sha3_256"]:
        raise ValueError(
            "terminal checkpoint hash differs from independently computed hash"
        )
    return {
        "journal": str(journal),
        "journal_sha3_256": file_sha3_256(journal),
        "records": len(records),
        "measurements": len(measurements),
        "validation_steps": validation_steps,
        "checkpoint": checkpoint_record,
        "terminal_measurement": {
            name: finite_metric(final_measurement, name) for name in required_metrics
        }
        | {
            key: finite_metric(final_measurement, key)
            for key in ("bpb/validation_iid", "bpb/validation_ood")
            if key in final_measurement
        },
    }


def run_stage(
    name: str,
    arguments: list[str],
    directory: Path,
) -> dict[str, object]:
    directory.mkdir(parents=True)
    stdout_path = directory / "stdout.log"
    stderr_path = directory / "stderr.log"
    started_at = utc_now()
    with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
        completed = subprocess.run(
            arguments,
            cwd=ROOT,
            env=child_environment(),
            stdout=stdout,
            stderr=stderr,
            check=False,
        )
    return {
        "name": name,
        "arguments": arguments,
        "started_at_utc": started_at,
        "finished_at_utc": utc_now(),
        "returncode": completed.returncode,
        "stdout": str(stdout_path),
        "stdout_sha3_256": file_sha3_256(stdout_path),
        "stderr": str(stderr_path),
        "stderr_sha3_256": file_sha3_256(stderr_path),
    }


def worker(board_key: str) -> None:
    board = ExperimentBoard(BOARD_PATH)
    row = board.row(board_key)
    admitted_commit = cast(str, row["commit"])
    artifacts = cast(dict[str, object], row["artifacts"])
    preflight = cast(dict[str, object], artifacts["preflight"])
    full = cast(dict[str, object], artifacts["full"])
    board.update_row(
        board_key,
        {
            "state": "preflight_running",
            "worker_pid": os.getpid(),
            "worker_started_at_utc": utc_now(),
        },
    )
    try:
        preflight_journal = Path(cast(str, preflight["journal"]))
        preflight_checkpoint = Path(cast(str, preflight["checkpoint"]))
        preflight_result = run_stage(
            "compiled_fp32_step1_preflight",
            stage_arguments(preflight_journal, preflight_checkpoint, 1, 1),
            Path(cast(str, preflight["directory"])),
        )
        board.update_row(
            board_key,
            {"state": "preflight_verifying", "preflight": preflight_result},
        )
        if preflight_result["returncode"] != 0:
            raise RuntimeError(f"preflight returned {preflight_result['returncode']}")
        preflight_verification = verify_stage(
            preflight_journal, preflight_checkpoint, 1, admitted_commit
        )
        preflight_terminal = cast(
            dict[str, object], preflight_verification["terminal_measurement"]
        )
        initial_scale = finite_metric(preflight_terminal, "readout/logit_scale")
        if not math.isclose(
            initial_scale, PREFLIGHT_EXPECTED_SCALE, rel_tol=1.0e-6, abs_tol=0.0
        ):
            raise ValueError(
                "preflight effective scale differs from the admitted value"
            )
        board.update_row(
            board_key,
            {
                "state": "running",
                "preflight": {
                    **preflight_result,
                    "verification": preflight_verification,
                },
                "full_started_at_utc": utc_now(),
            },
        )

        full_journal = Path(cast(str, full["journal"]))
        full_checkpoint = Path(cast(str, full["checkpoint"]))
        full_result = run_stage(
            "admitted_10000_update_run",
            stage_arguments(
                full_journal,
                full_checkpoint,
                ADMITTED_UPDATES,
                EVALUATION_BATCHES,
            ),
            Path(cast(str, full["directory"])),
        )
        board.update_row(
            board_key,
            {"state": "full_verifying", "full": full_result},
        )
        if full_result["returncode"] != 0:
            raise RuntimeError(f"full run returned {full_result['returncode']}")
        full_verification = verify_stage(
            full_journal, full_checkpoint, ADMITTED_UPDATES, admitted_commit
        )
        board.update_row(
            board_key,
            {
                "state": "complete",
                "finished_at_utc": utc_now(),
                "returncode": 0,
                "full": {**full_result, "verification": full_verification},
            },
        )
    except BaseException as error:
        board.update_row(
            board_key,
            {
                "state": "failed",
                "finished_at_utc": utc_now(),
                "returncode": 1,
                "failure_type": type(error).__name__,
                "failure": str(error),
            },
        )
        raise


def new_row(branch: str, commit: str, run_name: str) -> dict[str, object]:
    run_directory = RUN_ROOT / run_name
    checkpoint_directory = CHECKPOINT_ROOT / run_name
    preflight_name = f"{run_name}__preflight_step1"
    full_name = f"{run_name}__admitted_10k"
    return {
        "treatment_id": TREATMENT_ID,
        "treatment_name": TREATMENT_ID,
        "branch": branch,
        "commit": commit,
        "state": "queued",
        "axes": {
            "source_unit": "singleton_byte",
            "input_encoding": "fixed_uniform_root257_roots_1_through_256",
            "input_residual_use": "260_repeated_byte_phases_plus_3_semantic_facts",
            "output_encoding": "fixed_uniform_root257_roots_1_through_256",
            "output_voters": "all_263_final_residual_phases_direct",
            "output_kernel": "oriented_first_harmonic_cosine",
            "aggregation": "summed_candidate_logits_then_256_way_softmax",
            "scale_law": SCALE_LAW,
            "projective_readout_initialization": (PROJECTIVE_READOUT_INITIALIZATION),
            "projective_readout_initialization_applies": (
                BYTE_OUTPUT == "projective_bits"
            ),
            "matrix_parameterization": MATRIX_PARAMETERIZATION,
            "phase_dtype": PHASE_DTYPE,
            "compilation": "torch_compile_fullgraph_dynamic_false_mode_default",
        },
        "admission": {
            "optimizer_updates": ADMITTED_UPDATES,
            "target_bytes": ADMITTED_TARGET_BYTES,
            "targets_per_update": TARGETS_PER_UPDATE,
            "logical_batch_size": LOGICAL_BATCH_SIZE,
            "sequence_length": SEQUENCE_LENGTH,
            "physical_cap": PHYSICAL_CAP,
            "host_slots": HOST_SLOTS,
            "validation_interval": VALIDATION_INTERVAL,
            "evaluation_batches": EVALUATION_BATCHES,
            "measurement_interval_updates": 1,
            "journal_publish_interval_seconds": 2.0,
        },
        "seed": SEED,
        "runtime": {
            "uv": UV,
            "pinned_environment": str(PINNED_ENVIRONMENT),
            "python_invocation": "uv run --active --no-sync python",
            "omp_num_threads": 1,
            "mkl_num_threads": 1,
            "device_requirement": "CUDA",
        },
        "data": {
            "corpus": str(CORPUS),
            "corpus_sha3_256": file_sha3_256(CORPUS),
            "spans": str(SPANS),
            "spans_sha3_256": file_sha3_256(SPANS),
            "semantic_index": str(SEMANTIC_INDEX),
            "semantic_index_sha3_256": file_sha3_256(SEMANTIC_INDEX),
        },
        "source": {
            "launcher": str(Path(__file__).resolve()),
            "launcher_sha3_256": file_sha3_256(Path(__file__).resolve()),
            "model": str(ROOT / "src/phase_the_first/prime_phase_language_model.py"),
            "model_sha3_256": file_sha3_256(
                ROOT / "src/phase_the_first/prime_phase_language_model.py"
            ),
            "training": str(ROOT / "src/phase_the_first/prime_phase_training.py"),
            "training_sha3_256": file_sha3_256(
                ROOT / "src/phase_the_first/prime_phase_training.py"
            ),
            "experiment_board": str(ROOT / "src/phase_the_first/experiment_board.py"),
            "experiment_board_sha3_256": file_sha3_256(
                ROOT / "src/phase_the_first/experiment_board.py"
            ),
        },
        "artifacts": {
            "run_directory": str(run_directory),
            "worker_stdout": str(run_directory / "worker.stdout.log"),
            "worker_stderr": str(run_directory / "worker.stderr.log"),
            "launch_record": str(run_directory / "launch.json"),
            "preflight": {
                "directory": str(run_directory / "preflight"),
                "journal": str(LOG_ROOT / f"{preflight_name}.ndjson"),
                "checkpoint": str(checkpoint_directory / "preflight.pt"),
            },
            "full": {
                "directory": str(run_directory / "full"),
                "journal": str(LOG_ROOT / f"{full_name}.ndjson"),
                "checkpoint": str(checkpoint_directory / "full.pt"),
            },
        },
    }


def launch_treatment(
    run_name_prefix: str,
    row_builder: Callable[[str, str, str], dict[str, object]],
    launcher_path: Path,
) -> None:
    """Create one specialized row and detach its shared preflight/full worker."""
    if UV is None:
        raise FileNotFoundError("uv is not available on PATH")
    for required in (
        ROOT,
        SOURCE_ROOT,
        PINNED_ENVIRONMENT,
        CORPUS,
        SPANS,
        SEMANTIC_INDEX,
    ):
        if not required.exists():
            raise FileNotFoundError(required)
    branch, commit = require_committed_treatment_source()
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S_NYC")
    run_name = f"{run_name_prefix}seed{SEED}__{stamp}"
    row = row_builder(branch, commit, run_name)
    artifacts = cast(dict[str, object], row["artifacts"])
    run_directory = Path(cast(str, artifacts["run_directory"]))
    if run_directory.exists():
        raise FileExistsError(run_directory)
    run_directory.mkdir(parents=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    Path(
        cast(str, cast(dict[str, object], artifacts["preflight"])["checkpoint"])
    ).parent.mkdir(parents=True)
    ExperimentBoard(BOARD_PATH).create_row(run_name, row)

    worker_arguments = [
        UV,
        "run",
        "--active",
        "--no-sync",
        "python",
        str(launcher_path),
        "--worker",
        "--board-key",
        run_name,
    ]
    stdout_path = Path(cast(str, artifacts["worker_stdout"]))
    stderr_path = Path(cast(str, artifacts["worker_stderr"]))
    try:
        with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
            process = subprocess.Popen(
                worker_arguments,
                cwd=ROOT,
                env=child_environment(),
                stdout=stdout,
                stderr=stderr,
                creationflags=(
                    subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
                ),
            )
    except BaseException as error:
        ExperimentBoard(BOARD_PATH).update_row(
            run_name,
            {
                "state": "launch_failed",
                "finished_at_utc": utc_now(),
                "failure_type": type(error).__name__,
                "failure": str(error),
            },
        )
        raise
    launch_record = {
        "schema": "productofmadnese.background_launch.v1",
        "launched_at_utc": datetime.now(UTC).isoformat(),
        "pid": process.pid,
        "board": str(BOARD_PATH),
        "board_key": run_name,
        "arguments": worker_arguments,
        "working_directory": str(ROOT),
    }
    launch_path = Path(cast(str, artifacts["launch_record"]))
    launch_path.write_text(
        json.dumps(launch_record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(launch_record, indent=2, sort_keys=True))


def launch() -> None:
    """Launch the admitted direct summed-circular treatment."""
    launch_treatment(
        run_name_prefix=(
            "primephase_root257_singleton_fixed_repeated_input_"
            "direct_summed_circular_logits_learned_raw_inverse_residual_scale_"
            "float32_compiled_10k_"
        ),
        row_builder=new_row,
        launcher_path=Path(__file__).resolve(),
    )


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--board-key")
    return parser.parse_args()


def main() -> None:
    parsed = arguments()
    if parsed.worker:
        if not isinstance(parsed.board_key, str):
            raise ValueError("worker requires --board-key")
        worker(parsed.board_key)
    else:
        if parsed.board_key is not None:
            raise ValueError("--board-key is worker-only")
        launch()


if __name__ == "__main__":
    main()
