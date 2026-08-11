"""Run the three PrimePhase treatments sequentially with compilation.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(r"C:\Users\carte\Documents\carter_code_science\phase_the_first_transformer")
SOURCE = ROOT
PINNED_ENVIRONMENT = Path(r"C:\tmp\phase_prime_1k_worktree\.venv")
PINNED_PYTHON = PINNED_ENVIRONMENT / "Scripts/python.exe"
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
DASHBOARD_LOG_ROOT = ROOT / "logs/phase_prime_fp16"
BASELINE_TREATMENTS = ("euclidean", "sine_centered", "wrapped_linear")
TREATMENT_COORDINATES = {
    "euclidean": ("euclidean", "shared_angle_step"),
    "sine_centered": ("sine_centered", "shared_angle_step"),
    "wrapped_linear": ("wrapped_linear", "shared_angle_step"),
    "wrapped_linear_matrix_learning_rate_pi": (
        "wrapped_linear",
        "matrix_learning_rate_pi",
    ),
    "wrapped_linear_matrix_gradient_pi": (
        "wrapped_linear",
        "matrix_gradient_pi",
    ),
    "wrapped_linear_matched_effective_step": (
        "wrapped_linear",
        "matched_effective_step",
    ),
}
TREATMENTS = tuple(TREATMENT_COORDINATES)
BYTE_INPUTS = (
    "centered_orthogonal_bits",
    "repeated_root257",
    "complete_root257_character_bank",
    "shuffled_root257_marginals",
)


def journal_complete(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        end = stream.seek(0, os.SEEK_END)
        stream.seek(max(0, end - 4096))
        return b'"event": "complete"' in stream.read()


def worker(
    state_directory: Path,
    phase_dtype: str,
    byte_input: str,
    wait_for_journal: Path | None,
    precompile_first: bool,
    euclidean_first: bool,
    treatments: tuple[str, ...],
) -> None:
    if UV is None:
        raise FileNotFoundError("uv is not available on PATH")
    for required in (SOURCE, PINNED_PYTHON, CORPUS, SPANS, SEMANTIC_INDEX):
        if not required.exists():
            raise FileNotFoundError(required)
    while wait_for_journal is not None and not journal_complete(wait_for_journal):
        time.sleep(2.0)

    run_family = ROOT / f"runs/phase_prime_{phase_dtype}"
    run_root = run_family / "launches"
    checkpoint_root = run_family / "checkpoints"
    run_root.mkdir(parents=True, exist_ok=True)
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(SOURCE / "src")
    environment["VIRTUAL_ENV"] = str(PINNED_ENVIRONMENT)
    results: list[dict[str, object]] = []
    run_specs: list[tuple[str, str, int]] = []
    if euclidean_first:
        if "euclidean" in treatments:
            run_specs.append(("training", "euclidean", 1000))
        if precompile_first:
            run_specs.extend(
                ("precompile", treatment, 1)
                for treatment in treatments
                if treatment != "euclidean"
            )
        run_specs.extend(
            ("training", treatment, 1000)
            for treatment in treatments
            if treatment != "euclidean"
        )
    elif precompile_first:
        run_specs.extend(("precompile", treatment, 1) for treatment in treatments)
        run_specs.extend(("training", treatment, 1000) for treatment in treatments)
    else:
        run_specs.extend(("training", treatment, 1000) for treatment in treatments)
    precompile_failed = False
    for stage, treatment, steps in run_specs:
        if stage == "training" and precompile_failed:
            break
        stamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S_NYC")
        if stage == "precompile":
            name = (
                f"primephase_{byte_input}_{treatment}_{phase_dtype}_"
                "compiled_prewarm_step1_"
                f"seed1847293651__{stamp}"
            )
        else:
            name = (
                f"primephase_{byte_input}_{treatment}_{phase_dtype}_"
                "compiled_every_step_logs_"
                f"val25_1k_seed1847293651__{stamp}"
            )
        run_directory = run_root / name
        run_directory.mkdir(parents=True)
        output = DASHBOARD_LOG_ROOT / f"{name}.ndjson"
        checkpoint = checkpoint_root / f"{name}.pt"
        matrix_parameterization, matrix_optimizer_treatment = TREATMENT_COORDINATES[
            treatment
        ]
        arguments = [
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
            "1847293651",
            "--physical-cap",
            "18",
            "--host-slots",
            "2",
            "--eval-batches",
            "4",
            "--validation-interval",
            "25",
            "--matrix-parameterization",
            matrix_parameterization,
            "--matrix-optimizer-treatment",
            matrix_optimizer_treatment,
            "--phase-dtype",
            phase_dtype,
            "--byte-input",
            byte_input,
        ]
        started = datetime.now(UTC).isoformat()
        with (
            (run_directory / "stdout.log").open("wb") as stdout,
            (run_directory / "stderr.log").open("wb") as stderr,
        ):
            completed = subprocess.run(
                arguments,
                cwd=ROOT,
                env=environment,
                stdout=stdout,
                stderr=stderr,
                check=False,
            )
        results.append(
            {
                "treatment": treatment,
                "matrix_parameterization": matrix_parameterization,
                "matrix_optimizer_treatment": matrix_optimizer_treatment,
                "byte_input": byte_input,
                "stage": stage,
                "steps": steps,
                "returncode": completed.returncode,
                "started_at_utc": started,
                "finished_at_utc": datetime.now(UTC).isoformat(),
                "output": str(output),
                "checkpoint": str(checkpoint),
            }
        )
        (state_directory / "results.json").write_text(
            json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if stage == "precompile" and completed.returncode != 0:
            precompile_failed = True


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase-dtype",
        choices=("float16", "bfloat16", "float32"),
        default="float32",
    )
    parser.add_argument(
        "--byte-input",
        choices=BYTE_INPUTS,
        default="centered_orthogonal_bits",
    )
    parser.add_argument("--wait-for-journal", type=Path)
    parser.add_argument("--precompile-first", action="store_true")
    parser.add_argument("--euclidean-first", action="store_true")
    parser.add_argument(
        "--treatments",
        nargs="+",
        choices=TREATMENTS,
        default=list(BASELINE_TREATMENTS),
    )
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--state-directory", type=Path)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    state_root = ROOT / f"runs/phase_prime_{arguments.phase_dtype}/suite"
    state_root.mkdir(parents=True, exist_ok=True)
    DASHBOARD_LOG_ROOT.mkdir(parents=True, exist_ok=True)
    if arguments.worker:
        if arguments.state_directory is None:
            raise ValueError("worker requires --state-directory")
        worker(
            arguments.state_directory,
            arguments.phase_dtype,
            arguments.byte_input,
            arguments.wait_for_journal,
            arguments.precompile_first,
            arguments.euclidean_first,
            tuple(arguments.treatments),
        )
        return
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S_NYC")
    state_directory = state_root / f"suite__{stamp}"
    state_directory.mkdir()
    child_arguments = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--state-directory",
        str(state_directory),
        "--phase-dtype",
        arguments.phase_dtype,
        "--byte-input",
        arguments.byte_input,
    ]
    if arguments.wait_for_journal is not None:
        child_arguments.extend(
            ("--wait-for-journal", str(arguments.wait_for_journal.resolve()))
        )
    if arguments.precompile_first:
        child_arguments.append("--precompile-first")
    if arguments.euclidean_first:
        child_arguments.append("--euclidean-first")
    child_arguments.append("--treatments")
    child_arguments.extend(arguments.treatments)
    with (
        (state_directory / "stdout.log").open("xb") as stdout,
        (state_directory / "stderr.log").open("xb") as stderr,
    ):
        process = subprocess.Popen(
            child_arguments,
            cwd=ROOT,
            stdout=stdout,
            stderr=stderr,
            creationflags=(
                subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
            ),
        )
    print(
        json.dumps(
            {
                "pid": process.pid,
                "phase_dtype": arguments.phase_dtype,
                "byte_input": arguments.byte_input,
                "state_directory": str(state_directory),
                "treatments": arguments.treatments,
                "precompile_first": arguments.precompile_first,
                "euclidean_first": arguments.euclidean_first,
                "wait_for_journal": (
                    None
                    if arguments.wait_for_journal is None
                    else str(arguments.wait_for_journal.resolve())
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
