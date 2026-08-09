"""Launch the admitted singleton root-257 positive-mass vote treatment.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import launch_productofmadnese_root257_singleton_summed_circular_logits as base

base.TREATMENT_ID = "root257-singleton-positive-circular-votes"
base.EXPECTED_BRANCH = (
    "carter/wip/productofmadnese/root257-singleton-positive-circular-votes"
)
base.PHYSICAL_CAP = 10
base.BYTE_OUTPUT = "accumulated_positive_root257_circular_votes"
base.SCALE_LAW = "learned_unit_concentration"
base.PREFLIGHT_EXPECTED_SCALE = 1.0


def new_row(branch: str, commit: str, run_name: str) -> dict[str, object]:
    """Specialize the shared durable launcher record to positive voter mass."""
    row = base.new_row(branch, commit, run_name)
    row["axes"] = {
        "source_unit": "singleton_byte",
        "input_encoding": "fixed_uniform_root257_roots_1_through_256",
        "input_residual_use": "260_repeated_byte_phases_plus_3_semantic_facts",
        "output_encoding": "fixed_uniform_root257_roots_1_through_256",
        "output_voters": "all_263_final_residual_phases_direct",
        "output_kernel": "full_support_exponential_oriented_cosine_bump",
        "aggregation": "sum_positive_candidate_mass_then_global_normalization",
        "scale_law": base.SCALE_LAW,
        "initial_particle_concentration": base.PREFLIGHT_EXPECTED_SCALE,
        "matrix_parameterization": base.MATRIX_PARAMETERIZATION,
        "phase_dtype": base.PHASE_DTYPE,
        "compilation": "torch_compile_fullgraph_dynamic_false_mode_default",
    }
    source = cast(dict[str, object], row["source"])
    launcher = Path(__file__).resolve()
    source["launcher"] = str(launcher)
    source["launcher_sha3_256"] = base.file_sha3_256(launcher)
    return row


def launch() -> None:
    """Create the board row, then detach the preflight/full worker."""
    if base.UV is None:
        raise FileNotFoundError("uv is not available on PATH")
    for required in (
        base.ROOT,
        base.SOURCE_ROOT,
        base.PINNED_ENVIRONMENT,
        base.CORPUS,
        base.SPANS,
        base.SEMANTIC_INDEX,
    ):
        if not required.exists():
            raise FileNotFoundError(required)
    branch, commit = base.require_committed_treatment_source()
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S_NYC")
    run_name = (
        "primephase_root257_singleton_repeated_input_positive_mass_votes_"
        "unit_concentration_float32_compiled_10k_"
        f"seed{base.SEED}__{stamp}"
    )
    row = new_row(branch, commit, run_name)
    artifacts = cast(dict[str, object], row["artifacts"])
    run_directory = Path(cast(str, artifacts["run_directory"]))
    if run_directory.exists():
        raise FileExistsError(run_directory)
    run_directory.mkdir(parents=True)
    base.LOG_ROOT.mkdir(parents=True, exist_ok=True)
    Path(
        cast(str, cast(dict[str, object], artifacts["preflight"])["checkpoint"])
    ).parent.mkdir(parents=True)
    base.ExperimentBoard(base.BOARD_PATH).create_row(run_name, row)

    worker_arguments = [
        base.UV,
        "run",
        "--active",
        "--no-sync",
        "python",
        str(Path(__file__).resolve()),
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
                cwd=base.ROOT,
                env=base.child_environment(),
                stdout=stdout,
                stderr=stderr,
                creationflags=(
                    subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
                ),
            )
    except BaseException as error:
        base.ExperimentBoard(base.BOARD_PATH).update_row(
            run_name,
            {
                "state": "launch_failed",
                "finished_at_utc": base.utc_now(),
                "failure_type": type(error).__name__,
                "failure": str(error),
            },
        )
        raise
    launch_record = {
        "schema": "productofmadnese.background_launch.v1",
        "launched_at_utc": datetime.now(UTC).isoformat(),
        "pid": process.pid,
        "board": str(base.BOARD_PATH),
        "board_key": run_name,
        "arguments": worker_arguments,
        "working_directory": str(base.ROOT),
    }
    launch_path = Path(cast(str, artifacts["launch_record"]))
    launch_path.write_text(
        json.dumps(launch_record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(launch_record, indent=2, sort_keys=True))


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
        base.worker(parsed.board_key)
    else:
        if parsed.board_key is not None:
            raise ValueError("--board-key is worker-only")
        launch()


if __name__ == "__main__":
    main()
