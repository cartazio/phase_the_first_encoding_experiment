"""Launch the pretrained-input Qwen3-nano 1,000-update run.

Author: Carter Schonwald
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(r"C:\Users\carte\Documents\carter_code_science\phase_the_first_transformer")
PINNED_ENVIRONMENT = Path(r"C:\tmp\phase_prime_1k_worktree\.venv")
PINNED_PYTHON = PINNED_ENVIRONMENT / "Scripts/python.exe"
UV = shutil.which("uv")
RUNNER = ROOT / "experiments/language_models/qwen3_inputs/run.py"
TOKEN_MANIFEST = ROOT / "data/qwen3_pretrained_inputs_v1/manifest.json"
LOG_ROOT = ROOT / "logs/phase_1k_bakeoff"
CHECKPOINT_ROOT = ROOT / "runs/phase_1k_bakeoff/checkpoints"
RUN_ROOT = ROOT / "runs/phase_1k_bakeoff/launches"
SEED = 5_024_853_525_237_355_514


def file_sha3_256(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    """Validate inputs and detach one recorded pretrained-input run."""
    if UV is None:
        raise FileNotFoundError("uv is not available on PATH")
    for required in (ROOT, PINNED_PYTHON, RUNNER, TOKEN_MANIFEST):
        if not required.exists():
            raise FileNotFoundError(required)

    stamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S_NYC")
    run_name = (
        "qwen3_nano_pretrained_embedding_math_scifi_l12_w352_i1179_1k_"
        f"seed{SEED}__{stamp}"
    )
    run_directory = RUN_ROOT / run_name
    output = LOG_ROOT / f"{run_name}.ndjson"
    checkpoint_directory = CHECKPOINT_ROOT / run_name
    for path in (run_directory, output, checkpoint_directory):
        if path.exists():
            raise FileExistsError(path)

    run_directory.mkdir(parents=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    checkpoint_directory.mkdir(parents=True)
    stdout_path = run_directory / "stdout.log"
    stderr_path = run_directory / "stderr.log"
    arguments = [
        UV,
        "run",
        "--active",
        "--no-sync",
        "python",
        str(RUNNER),
        "--treatment",
        "pretrained_qwen_embedding",
        "--output",
        str(output),
        "--checkpoint-directory",
        str(checkpoint_directory),
        "--token-manifest",
        str(TOKEN_MANIFEST),
        "--steps",
        "1000",
        "--seed",
        str(SEED),
        "--batch-size",
        "32",
        "--sequence-length",
        "64",
        "--evaluation-batches",
        "8",
        "--evaluation-interval",
        "25",
        "--dtype",
        "float32",
    ]
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["VIRTUAL_ENV"] = str(PINNED_ENVIRONMENT)
    environment["UV_EXECUTABLE"] = UV
    with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
        process = subprocess.Popen(
            arguments,
            cwd=ROOT,
            env=environment,
            stdout=stdout,
            stderr=stderr,
            creationflags=(
                subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
            ),
        )

    launch = {
        "schema": "qwen3_pretrained_embedding_background_launch.v1",
        "launched_at_utc": datetime.now(UTC).isoformat(),
        "pid": process.pid,
        "run_name": run_name,
        "arguments": arguments,
        "working_directory": str(ROOT),
        "source_root": str(ROOT / "src"),
        "uv": UV,
        "pinned_environment": str(PINNED_ENVIRONMENT),
        "token_manifest": str(TOKEN_MANIFEST),
        "token_manifest_sha3_256": file_sha3_256(TOKEN_MANIFEST),
        "output": str(output),
        "checkpoint_directory": str(checkpoint_directory),
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
    }
    (run_directory / "launch.json").write_text(
        json.dumps(launch, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run_directory / "process.pid").write_text(
        f"{process.pid}\n", encoding="ascii"
    )
    print(json.dumps(launch, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
