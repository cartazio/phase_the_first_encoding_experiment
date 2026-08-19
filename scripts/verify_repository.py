"""Run repository-wide verification without mutating source or Git state.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import cast

from phase_the_first.evidence import GitWitness

ROOT = Path(__file__).resolve().parents[1]
PYTHON_SCOPES = ("src", "experiments", "tests", "scripts")


class VerificationFailure(RuntimeError):
    """One read-only verification lane failed."""


def _tool(name: str) -> Path:
    suffix = ".exe" if os.name == "nt" else ""
    path = Path(sys.executable).resolve().parent / f"{name}{suffix}"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _run_capture(
    command: tuple[str, ...],
    *,
    allowed_return_codes: tuple[int, ...] = (0,),
    timeout_seconds: int = 30 * 60,
) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        command,
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )
    if completed.returncode not in allowed_return_codes:
        if completed.stdout:
            print(completed.stdout, end="")
        if completed.stderr:
            print(completed.stderr, end="", file=sys.stderr)
        raise VerificationFailure(
            f"verification command failed with exit code {completed.returncode}: "
            + " ".join(command)
        )
    return completed


def _verify_ruff_format() -> None:
    _run_capture(
        (
            str(_tool("ruff")),
            "format",
            "--check",
            *PYTHON_SCOPES,
        )
    )


def _run_pytest(scratch: Path) -> float:
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONPYCACHEPREFIX"] = str(scratch / "pycache")
    environment["TEMP"] = str(scratch / "temp")
    environment["TMP"] = str(scratch / "temp")
    (scratch / "temp").mkdir()
    started = time.perf_counter()
    completed = subprocess.run(
        (
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--basetemp",
            str(scratch / "pytest"),
        ),
        cwd=ROOT,
        env=environment,
        check=False,
        timeout=60 * 60,
    )
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        raise VerificationFailure(
            f"pytest failed with exit code {completed.returncode}"
        )
    return elapsed


def verify_repository(scratch_root: Path) -> dict[str, object]:
    before = GitWitness.capture(ROOT)
    started = time.perf_counter()
    print(json.dumps({"event": "ruff_check_started"}), flush=True)
    _run_capture(
        (
            str(_tool("ruff")),
            "check",
            *PYTHON_SCOPES,
            "--output-format",
            "concise",
        )
    )
    print(json.dumps({"event": "ruff_format_started"}), flush=True)
    _verify_ruff_format()
    print(json.dumps({"event": "pyright_started"}), flush=True)
    _run_capture(
        (
            str(_tool("pyright")),
            "--pythonpath",
            sys.executable,
            *PYTHON_SCOPES,
        )
    )
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="repository_verify_", dir=scratch_root
    ) as temporary_name:
        print(json.dumps({"event": "pytest_started"}), flush=True)
        pytest_seconds = _run_pytest(Path(temporary_name))
    after = GitWitness.capture(ROOT)
    if not before.same_checkout_state(after):
        raise VerificationFailure(
            "repository Git/status state changed during verification: "
            f"before={before.status_sha3_256}, after={after.status_sha3_256}"
        )
    return {
        "status": "verified",
        "repository_git_unchanged": True,
        "git_head": before.head_commit,
        "git_clean": before.clean,
        "status_sha3_256": before.status_sha3_256,
        "tracked_patch_sha3_256": before.tracked_patch_sha3_256,
        "ruff_lint": "passed",
        "ruff_format": "passed",
        "pyright": "passed",
        "pytest": "passed",
        "pytest_seconds": pytest_seconds,
        "total_seconds": time.perf_counter() - started,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scratch-root",
        type=Path,
        default=ROOT / ".local-artifacts" / "verification-tmp",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = verify_repository(cast(Path, args.scratch_root).resolve())
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
