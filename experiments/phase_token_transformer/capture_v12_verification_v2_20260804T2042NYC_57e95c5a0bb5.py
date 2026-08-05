# pyright: strict

"""Capture strict static and CPU/CUDA law verification for one v12 source.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo

AUTHOR = "Carter Schonwald"
ARTIFACT_VERSION = 2


def sha3_file(path: Path) -> str:
    return hashlib.sha3_256(path.read_bytes()).hexdigest()


def run_checked(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        tuple(command),
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"command failed with {completed.returncode}: {tuple(command)!r}\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    return completed


def parse_self_test(
    completed: subprocess.CompletedProcess[str],
    expected_device: str,
) -> dict[str, object]:
    value: object = json.loads(completed.stdout)
    if not isinstance(value, dict):
        raise TypeError("self-test output must be an object")
    raw = cast(dict[object, object], value)
    if any(not isinstance(key, str) for key in raw):
        raise TypeError("self-test output keys must be strings")
    result = cast(dict[str, object], raw)
    if result.get("self_test") != "passed":
        raise ValueError(f"{expected_device} self-test did not report passed")
    if result.get("device") != expected_device:
        raise ValueError(f"expected {expected_device} self-test output")
    return result


def stamped_json(out_dir: Path, payload: Mapping[str, object]) -> Path:
    data = (
        json.dumps({"author": AUTHOR, **payload}, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    digest = hashlib.sha3_256(data).hexdigest()[:12]
    stamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M%SNYC")
    filename = f"phase_v12_verification_v{ARTIFACT_VERSION}_{stamp}_{digest}.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / filename
    draft_path = out_dir / f".{filename}.draft"
    if final_path.exists() or draft_path.exists():
        raise FileExistsError(final_path)
    draft_path.write_bytes(data)
    _ = draft_path.replace(final_path)
    return final_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/phase_token_transformer"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = cast(Path, args.source)
    out_dir = cast(Path, args.out_dir)
    source_sha3 = sha3_file(source)
    verifier_source = Path(__file__)
    verifier_sha3 = sha3_file(verifier_source)
    cpu_command = (sys.executable, str(source), "--self-test", "--device", "cpu")
    cuda_command = (sys.executable, str(source), "--self-test", "--device", "cuda")
    ruff_command = ("uvx", "--offline", "ruff", "check", str(source))
    pyright_command = (
        "uvx",
        "--offline",
        "pyright",
        "--pythonpath",
        sys.executable,
        str(source),
    )
    cpu = parse_self_test(run_checked(cpu_command), "cpu")
    cuda = parse_self_test(run_checked(cuda_command), "cuda")
    ruff = run_checked(ruff_command)
    pyright = run_checked(pyright_command)
    output_path = stamped_json(
        out_dir,
        {
            "verification_version": ARTIFACT_VERSION,
            "verifier_source": {
                "path": str(verifier_source),
                "sha3_256": verifier_sha3,
            },
            "source": {
                "path": str(source),
                "sha3_256": source_sha3,
            },
            "static": {
                "ruff": {
                    "command": ruff_command,
                    "stdout": ruff.stdout,
                    "stderr": ruff.stderr,
                    "passed": True,
                },
                "pyright_strict": {
                    "command": pyright_command,
                    "stdout": pyright.stdout,
                    "stderr": pyright.stderr,
                    "passed": True,
                },
            },
            "self_tests": {
                "cpu": cpu,
                "cuda": cuda,
            },
        },
    )
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
