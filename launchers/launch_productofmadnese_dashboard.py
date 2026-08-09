"""Launch the dashboard for product-of-madness experiment journals.

Author: Carter Schonwald
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINNED_ENVIRONMENT = Path(r"C:\tmp\phase_prime_1k_worktree\.venv")
UV = shutil.which("uv")
LOG_DIRECTORY = ROOT / "logs/productofmadnese"
STATE_ROOT = ROOT / "runs/productofmadnese/dashboard"
HOST = "127.0.0.1"
PORT = 6015


def port_is_open() -> bool:
    with socket.socket() as probe:
        probe.settimeout(0.2)
        return probe.connect_ex((HOST, PORT)) == 0


def main() -> None:
    if UV is None:
        raise FileNotFoundError("uv is not available on PATH")
    for required in (ROOT, PINNED_ENVIRONMENT):
        if not required.is_dir():
            raise FileNotFoundError(required)
    if port_is_open():
        raise RuntimeError(f"dashboard port is already in use: {HOST}:{PORT}")

    LOG_DIRECTORY.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S_NYC")
    state_directory = STATE_ROOT / f"dashboard__{stamp}"
    state_directory.mkdir(parents=True)
    stdout_path = state_directory / "stdout.log"
    stderr_path = state_directory / "stderr.log"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["VIRTUAL_ENV"] = str(PINNED_ENVIRONMENT)
    arguments = [
        UV,
        "run",
        "--active",
        "--no-sync",
        "python",
        "-m",
        "phase_the_first.experiment_dashboard.server",
        "--logs",
        str(LOG_DIRECTORY),
        "--host",
        HOST,
        "--port",
        str(PORT),
    ]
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

    state = {
        "pid": process.pid,
        "url": f"http://{HOST}:{PORT}/",
        "logs": str(LOG_DIRECTORY),
        "source": str(ROOT),
        "uv": UV,
        "pinned_environment": str(PINNED_ENVIRONMENT),
        "arguments": arguments,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
    }
    (state_directory / "launch.json").write_text(
        json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(state, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
