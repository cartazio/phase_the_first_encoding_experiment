"""Launch the dashboard for durable micro-Qwen3 experiment journals.

Author: Carter Schonwald
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
from pathlib import Path

SOURCE = Path(r"C:\Users\carte\Documents\carter_code_science\phase_the_first_transformer")
UV = shutil.which("uv")
LOG_DIRECTORY = SOURCE / "logs" / "phase_1k_bakeoff"
STATE_DIRECTORY = SOURCE / "runs" / "phase_1k_bakeoff" / "dashboard"
HOST = "127.0.0.1"
PORT = 6014


def port_is_open() -> bool:
    with socket.socket() as probe:
        probe.settimeout(0.2)
        return probe.connect_ex((HOST, PORT)) == 0


def main() -> None:
    if UV is None:
        raise FileNotFoundError("uv is not available on PATH")
    if not SOURCE.is_dir() or not LOG_DIRECTORY.is_dir():
        raise FileNotFoundError((SOURCE, LOG_DIRECTORY))
    if port_is_open():
        raise RuntimeError(f"dashboard port is already in use: {HOST}:{PORT}")

    STATE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    stdout_path = STATE_DIRECTORY / "stdout.log"
    stderr_path = STATE_DIRECTORY / "stderr.log"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(SOURCE / "src")
    arguments = [
        UV,
        "run",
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
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        process = subprocess.Popen(
            arguments,
            cwd=SOURCE,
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
        "source": str(SOURCE),
    }
    (STATE_DIRECTORY / "launch.json").write_text(
        json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(state, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
