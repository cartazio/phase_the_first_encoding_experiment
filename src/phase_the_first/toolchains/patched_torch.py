"""Run and validate the local patched-Torch admission gate without importing Torch.

Author: Carter Schonwald
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import cast

PATCHED_TORCH_ADMISSION_SCHEMA = "phase_the_first.patched_torch_admission.v1"


def _canonical_identity_bytes(identity: dict[str, object]) -> bytes:
    return json.dumps(
        identity,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def validate_patched_torch_admission(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError("patched-Torch admission output must be a JSON object")
    record = cast(dict[str, object], value)
    if record.get("admitted_for_no_sync") is not True:
        raise RuntimeError("patched-Torch environment was not admitted for no-sync use")
    identity_value = record.get("admission_identity")
    if not isinstance(identity_value, dict):
        raise TypeError("patched-Torch admission identity must be a JSON object")
    identity = cast(dict[str, object], identity_value)
    if identity.get("schema") != PATCHED_TORCH_ADMISSION_SCHEMA:
        raise ValueError("patched-Torch admission identity schema differs")
    digest = record.get("admission_identity_sha3_256")
    if not isinstance(digest, str):
        raise TypeError("patched-Torch admission digest must be a string")
    expected = hashlib.sha3_256(_canonical_identity_bytes(identity)).hexdigest()
    if digest != expected:
        raise ValueError("patched-Torch admission identity digest differs")
    checks = record.get("checks")
    if not isinstance(checks, list):
        raise TypeError("patched-Torch admission checks must be a JSON array")
    if len(cast(list[object], checks)) != 3:
        raise ValueError("patched-Torch admission must contain exactly three checks")
    return record


def admit_local_patched_torch(repository_root: Path) -> dict[str, object]:
    root = repository_root.resolve(strict=True)
    verifier = root / "scripts" / "verify_patched_torch.py"
    manifest = root / "toolchains" / "pytorch" / "patched_torch.toml"
    completed = subprocess.run(
        (
            sys.executable,
            "-B",
            str(verifier),
            "--project-root",
            str(root),
            "--manifest",
            str(manifest),
            "--admitted-local",
        ),
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
        timeout=10 * 60,
    )
    if completed.returncode != 0:
        stderr = completed.stderr.strip()
        raise RuntimeError(
            "patched-Torch admission failed "
            f"with exit code {completed.returncode}: {stderr}"
        )
    try:
        value = cast(object, json.loads(completed.stdout))
    except json.JSONDecodeError as error:
        raise RuntimeError("patched-Torch admission emitted invalid JSON") from error
    return validate_patched_torch_admission(value)
