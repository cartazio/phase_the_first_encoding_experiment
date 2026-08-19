"""Witnesses for path-independent patched-Torch admission records.

Author: Carter Schonwald
"""

from __future__ import annotations

import hashlib
import json

import pytest

from phase_the_first.toolchains import (
    PATCHED_TORCH_ADMISSION_SCHEMA,
    validate_patched_torch_admission,
)


def _record() -> dict[str, object]:
    identity: dict[str, object] = {
        "schema": PATCHED_TORCH_ADMISSION_SCHEMA,
        "git_commit": "a" * 40,
        "wheel_sha3_256": "b" * 64,
    }
    payload = json.dumps(
        identity,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return {
        "admitted_for_no_sync": True,
        "admission_identity": identity,
        "admission_identity_sha3_256": hashlib.sha3_256(payload).hexdigest(),
        "checks": [{}, {}, {}],
    }


def test_admission_identity_digest_is_recomputed() -> None:
    record = _record()
    assert validate_patched_torch_admission(record) == record

    identity = record["admission_identity"]
    assert isinstance(identity, dict)
    identity["git_commit"] = "c" * 40
    with pytest.raises(ValueError, match="identity digest differs"):
        validate_patched_torch_admission(record)


def test_admission_rejects_nonadmitted_status() -> None:
    record = _record()
    record["admitted_for_no_sync"] = False
    with pytest.raises(RuntimeError, match="not admitted"):
        validate_patched_torch_admission(record)
