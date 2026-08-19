"""Executable witnesses for reproducible execution/checkpoint headers.

Author: Carter Schonwald
"""

from __future__ import annotations

import base64
import copy
import subprocess
from pathlib import Path
from typing import cast

import pytest

from phase_the_first.evidence import (
    CHECKPOINT_HEADER_SCHEMA,
    EXECUTION_IDENTITY_SCHEMA,
    GIT_WITNESS_SCHEMA,
    CheckpointHeader,
    ExecutionIdentity,
    GitWitness,
    SourceClosure,
)


def _git(repository: Path, *arguments: str) -> bytes:
    completed = subprocess.run(
        ("git", "-C", str(repository), *arguments),
        check=True,
        capture_output=True,
    )
    return completed.stdout


def _repository(tmp_path: Path) -> Path:
    repository = tmp_path / "repository"
    repository.mkdir()
    _git(repository, "init", "--quiet")
    _git(repository, "config", "user.name", "Evidence Test")
    _git(repository, "config", "user.email", "evidence@example.invalid")
    (repository / "mechanism.py").write_text("VALUE = 1\n", encoding="utf-8")
    _git(repository, "add", "mechanism.py")
    _git(repository, "commit", "--quiet", "-m", "initial mechanism")
    return repository


def _require_restricted_primitives(value: object) -> None:
    if value is None or isinstance(value, str | int | float | bool):
        return
    if isinstance(value, list):
        for item in cast(list[object], value):
            _require_restricted_primitives(item)
        return
    if isinstance(value, dict):
        for key, item in cast(dict[object, object], value).items():
            assert isinstance(key, str)
            _require_restricted_primitives(item)
        return
    raise AssertionError(f"unsupported checkpoint-header value: {type(value)!r}")


def test_git_witness_captures_clean_dirty_and_untracked_state(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    clean = GitWitness.capture(repository)
    assert clean.clean
    assert clean.branch is not None
    assert not clean.detached_head
    assert base64.b64decode(clean.status_porcelain_v1_z_base64) == b""
    assert clean.payload()["schema"] == GIT_WITNESS_SCHEMA
    assert GitWitness.from_payload(clean.payload()) == clean

    (repository / "mechanism.py").write_text("VALUE = 2\n", encoding="utf-8")
    (repository / "untracked.py").write_text("UNTRACKED = True\n", encoding="utf-8")
    dirty = GitWitness.capture(repository)
    status = base64.b64decode(dirty.status_porcelain_v1_z_base64)
    assert not dirty.clean
    assert dirty.head_commit == clean.head_commit
    assert b"mechanism.py" in status
    assert b"untracked.py" in status
    assert dirty.status_sha3_256 != clean.status_sha3_256
    assert dirty.tracked_patch_sha3_256 != clean.tracked_patch_sha3_256
    assert not clean.same_checkout_state(dirty)


def test_source_closure_is_order_independent_and_content_sensitive(
    tmp_path: Path,
) -> None:
    repository = _repository(tmp_path)
    other = repository / "other.py"
    other.write_text("OTHER = 3\n", encoding="utf-8")
    first = SourceClosure.capture(repository, (Path("mechanism.py"), Path("other.py")))
    reordered = SourceClosure.capture(
        repository, (Path("other.py"), Path("mechanism.py"))
    )
    assert first == reordered
    assert [binding.path for binding in first.files] == ["mechanism.py", "other.py"]

    other.write_text("OTHER = 4\n", encoding="utf-8")
    changed = SourceClosure.capture(
        repository, (Path("mechanism.py"), Path("other.py"))
    )
    assert changed.aggregate_sha3_256 != first.aggregate_sha3_256

    payload = first.payload()
    assert SourceClosure.from_payload(payload) == first
    payload["aggregate_sha3_256"] = "0" * 64
    with pytest.raises(ValueError, match="aggregate digest differs"):
        SourceClosure.from_payload(payload)

    with pytest.raises(ValueError, match="duplicate causal source"):
        SourceClosure.capture(repository, (Path("mechanism.py"), Path("mechanism.py")))


def test_checkpoint_header_captures_current_git_and_source_again(
    tmp_path: Path,
) -> None:
    repository = _repository(tmp_path)
    source_paths = (Path("mechanism.py"),)
    execution = ExecutionIdentity.capture(
        repository,
        source_paths,
        command=("python", "experiment.py"),
        working_directory=repository,
        observed_at_nyc="2026-08-16T12:00:00.000000-04:00",
    )
    assert execution.git.clean
    assert execution.payload()["schema"] == EXECUTION_IDENTITY_SCHEMA
    assert ExecutionIdentity.from_payload(execution.payload()) == execution

    (repository / "mechanism.py").write_text("VALUE = 5\n", encoding="utf-8")
    header = CheckpointHeader.capture(
        format_id="example.resume_checkpoint",
        format_version=1,
        checkpoint_kind="resume_checkpoint",
        execution=execution,
        repository_root=repository,
        source_paths=source_paths,
        parent_checkpoint_sha3_256="ab" * 32,
        observed_at_nyc="2026-08-16T12:01:00.000000-04:00",
    )
    assert not header.publication_git.clean
    assert not header.git_unchanged_during_execution
    assert not header.source_unchanged_during_execution
    payload = header.payload()
    assert payload["schema"] == CHECKPOINT_HEADER_SCHEMA
    assert payload["checkpoint_kind"] == "resume_checkpoint"
    assert payload["parent_checkpoint_sha3_256"] == "ab" * 32
    assert CheckpointHeader.from_payload(payload) == header
    _require_restricted_primitives(payload)

    tampered = copy.deepcopy(payload)
    tampered["git_unchanged_during_execution"] = True
    with pytest.raises(ValueError, match="Git unchanged flag is inconsistent"):
        CheckpointHeader.from_payload(tampered)


def test_checkpoint_header_rejects_ambiguous_format_identity(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    source_paths = (Path("mechanism.py"),)
    execution = ExecutionIdentity.capture(
        repository,
        source_paths,
        command=("python", "experiment.py"),
        working_directory=repository,
    )
    with pytest.raises(ValueError, match="format ID"):
        CheckpointHeader.capture(
            format_id=" ",
            format_version=1,
            checkpoint_kind="evidence_snapshot",
            execution=execution,
            repository_root=repository,
            source_paths=source_paths,
        )
    with pytest.raises(ValueError, match="SHA3-256"):
        CheckpointHeader.capture(
            format_id="example.evidence_snapshot",
            format_version=1,
            checkpoint_kind="evidence_snapshot",
            execution=execution,
            repository_root=repository,
            source_paths=source_paths,
            parent_checkpoint_sha3_256="not-a-digest",
        )
