"""Exact local-Git witness captured by the executing process.

Author: Carter Schonwald
"""

from __future__ import annotations

import base64
import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import cast

GIT_WITNESS_SCHEMA = "phase_the_first.git_witness.v1"


class GitCommandError(RuntimeError):
    """A read-only Git identity command failed."""


def _sha3(payload: bytes) -> str:
    return hashlib.sha3_256(payload).hexdigest()


def _git(
    working_directory: Path,
    *arguments: str,
    allowed_return_codes: tuple[int, ...] = (0,),
) -> tuple[int, bytes]:
    completed = subprocess.run(
        ("git", "-C", str(working_directory), *arguments),
        check=False,
        capture_output=True,
    )
    if completed.returncode not in allowed_return_codes:
        stderr = completed.stderr.decode("utf-8", errors="replace").strip()
        command = " ".join(("git", *arguments))
        raise GitCommandError(
            f"{command} failed with exit code {completed.returncode}: {stderr}"
        )
    return completed.returncode, completed.stdout


def _text(payload: bytes, *, label: str) -> str:
    value = payload.decode("utf-8", errors="strict").strip()
    if not value:
        raise GitCommandError(f"Git returned an empty {label}")
    return value


@dataclass(frozen=True, slots=True)
class GitWitness:
    """Repository and worktree identity observed directly from local Git."""

    repository_root: str
    head_commit: str
    object_format: str
    branch: str | None
    detached_head: bool
    clean: bool
    status_porcelain_v1_z_base64: str
    status_sha3_256: str
    tracked_patch_sha3_256: str
    git_version: str

    @classmethod
    def from_payload(cls, value: object) -> GitWitness:
        if not isinstance(value, dict):
            raise TypeError("Git witness must be a JSON object")
        record = cast(dict[str, object], value)
        if record.get("schema") != GIT_WITNESS_SCHEMA:
            raise ValueError("Git witness schema differs")

        def required_string(key: str) -> str:
            item = record.get(key)
            if not isinstance(item, str) or not item:
                raise TypeError(f"Git witness {key} must be a nonempty string")
            return item

        repository_root = required_string("repository_root")
        head_commit = required_string("head_commit")
        object_format = required_string("object_format")
        expected_commit_length = {"sha1": 40, "sha256": 64}.get(object_format)
        if expected_commit_length is None:
            raise ValueError("Git witness object format is unsupported")
        if len(head_commit) != expected_commit_length or any(
            character not in "0123456789abcdef" for character in head_commit
        ):
            raise ValueError("Git witness HEAD commit is malformed")
        branch_value = record.get("branch")
        if branch_value is not None and (
            not isinstance(branch_value, str) or not branch_value
        ):
            raise TypeError("Git witness branch must be null or nonempty string")
        branch = branch_value
        detached = record.get("detached_head")
        if not isinstance(detached, bool) or detached != (branch is None):
            raise ValueError("Git witness detached-head state is inconsistent")
        clean = record.get("clean")
        if not isinstance(clean, bool):
            raise TypeError("Git witness clean state must be Boolean")
        status_value = record.get("status_porcelain_v1_z_base64")
        if not isinstance(status_value, str):
            raise TypeError("Git witness status must be a base64 string")
        status_encoded = status_value
        try:
            status = base64.b64decode(status_encoded, validate=True)
        except ValueError as error:
            raise ValueError("Git witness status is not valid base64") from error
        if clean != (not status):
            raise ValueError("Git witness clean state differs from status")
        status_digest = required_string("status_sha3_256")
        if status_digest != _sha3(status):
            raise ValueError("Git witness status digest differs")
        tracked_digest = required_string("tracked_patch_sha3_256")
        if len(tracked_digest) != 64 or any(
            character not in "0123456789abcdef" for character in tracked_digest
        ):
            raise ValueError("Git witness tracked-patch digest is malformed")
        return cls(
            repository_root=repository_root,
            head_commit=head_commit,
            object_format=object_format,
            branch=branch,
            detached_head=detached,
            clean=clean,
            status_porcelain_v1_z_base64=status_encoded,
            status_sha3_256=status_digest,
            tracked_patch_sha3_256=tracked_digest,
            git_version=required_string("git_version"),
        )

    @classmethod
    def capture(cls, working_directory: Path) -> GitWitness:
        requested = working_directory.resolve(strict=True)
        _, root_bytes = _git(requested, "rev-parse", "--show-toplevel")
        repository_root = Path(_text(root_bytes, label="repository root")).resolve(
            strict=True
        )
        _, head_bytes = _git(
            repository_root,
            "rev-parse",
            "--verify",
            "HEAD^{commit}",
        )
        head_commit = _text(head_bytes, label="HEAD commit").lower()
        if len(head_commit) not in {40, 64} or any(
            character not in "0123456789abcdef" for character in head_commit
        ):
            raise GitCommandError(
                f"Git returned a malformed commit ID: {head_commit!r}"
            )

        _, object_format_bytes = _git(
            repository_root,
            "rev-parse",
            "--show-object-format=storage",
        )
        object_format = _text(object_format_bytes, label="object format")
        branch_code, branch_bytes = _git(
            repository_root,
            "symbolic-ref",
            "--quiet",
            "--short",
            "HEAD",
            allowed_return_codes=(0, 1),
        )
        branch = _text(branch_bytes, label="branch") if branch_code == 0 else None
        _, status = _git(
            repository_root,
            "status",
            "--porcelain=v1",
            "-z",
            "--untracked-files=all",
        )
        _, tracked_patch = _git(
            repository_root,
            "diff",
            "--binary",
            "HEAD",
            "--",
        )
        _, version_bytes = _git(repository_root, "--version")
        return cls(
            repository_root=str(repository_root),
            head_commit=head_commit,
            object_format=object_format,
            branch=branch,
            detached_head=branch is None,
            clean=not status,
            status_porcelain_v1_z_base64=base64.b64encode(status).decode("ascii"),
            status_sha3_256=_sha3(status),
            tracked_patch_sha3_256=_sha3(tracked_patch),
            git_version=_text(version_bytes, label="version"),
        )

    def payload(self) -> dict[str, str | bool | None]:
        return {
            "schema": GIT_WITNESS_SCHEMA,
            "repository_root": self.repository_root,
            "head_commit": self.head_commit,
            "object_format": self.object_format,
            "branch": self.branch,
            "detached_head": self.detached_head,
            "clean": self.clean,
            "status_porcelain_v1_z_base64": self.status_porcelain_v1_z_base64,
            "status_sha3_256": self.status_sha3_256,
            "tracked_patch_sha3_256": self.tracked_patch_sha3_256,
            "git_version": self.git_version,
        }

    def same_checkout_state(self, other: GitWitness) -> bool:
        """Compare causal Git state while ignoring the checkout's local path."""
        return (
            self.head_commit == other.head_commit
            and self.object_format == other.object_format
            and self.branch == other.branch
            and self.detached_head == other.detached_head
            and self.status_sha3_256 == other.status_sha3_256
            and self.tracked_patch_sha3_256 == other.tracked_patch_sha3_256
        )
