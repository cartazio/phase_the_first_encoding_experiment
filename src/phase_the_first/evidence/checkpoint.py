"""Versioned checkpoint headers with mandatory current-Git identity.

Author: Carter Schonwald
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, cast
from zoneinfo import ZoneInfo

from .git import GitWitness
from .identity import ExecutionIdentity
from .source import SourceClosure

CHECKPOINT_HEADER_SCHEMA = "phase_the_first.checkpoint_header.v1"
AUTHOR = "Carter Schonwald"
_NYC = ZoneInfo("America/New_York")

type CheckpointKind = Literal["evidence_snapshot", "resume_checkpoint"]


def _observed_now() -> str:
    return datetime.now(_NYC).isoformat(timespec="microseconds")


def _validate_sha3(digest: str, *, label: str) -> None:
    if len(digest) != 64 or any(
        character not in "0123456789abcdef" for character in digest
    ):
        raise ValueError(f"{label} must be a lowercase SHA3-256 digest")


@dataclass(frozen=True, slots=True)
class CheckpointHeader:
    format_id: str
    format_version: int
    checkpoint_kind: CheckpointKind
    observed_at_nyc: str
    execution: ExecutionIdentity
    publication_git: GitWitness
    publication_source_closure: SourceClosure
    git_unchanged_during_execution: bool
    source_unchanged_during_execution: bool
    parent_checkpoint_sha3_256: str | None

    @classmethod
    def from_payload(cls, value: object) -> CheckpointHeader:
        if not isinstance(value, dict):
            raise TypeError("checkpoint header must be a JSON object")
        record = cast(dict[str, object], value)
        if record.get("schema") != CHECKPOINT_HEADER_SCHEMA:
            raise ValueError("checkpoint header schema differs")
        if record.get("author") != AUTHOR:
            raise ValueError("checkpoint header author differs")
        format_id = record.get("format_id")
        if not isinstance(format_id, str) or not format_id.strip():
            raise TypeError("checkpoint format ID must be a nonempty string")
        format_version = record.get("format_version")
        if (
            not isinstance(format_version, int)
            or isinstance(format_version, bool)
            or format_version < 1
        ):
            raise TypeError("checkpoint format version must be positive integer")
        kind_value = record.get("checkpoint_kind")
        if kind_value not in {"evidence_snapshot", "resume_checkpoint"}:
            raise ValueError("checkpoint kind differs")
        kind = cast(CheckpointKind, kind_value)
        observed = record.get("observed_at_nyc")
        if not isinstance(observed, str):
            raise TypeError("checkpoint timestamp must be a string")
        try:
            observed_time = datetime.fromisoformat(observed)
        except ValueError as error:
            raise ValueError("checkpoint timestamp is malformed") from error
        if observed_time.tzinfo is None:
            raise ValueError("checkpoint timestamp must have a UTC offset")
        execution = ExecutionIdentity.from_payload(record.get("execution"))
        publication_value = record.get("publication")
        if not isinstance(publication_value, dict):
            raise TypeError("checkpoint publication must be a JSON object")
        publication = cast(dict[str, object], publication_value)
        publication_git = GitWitness.from_payload(publication.get("git"))
        publication_source = SourceClosure.from_payload(
            publication.get("source_closure")
        )
        if publication_git.repository_root != execution.git.repository_root:
            raise ValueError("checkpoint publication repository differs from execution")
        git_unchanged = record.get("git_unchanged_during_execution")
        expected_git_unchanged = execution.git.same_checkout_state(publication_git)
        if (
            not isinstance(git_unchanged, bool)
            or git_unchanged != expected_git_unchanged
        ):
            raise ValueError("checkpoint Git unchanged flag is inconsistent")
        source_unchanged = record.get("source_unchanged_during_execution")
        expected_source_unchanged = (
            execution.source_closure.aggregate_sha3_256
            == publication_source.aggregate_sha3_256
        )
        if (
            not isinstance(source_unchanged, bool)
            or source_unchanged != expected_source_unchanged
        ):
            raise ValueError("checkpoint source unchanged flag is inconsistent")
        parent_value = record.get("parent_checkpoint_sha3_256")
        if parent_value is not None and not isinstance(parent_value, str):
            raise TypeError("parent checkpoint digest must be null or string")
        parent = parent_value
        if parent is not None:
            _validate_sha3(parent, label="parent checkpoint digest")
        return cls(
            format_id=format_id,
            format_version=format_version,
            checkpoint_kind=kind,
            observed_at_nyc=observed,
            execution=execution,
            publication_git=publication_git,
            publication_source_closure=publication_source,
            git_unchanged_during_execution=git_unchanged,
            source_unchanged_during_execution=source_unchanged,
            parent_checkpoint_sha3_256=parent,
        )

    @classmethod
    def capture(
        cls,
        *,
        format_id: str,
        format_version: int,
        checkpoint_kind: CheckpointKind,
        execution: ExecutionIdentity,
        repository_root: Path,
        source_paths: Iterable[Path],
        parent_checkpoint_sha3_256: str | None = None,
        observed_at_nyc: str | None = None,
    ) -> CheckpointHeader:
        if not format_id.strip():
            raise ValueError("checkpoint format ID must be nonempty")
        if format_version < 1:
            raise ValueError("checkpoint format version must be positive")
        if parent_checkpoint_sha3_256 is not None:
            _validate_sha3(
                parent_checkpoint_sha3_256,
                label="parent checkpoint digest",
            )
        publication_git = GitWitness.capture(repository_root)
        if Path(publication_git.repository_root) != Path(execution.git.repository_root):
            raise ValueError("checkpoint publication repository differs from execution")
        publication_source = SourceClosure.capture(
            Path(publication_git.repository_root), source_paths
        )
        return cls(
            format_id=format_id,
            format_version=format_version,
            checkpoint_kind=checkpoint_kind,
            observed_at_nyc=(
                _observed_now() if observed_at_nyc is None else observed_at_nyc
            ),
            execution=execution,
            publication_git=publication_git,
            publication_source_closure=publication_source,
            git_unchanged_during_execution=execution.git.same_checkout_state(
                publication_git
            ),
            source_unchanged_during_execution=(
                execution.source_closure.aggregate_sha3_256
                == publication_source.aggregate_sha3_256
            ),
            parent_checkpoint_sha3_256=parent_checkpoint_sha3_256,
        )

    def payload(self) -> dict[str, object]:
        return {
            "schema": CHECKPOINT_HEADER_SCHEMA,
            "author": AUTHOR,
            "format_id": self.format_id,
            "format_version": self.format_version,
            "checkpoint_kind": self.checkpoint_kind,
            "observed_at_nyc": self.observed_at_nyc,
            "execution": self.execution.payload(),
            "publication": {
                "git": self.publication_git.payload(),
                "source_closure": self.publication_source_closure.payload(),
            },
            "git_unchanged_during_execution": self.git_unchanged_during_execution,
            "source_unchanged_during_execution": (
                self.source_unchanged_during_execution
            ),
            "parent_checkpoint_sha3_256": self.parent_checkpoint_sha3_256,
        }
