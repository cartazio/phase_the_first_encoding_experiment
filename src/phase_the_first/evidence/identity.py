"""Versioned identity for one evidence-producing execution.

Author: Carter Schonwald
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import distributions
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo

from .git import GitWitness
from .source import SourceClosure

EXECUTION_IDENTITY_SCHEMA = "phase_the_first.execution_identity.v1"
_NYC = ZoneInfo("America/New_York")


def _canonical_json_bytes(payload: object) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _observed_now() -> str:
    return datetime.now(_NYC).isoformat(timespec="microseconds")


@dataclass(frozen=True, slots=True)
class DistributionIdentity:
    name: str
    version: str
    record_sha3_256: str | None
    direct_url_sha3_256: str | None

    @classmethod
    def from_payload(cls, value: object, *, index: int) -> DistributionIdentity:
        if not isinstance(value, dict):
            raise TypeError(f"runtime distribution {index} must be a JSON object")
        record = cast(dict[str, object], value)
        name = record.get("name")
        version = record.get("version")
        if not isinstance(name, str) or not name:
            raise TypeError(f"runtime distribution {index} name must be a string")
        if not isinstance(version, str) or not version:
            raise TypeError(f"runtime distribution {index} version must be a string")

        def optional_digest(key: str) -> str | None:
            item = record.get(key)
            if item is None:
                return None
            if (
                not isinstance(item, str)
                or len(item) != 64
                or any(character not in "0123456789abcdef" for character in item)
            ):
                raise ValueError(f"runtime distribution {index} {key} must be SHA3-256")
            return item

        return cls(
            name=name,
            version=version,
            record_sha3_256=optional_digest("record_sha3_256"),
            direct_url_sha3_256=optional_digest("direct_url_sha3_256"),
        )

    def payload(self) -> dict[str, str | None]:
        return {
            "name": self.name,
            "version": self.version,
            "record_sha3_256": self.record_sha3_256,
            "direct_url_sha3_256": self.direct_url_sha3_256,
        }


def _metadata_text_digest(value: str | None) -> str | None:
    return (
        None if value is None else hashlib.sha3_256(value.encode("utf-8")).hexdigest()
    )


def _distribution_sort_key(
    item: DistributionIdentity,
) -> tuple[str, str, str, str, str]:
    return (
        item.name.casefold(),
        item.name,
        item.version,
        item.record_sha3_256 or "",
        item.direct_url_sha3_256 or "",
    )


def _capture_distributions() -> tuple[DistributionIdentity, ...]:
    identities: list[DistributionIdentity] = []
    for distribution in distributions():
        name = distribution.metadata.get("Name")
        if not isinstance(name, str) or not name:
            raise RuntimeError("installed distribution has no metadata name")
        version = distribution.version
        if not version:
            raise RuntimeError(f"installed distribution {name!r} has no version")
        identities.append(
            DistributionIdentity(
                name=name,
                version=version,
                record_sha3_256=_metadata_text_digest(distribution.read_text("RECORD")),
                direct_url_sha3_256=_metadata_text_digest(
                    distribution.read_text("direct_url.json")
                ),
            )
        )
    return tuple(sorted(identities, key=_distribution_sort_key))


def _distributions_from_payload(value: object) -> tuple[DistributionIdentity, ...]:
    if not isinstance(value, list):
        raise TypeError("runtime installed_distributions must be a JSON array")
    identities = tuple(
        DistributionIdentity.from_payload(item, index=index)
        for index, item in enumerate(cast(list[object], value))
    )
    if not identities:
        raise ValueError("runtime installed_distributions must be nonempty")
    if identities != tuple(sorted(identities, key=_distribution_sort_key)):
        raise ValueError("runtime installed_distributions must be sorted")
    return identities


@dataclass(frozen=True, slots=True)
class RuntimeIdentity:
    python_implementation: str
    python_version: str
    python_executable: str
    platform: str
    machine: str
    processor: str
    installed_distributions: tuple[DistributionIdentity, ...]

    @classmethod
    def from_payload(cls, value: object) -> RuntimeIdentity:
        if not isinstance(value, dict):
            raise TypeError("runtime identity must be a JSON object")
        record = cast(dict[str, object], value)

        def required_string(key: str) -> str:
            item = record.get(key)
            if not isinstance(item, str) or not item:
                raise TypeError(f"runtime identity {key} must be a nonempty string")
            return item

        return cls(
            python_implementation=required_string("python_implementation"),
            python_version=required_string("python_version"),
            python_executable=required_string("python_executable"),
            platform=required_string("platform"),
            machine=required_string("machine"),
            processor=required_string("processor"),
            installed_distributions=_distributions_from_payload(
                record.get("installed_distributions")
            ),
        )

    @classmethod
    def capture(cls) -> RuntimeIdentity:
        return cls(
            python_implementation=platform.python_implementation(),
            python_version=platform.python_version(),
            python_executable=str(Path(sys.executable).resolve()),
            platform=platform.platform(),
            machine=platform.machine() or "unknown",
            processor=platform.processor() or "unknown",
            installed_distributions=_capture_distributions(),
        )

    def payload(self) -> dict[str, object]:
        return {
            "python_implementation": self.python_implementation,
            "python_version": self.python_version,
            "python_executable": self.python_executable,
            "platform": self.platform,
            "machine": self.machine,
            "processor": self.processor,
            "installed_distributions": [
                distribution.payload() for distribution in self.installed_distributions
            ],
        }


@dataclass(frozen=True, slots=True)
class ExecutionIdentity:
    execution_id: str
    observed_at_nyc: str
    command: tuple[str, ...]
    working_directory: str
    working_directory_repository_relative: str | None
    git: GitWitness
    source_closure: SourceClosure
    runtime: RuntimeIdentity

    @classmethod
    def from_payload(cls, value: object) -> ExecutionIdentity:
        if not isinstance(value, dict):
            raise TypeError("execution identity must be a JSON object")
        record = cast(dict[str, object], value)
        if record.get("schema") != EXECUTION_IDENTITY_SCHEMA:
            raise ValueError("execution identity schema differs")
        execution_id = record.get("execution_id")
        if (
            not isinstance(execution_id, str)
            or len(execution_id) != 64
            or any(character not in "0123456789abcdef" for character in execution_id)
        ):
            raise ValueError("execution identity digest is malformed")
        observed = record.get("observed_at_nyc")
        if not isinstance(observed, str):
            raise TypeError("execution identity timestamp must be a string")
        try:
            observed_time = datetime.fromisoformat(observed)
        except ValueError as error:
            raise ValueError("execution identity timestamp is malformed") from error
        if observed_time.tzinfo is None:
            raise ValueError("execution identity timestamp must have a UTC offset")
        command_value = record.get("command")
        if not isinstance(command_value, list):
            raise TypeError("execution identity command must be a JSON array")
        command_items = cast(list[object], command_value)
        if not command_items or any(
            not isinstance(item, str) or not item for item in command_items
        ):
            raise ValueError("execution identity command must contain strings")
        command = tuple(cast(list[str], command_items))
        working_directory = record.get("working_directory")
        if not isinstance(working_directory, str) or not working_directory:
            raise TypeError("execution working directory must be a nonempty string")
        relative_value = record.get("working_directory_repository_relative")
        if relative_value is not None and (
            not isinstance(relative_value, str) or not relative_value
        ):
            raise TypeError(
                "execution repository-relative directory must be null or string"
            )
        relative = relative_value
        git = GitWitness.from_payload(record.get("git"))
        source_closure = SourceClosure.from_payload(record.get("source_closure"))
        runtime = RuntimeIdentity.from_payload(record.get("runtime"))
        identity_without_id: dict[str, object] = {
            "schema": EXECUTION_IDENTITY_SCHEMA,
            "observed_at_nyc": observed,
            "command": list(command),
            "working_directory": working_directory,
            "working_directory_repository_relative": relative,
            "git": git.payload(),
            "source_closure": source_closure.payload(),
            "runtime": runtime.payload(),
        }
        expected_id = hashlib.sha3_256(
            b"phase-the-first/execution-identity/v1\0"
            + _canonical_json_bytes(identity_without_id)
        ).hexdigest()
        if execution_id != expected_id:
            raise ValueError("execution identity digest differs")
        return cls(
            execution_id=execution_id,
            observed_at_nyc=observed,
            command=command,
            working_directory=working_directory,
            working_directory_repository_relative=relative,
            git=git,
            source_closure=source_closure,
            runtime=runtime,
        )

    @classmethod
    def capture(
        cls,
        repository_root: Path,
        source_paths: Iterable[Path],
        *,
        command: Sequence[str] | None = None,
        working_directory: Path | None = None,
        observed_at_nyc: str | None = None,
    ) -> ExecutionIdentity:
        git = GitWitness.capture(repository_root)
        root = Path(git.repository_root)
        source_closure = SourceClosure.capture(root, source_paths)
        cwd = (
            Path.cwd().resolve(strict=True)
            if working_directory is None
            else working_directory.resolve(strict=True)
        )
        try:
            relative_cwd: str | None = cwd.relative_to(root).as_posix() or "."
        except ValueError:
            relative_cwd = None
        resolved_command = tuple(sys.argv if command is None else command)
        if not resolved_command:
            raise ValueError("execution command must be nonempty")
        observed = _observed_now() if observed_at_nyc is None else observed_at_nyc
        runtime = RuntimeIdentity.capture()
        identity_without_id: dict[str, object] = {
            "schema": EXECUTION_IDENTITY_SCHEMA,
            "observed_at_nyc": observed,
            "command": list(resolved_command),
            "working_directory": str(cwd),
            "working_directory_repository_relative": relative_cwd,
            "git": git.payload(),
            "source_closure": source_closure.payload(),
            "runtime": runtime.payload(),
        }
        execution_id = hashlib.sha3_256(
            b"phase-the-first/execution-identity/v1\0"
            + _canonical_json_bytes(identity_without_id)
        ).hexdigest()
        return cls(
            execution_id=execution_id,
            observed_at_nyc=observed,
            command=resolved_command,
            working_directory=str(cwd),
            working_directory_repository_relative=relative_cwd,
            git=git,
            source_closure=source_closure,
            runtime=runtime,
        )

    def payload(self) -> dict[str, object]:
        return {
            "schema": EXECUTION_IDENTITY_SCHEMA,
            "execution_id": self.execution_id,
            "observed_at_nyc": self.observed_at_nyc,
            "command": list(self.command),
            "working_directory": self.working_directory,
            "working_directory_repository_relative": (
                self.working_directory_repository_relative
            ),
            "git": self.git.payload(),
            "source_closure": self.source_closure.payload(),
            "runtime": self.runtime.payload(),
        }
