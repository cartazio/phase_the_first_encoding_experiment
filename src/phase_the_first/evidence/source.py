"""Content identity for an explicit causal source closure.

Author: Carter Schonwald
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import cast

SOURCE_CLOSURE_SCHEMA = "phase_the_first.source_closure.v1"
_AGGREGATE_DOMAIN = b"phase-the-first/source-closure/v1\0"


def _file_sha3(path: Path) -> tuple[str, int]:
    digest = hashlib.sha3_256()
    size = 0
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def _validate_digest(value: object, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA3-256 digest")
    return value


def _aggregate(bindings: Iterable[SourceBinding]) -> str:
    aggregate = hashlib.sha3_256(_AGGREGATE_DOMAIN)
    for binding in bindings:
        encoded_path = binding.path.encode("utf-8")
        aggregate.update(len(encoded_path).to_bytes(8, "little"))
        aggregate.update(encoded_path)
        aggregate.update(binding.size_bytes.to_bytes(8, "little"))
        aggregate.update(bytes.fromhex(binding.sha3_256))
    return aggregate.hexdigest()


@dataclass(frozen=True, slots=True, order=True)
class SourceBinding:
    path: str
    sha3_256: str
    size_bytes: int

    def payload(self) -> dict[str, str | int]:
        return {
            "path": self.path,
            "sha3_256": self.sha3_256,
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True, slots=True)
class SourceClosure:
    aggregate_sha3_256: str
    files: tuple[SourceBinding, ...]

    @classmethod
    def capture(
        cls,
        repository_root: Path,
        source_paths: Iterable[Path],
    ) -> SourceClosure:
        root = repository_root.resolve(strict=True)
        resolved: dict[str, Path] = {}
        for supplied_path in source_paths:
            candidate = (
                supplied_path if supplied_path.is_absolute() else root / supplied_path
            )
            source = candidate.resolve(strict=True)
            if not source.is_file():
                raise ValueError(f"causal source is not a regular file: {source}")
            try:
                relative = source.relative_to(root).as_posix()
            except ValueError as error:
                raise ValueError(
                    f"causal source lies outside the repository: {source}"
                ) from error
            if relative in resolved:
                raise ValueError(f"duplicate causal source path: {relative}")
            resolved[relative] = source
        if not resolved:
            raise ValueError("causal source closure must be nonempty")

        bindings: list[SourceBinding] = []
        for relative, source in sorted(resolved.items()):
            digest, size = _file_sha3(source)
            bindings.append(SourceBinding(relative, digest, size))
        frozen = tuple(bindings)
        return cls(_aggregate(frozen), frozen)

    @classmethod
    def from_payload(cls, value: object) -> SourceClosure:
        if not isinstance(value, dict):
            raise TypeError("source closure must be a JSON object")
        record = cast(dict[str, object], value)
        if record.get("schema") != SOURCE_CLOSURE_SCHEMA:
            raise ValueError("source closure schema differs")
        if record.get("algorithm") != "sha3_256":
            raise ValueError("source closure algorithm differs")
        files_value = record.get("files")
        if not isinstance(files_value, list):
            raise TypeError("source closure files must be a JSON array")
        bindings: list[SourceBinding] = []
        prior_path: str | None = None
        for index, item in enumerate(cast(list[object], files_value)):
            if not isinstance(item, dict):
                raise TypeError(f"source closure file {index} must be an object")
            binding = cast(dict[str, object], item)
            path_value = binding.get("path")
            if not isinstance(path_value, str) or not path_value:
                raise TypeError(f"source closure file {index} path must be a string")
            relative = PurePosixPath(path_value)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or relative.as_posix() != path_value
            ):
                raise ValueError(f"source closure file {index} path is unsafe")
            if prior_path is not None and path_value <= prior_path:
                raise ValueError("source closure files must be unique and sorted")
            digest = _validate_digest(
                binding.get("sha3_256"),
                label=f"source closure file {index} digest",
            )
            size = binding.get("size_bytes")
            if not isinstance(size, int) or isinstance(size, bool) or size < 0:
                raise TypeError(
                    f"source closure file {index} size must be nonnegative integer"
                )
            bindings.append(SourceBinding(path_value, digest, size))
            prior_path = path_value
        if not bindings:
            raise ValueError("source closure must contain at least one file")
        frozen = tuple(bindings)
        expected_aggregate = _aggregate(frozen)
        aggregate = _validate_digest(
            record.get("aggregate_sha3_256"),
            label="source closure aggregate",
        )
        if aggregate != expected_aggregate:
            raise ValueError("source closure aggregate digest differs")
        return cls(aggregate, frozen)

    def payload(self) -> dict[str, object]:
        return {
            "schema": SOURCE_CLOSURE_SCHEMA,
            "algorithm": "sha3_256",
            "aggregate_sha3_256": self.aggregate_sha3_256,
            "files": [binding.payload() for binding in self.files],
        }
