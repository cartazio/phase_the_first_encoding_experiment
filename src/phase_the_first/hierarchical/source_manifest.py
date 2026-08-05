"""Content-address the complete hierarchical Python source closure.

Author: Carter Schonwald
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class SourceFileBinding:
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
class SourceClosureManifest:
    aggregate_sha3_256: str
    files: tuple[SourceFileBinding, ...]

    def payload(self) -> dict[str, object]:
        return {
            "algorithm": "sha3_256",
            "domain": "phase-the-first/hierarchical-source-closure/v1",
            "aggregate_sha3_256": self.aggregate_sha3_256,
            "files": tuple(binding.payload() for binding in self.files),
        }


def build_source_closure_manifest(
    source_root: Path,
    *,
    path_prefix: str = "",
) -> SourceClosureManifest:
    """Hash every Python source below ``source_root`` in canonical path order."""
    resolved_root = source_root.resolve(strict=True)
    source_paths = tuple(sorted(resolved_root.rglob("*.py")))
    if not source_paths:
        raise ValueError(f"source closure has no Python files: {resolved_root}")

    bindings: list[SourceFileBinding] = []
    aggregate = hashlib.sha3_256(b"phase-the-first/hierarchical-source-closure/v1\0")
    for source_path in source_paths:
        relative_path = source_path.relative_to(resolved_root).as_posix()
        labeled_path = f"{path_prefix.rstrip('/')}/{relative_path}".lstrip("/")
        encoded_path = labeled_path.encode("utf-8")
        content = source_path.read_bytes()
        content_digest = hashlib.sha3_256(content).digest()
        aggregate.update(len(encoded_path).to_bytes(8, "little"))
        aggregate.update(encoded_path)
        aggregate.update(len(content).to_bytes(8, "little"))
        aggregate.update(content_digest)
        bindings.append(
            SourceFileBinding(labeled_path, content_digest.hex(), len(content))
        )
    return SourceClosureManifest(aggregate.hexdigest(), tuple(bindings))


def hierarchical_source_closure_manifest() -> SourceClosureManifest:
    return build_source_closure_manifest(
        Path(__file__).resolve().parent,
        path_prefix="phase_the_first/hierarchical",
    )
