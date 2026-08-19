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
    extra_sources: tuple[tuple[Path, str], ...] = (),
) -> SourceClosureManifest:
    """Hash every Python source below ``source_root`` in canonical path order."""
    resolved_root = source_root.resolve(strict=True)
    labeled_sources = [
        (
            source_path,
            f"{path_prefix.rstrip('/')}/{source_path.relative_to(resolved_root).as_posix()}".lstrip(
                "/"
            ),
        )
        for source_path in resolved_root.rglob("*.py")
    ]
    labeled_sources.extend(
        (source_path.resolve(strict=True), label)
        for source_path, label in extra_sources
    )
    labeled_sources.sort(key=lambda item: item[1])
    if not labeled_sources:
        raise ValueError(f"source closure has no Python files: {resolved_root}")
    labels = tuple(label for _, label in labeled_sources)
    if len(set(labels)) != len(labels):
        raise ValueError("source closure contains duplicate labeled paths")

    bindings: list[SourceFileBinding] = []
    aggregate = hashlib.sha3_256(b"phase-the-first/hierarchical-source-closure/v1\0")
    for source_path, labeled_path in labeled_sources:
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
    hierarchical_root = Path(__file__).resolve().parent
    unit_complex_source = hierarchical_root.parent / "unit_complex_vector.py"
    return build_source_closure_manifest(
        hierarchical_root,
        path_prefix="phase_the_first/hierarchical",
        extra_sources=(
            (unit_complex_source, "phase_the_first/unit_complex_vector.py"),
        ),
    )
