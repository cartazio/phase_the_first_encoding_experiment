"""Executable witnesses for shared evidence-artifact publication.

Author: Carter Schonwald
"""

from __future__ import annotations

from pathlib import Path

import pytest

from phase_the_first.evidence import (
    BundleMember,
    SourceClosure,
    canonical_json_bytes,
    deterministic_zip_bytes,
    read_bundle,
    snapshot_source_closure,
    write_bundle,
)


def test_canonical_json_rejects_nonfinite_numbers() -> None:
    with pytest.raises(ValueError, match="Out of range float values"):
        canonical_json_bytes({"not_evidence": float("nan")})


def test_deterministic_bundle_is_order_independent_and_path_safe(
    tmp_path: Path,
) -> None:
    members = (
        BundleMember("source/example.py", b"VALUE = 1\n"),
        BundleMember("artifacts/result.json", b"{}\n"),
    )
    assert deterministic_zip_bytes(members) == deterministic_zip_bytes(
        reversed(members)
    )
    with pytest.raises(ValueError, match="unsafe evidence-bundle member"):
        deterministic_zip_bytes((BundleMember("../escape", b"bad"),))

    bundle = write_bundle(
        tmp_path,
        description="example_evidence_bundle",
        format_version=2,
        stamp="20260816T120000NYC",
        members=members,
    )
    assert read_bundle(
        bundle,
        maximum_members=2,
        maximum_total_uncompressed_bytes=100,
    ) == {member.archive_path: member.payload for member in members}


def test_source_snapshot_requires_publication_bytes_to_remain_unchanged(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    source = repository / "mechanism.py"
    source.write_bytes(b"VALUE = 1\n")
    closure = SourceClosure.capture(repository, (source,))
    output = tmp_path / "output"
    output.mkdir()

    snapshots = snapshot_source_closure(
        output,
        repository,
        closure,
        description_prefix="example_source",
        format_version=2,
        stamp="20260816T120000NYC",
    )
    assert len(snapshots) == 1
    assert snapshots[0].artifact_path.read_bytes() == b"VALUE = 1\n"

    source.write_bytes(b"VALUE = 2\n")
    with pytest.raises(RuntimeError, match="changed before snapshot"):
        snapshot_source_closure(
            output,
            repository,
            closure,
            description_prefix="example_source",
            format_version=2,
            stamp="20260816T120001NYC",
        )
