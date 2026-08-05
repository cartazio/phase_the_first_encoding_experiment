"""Integrity contracts for provenance-bound prose corpora.

Author: Carter Schonwald
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from phase_the_first.hierarchical.corpus import load_prose_documents


@dataclass(frozen=True, slots=True)
class CorpusCoordinateConfig:
    moduli: tuple[int, ...] = (11, 97, 193, 257)


def write_fixture(
    root: Path,
    *,
    include_written_hash: bool,
    corrupt_written_hash: bool = False,
) -> tuple[Path, Path]:
    bodies = (b"train\n", b"validation\n", b"test\n")
    splits = ("train", "val", "test")
    corpus = b"".join(bodies)
    records: list[dict[str, object]] = []
    offset = 0
    for index, (body, split) in enumerate(zip(bodies, splits, strict=True), start=1):
        written_sha256 = hashlib.sha256(body).hexdigest()
        record: dict[str, object] = {
            "document_id": f"{index:064x}",
            "corpus_split": split,
            "body_start": offset,
            "body_end": offset + len(body),
            "payload_sha256": (
                hashlib.sha256(b"raw downloaded payload " + body).hexdigest()
                if include_written_hash
                else written_sha256
            ),
        }
        if include_written_hash:
            record["written_sha256"] = (
                "0" * 64 if corrupt_written_hash else written_sha256
            )
        records.append(record)
        offset += len(body)

    corpus_path = root / "corpus.txt"
    ledger_path = root / "ledger.jsonl"
    corpus_path.write_bytes(corpus)
    ledger_path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    return corpus_path, ledger_path


def test_v2_ledger_verifies_written_body_not_download_payload(tmp_path: Path) -> None:
    corpus_path, ledger_path = write_fixture(tmp_path, include_written_hash=True)
    corpus = load_prose_documents(
        corpus_path,
        ledger_path,
        CorpusCoordinateConfig(),
        include_test=False,
    )
    assert len(corpus.train) == 1
    assert len(corpus.validation) == 1
    assert corpus.test is None


def test_v1_ledger_falls_back_to_payload_hash(tmp_path: Path) -> None:
    corpus_path, ledger_path = write_fixture(tmp_path, include_written_hash=False)
    corpus = load_prose_documents(
        corpus_path,
        ledger_path,
        CorpusCoordinateConfig(),
        include_test=True,
    )
    assert corpus.test is not None
    assert len(corpus.test) == 1


def test_written_body_corruption_is_rejected(tmp_path: Path) -> None:
    corpus_path, ledger_path = write_fixture(
        tmp_path,
        include_written_hash=True,
        corrupt_written_hash=True,
    )
    with pytest.raises(RuntimeError, match="written body mismatch"):
        _ = load_prose_documents(
            corpus_path,
            ledger_path,
            CorpusCoordinateConfig(),
            include_test=False,
        )
