"""Corpus-bound SQLite storage for compressed semantic coordinate runs.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import mmap
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Self, cast

import numpy as np

from .semantic_coordinates import cp1252_semantic_class_table
from .semantic_structure import SemanticRunTable, parse_semantic_runs

INDEX_SCHEMA = "phase_semantic_coordinate_index.v1"
PARSER_SCHEMA = "cp1252_forward_owned_semantic_runs.v1"
DEFAULT_ROOT = Path("data/gitenberg_full")
DEFAULT_CORPUS = DEFAULT_ROOT / "gitenberg_english_snapshot_v1.bin"
DEFAULT_SPANS = DEFAULT_ROOT / "gitenberg_english_snapshot_v1_spans.tsv"
DEFAULT_MANIFEST = DEFAULT_ROOT / "gitenberg_english_snapshot_v1_manifest.json"
DEFAULT_INDEX = DEFAULT_ROOT / "semantic_coordinates_cp1252_v1.sqlite3"


@dataclass(frozen=True)
class IndexedDocument:
    index: int
    split: str
    start: int
    end: int
    document_id: str
    body_sha3_256: str


def _sha3_file(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _parser_source_sha3() -> str:
    source = Path(__file__).with_name("semantic_structure.py")
    return _sha3_file(source)


def _byte_table_sha3() -> str:
    values = cp1252_semantic_class_table().numpy().astype(np.uint8, copy=False)
    return hashlib.sha3_256(values.tobytes()).hexdigest()


def _read_manifest(path: Path) -> dict[str, object]:
    value: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("corpus manifest must be a JSON object")
    return cast(dict[str, object], value)


def _read_spans(path: Path) -> list[IndexedDocument]:
    documents: list[IndexedDocument] = []
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = csv.reader(
            (line for line in stream if not line.startswith("#")), delimiter="\t"
        )
        for index, row in enumerate(rows):
            if len(row) < 7:
                raise ValueError("semantic index requires full-Gitenberg span rows")
            documents.append(
                IndexedDocument(
                    index=index,
                    split=row[0],
                    start=int(row[1]),
                    end=int(row[2]),
                    document_id=row[3],
                    body_sha3_256=row[6],
                )
            )
    return documents


def _encode_runs(runs: SemanticRunTable) -> bytes:
    if runs.document_bytes >= 2**31:
        raise ValueError("one document exceeds the semantic index int32 contract")
    payload = io.BytesIO()
    np.savez_compressed(
        payload,
        starts=runs.starts.astype(np.int32, copy=False),
        ends=runs.ends.astype(np.int32, copy=False),
        kinds=runs.kinds,
        word_index=runs.word_index.astype(np.int32, copy=False),
        words_in_sentence=runs.words_in_sentence.astype(np.int32, copy=False),
        sentence_index=runs.sentence_index.astype(np.int32, copy=False),
        sentences_in_paragraph=runs.sentences_in_paragraph.astype(np.int32, copy=False),
    )
    return payload.getvalue()


def _decode_runs(
    document_bytes: int, tail_formatting_start: int | None, payload: bytes
) -> SemanticRunTable:
    with np.load(io.BytesIO(payload), allow_pickle=False) as columns:
        return SemanticRunTable(
            document_bytes=document_bytes,
            starts=columns["starts"].astype(np.int64),
            ends=columns["ends"].astype(np.int64),
            kinds=columns["kinds"].astype(np.uint8),
            word_index=columns["word_index"].astype(np.int64),
            words_in_sentence=columns["words_in_sentence"].astype(np.int64),
            sentence_index=columns["sentence_index"].astype(np.int64),
            sentences_in_paragraph=columns["sentences_in_paragraph"].astype(np.int64),
            tail_formatting_start=tail_formatting_start,
        )


def _expected_metadata(
    corpus: Path, spans: Path, manifest_path: Path
) -> dict[str, str]:
    manifest = _read_manifest(manifest_path)
    if manifest.get("corpus_file") != corpus.name:
        raise ValueError("manifest does not name the supplied corpus")
    if manifest.get("spans_file") != spans.name:
        raise ValueError("manifest does not name the supplied spans")
    if manifest.get("bytes") != corpus.stat().st_size:
        raise ValueError("manifest byte count does not match the supplied corpus")
    spans_sha3 = _sha3_file(spans)
    if manifest.get("spans_sha3_256") != spans_sha3:
        raise ValueError("manifest digest does not match the supplied spans")
    corpus_sha3 = manifest.get("corpus_sha3_256")
    if not isinstance(corpus_sha3, str):
        raise TypeError("manifest lacks a corpus SHA3-256 string")
    return {
        "index_schema": INDEX_SCHEMA,
        "parser_schema": PARSER_SCHEMA,
        "parser_source_sha3_256": _parser_source_sha3(),
        "byte_class_table_sha3_256": _byte_table_sha3(),
        "corpus_sha3_256": corpus_sha3,
        "spans_sha3_256": spans_sha3,
        "manifest_sha3_256": _sha3_file(manifest_path),
    }


def _initialize_database(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=FULL;
        PRAGMA foreign_keys=ON;

        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        ) STRICT;

        CREATE TABLE IF NOT EXISTS documents (
            document_index INTEGER PRIMARY KEY,
            split TEXT NOT NULL,
            corpus_start INTEGER NOT NULL,
            corpus_end INTEGER NOT NULL,
            document_id TEXT NOT NULL UNIQUE,
            body_sha3_256 TEXT NOT NULL,
            run_count INTEGER NOT NULL,
            tail_formatting_start INTEGER,
            runs_npz BLOB NOT NULL
        ) STRICT;
        """
    )


def _bind_metadata(connection: sqlite3.Connection, expected: dict[str, str]) -> None:
    actual = dict(connection.execute("SELECT key, value FROM metadata"))
    if actual and actual != expected:
        differing = sorted(set(actual) | set(expected))
        detail = [key for key in differing if actual.get(key) != expected.get(key)]
        raise ValueError(f"semantic index identity differs at {detail}")
    if not actual:
        connection.executemany(
            "INSERT INTO metadata(key, value) VALUES (?, ?)", expected.items()
        )
        connection.commit()


def _existing_documents(connection: sqlite3.Connection) -> dict[int, str]:
    return {
        int(index): str(digest)
        for index, digest in connection.execute(
            "SELECT document_index, body_sha3_256 FROM documents"
        )
    }


def build_semantic_index(
    corpus_path: Path,
    spans_path: Path,
    manifest_path: Path,
    index_path: Path,
    commit_documents: int = 64,
) -> None:
    """Build or idempotently resume one corpus-bound semantic index."""
    if commit_documents < 1:
        raise ValueError("semantic index commit cadence must be positive")
    documents = _read_spans(spans_path)
    metadata = _expected_metadata(corpus_path, spans_path, manifest_path)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        sqlite3.connect(index_path) as connection,
        corpus_path.open("rb") as stream,
        mmap.mmap(stream.fileno(), length=0, access=mmap.ACCESS_READ) as corpus,
    ):
        _initialize_database(connection)
        _bind_metadata(connection, metadata)
        existing = _existing_documents(connection)
        for seen, document in enumerate(documents, start=1):
            prior_digest = existing.get(document.index)
            if prior_digest is not None:
                if prior_digest != document.body_sha3_256:
                    raise ValueError(
                        f"document {document.index} changed under an existing index"
                    )
                continue
            body = corpus[document.start : document.end]
            runs = parse_semantic_runs(body)
            connection.execute(
                """
                INSERT INTO documents(
                    document_index, split, corpus_start, corpus_end, document_id,
                    body_sha3_256, run_count, tail_formatting_start, runs_npz
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document.index,
                    document.split,
                    document.start,
                    document.end,
                    document.document_id,
                    document.body_sha3_256,
                    runs.starts.size,
                    runs.tail_formatting_start,
                    _encode_runs(runs),
                ),
            )
            if seen % commit_documents == 0:
                connection.commit()
                print(f"indexed {seen}/{len(documents)} documents", flush=True)
        connection.commit()
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")


class SemanticCoordinateIndex:
    """Read-only access to one verified semantic coordinate index."""

    def __init__(self, path: Path) -> None:
        uri = f"{path.resolve().as_uri()}?mode=ro&immutable=1"
        self.connection = sqlite3.connect(uri, uri=True)

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def metadata(self) -> dict[str, str]:
        return dict(self.connection.execute("SELECT key, value FROM metadata"))

    def document(self, document_index: int) -> SemanticRunTable:
        row = self.connection.execute(
            """
            SELECT corpus_end - corpus_start, tail_formatting_start, runs_npz
            FROM documents WHERE document_index = ?
            """,
            (document_index,),
        ).fetchone()
        if row is None:
            raise KeyError(f"semantic index has no document {document_index}")
        document_bytes, tail_start, payload = row
        if not isinstance(payload, bytes):
            raise TypeError("semantic run payload is not bytes")
        return _decode_runs(
            int(document_bytes),
            None if tail_start is None else int(tail_start),
            payload,
        )

    def document_indices(self) -> Iterator[int]:
        rows = self.connection.execute(
            "SELECT document_index FROM documents ORDER BY document_index"
        )
        for (document_index,) in rows:
            yield int(document_index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--spans", type=Path, default=DEFAULT_SPANS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--commit-documents", type=int, default=64)
    args = parser.parse_args()
    build_semantic_index(
        args.corpus,
        args.spans,
        args.manifest,
        args.output,
        args.commit_documents,
    )


if __name__ == "__main__":
    main()
