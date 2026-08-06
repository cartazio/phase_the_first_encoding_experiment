"""Rolling-hash content overlap index for corpus cleanup and split hygiene.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import tempfile
import unicodedata
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Self, cast

UINT64_MASK: Final = (1 << 64) - 1


def _rotation_table() -> tuple[int, ...]:
    return tuple(
        int.from_bytes(
            hashlib.sha3_256(b"phase-overlap-buzhash-v1\0" + bytes([value])).digest()[
                :8
            ],
            "little",
        )
        for value in range(256)
    )


BUZHASH_TABLE: Final = _rotation_table()


@dataclass(frozen=True)
class RollingChunkConfig:
    """Deterministic content-defined chunking parameters."""

    window_bytes: int = 64
    minimum_chunk_bytes: int = 2_048
    average_chunk_bytes: int = 8_192
    maximum_chunk_bytes: int = 32_768
    normalization: str = "unicode_nfc_casefold_flatten_whitespace_v1"

    def __post_init__(self) -> None:
        if self.window_bytes < 1:
            raise ValueError("rolling window must be positive")
        if self.minimum_chunk_bytes < self.window_bytes:
            raise ValueError("minimum chunk must contain one rolling window")
        if not (
            self.minimum_chunk_bytes
            <= self.average_chunk_bytes
            <= self.maximum_chunk_bytes
        ):
            raise ValueError("chunk sizes must satisfy minimum <= average <= maximum")
        if self.average_chunk_bytes & (self.average_chunk_bytes - 1):
            raise ValueError("average chunk size must be a power of two")
        if self.normalization != "unicode_nfc_casefold_flatten_whitespace_v1":
            raise ValueError(f"unknown overlap normalization {self.normalization!r}")

    @property
    def boundary_mask(self) -> int:
        return self.average_chunk_bytes - 1


DEFAULT_ROLLING_CHUNK_CONFIG: Final = RollingChunkConfig()


@dataclass(frozen=True)
class ContentChunk:
    ordinal: int
    start: int
    end: int
    sha3_256: bytes

    @property
    def byte_length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class IndexedDocument:
    document_key: str
    source_sha256: str
    source_bytes: int
    fingerprint_bytes: int
    chunk_occurrences: int
    unique_chunks: int


@dataclass(frozen=True)
class OverlapCandidate:
    document_key: str
    shared_bytes: int
    shorter_document_fraction: float
    longer_document_fraction: float


@dataclass(frozen=True)
class OverlapEdge:
    left_document_key: str
    right_document_key: str
    shared_bytes: int
    shorter_document_fraction: float
    longer_document_fraction: float


def rotate_left_64(value: int, amount: int) -> int:
    shift = amount & 63
    if shift == 0:
        return value & UINT64_MASK
    return ((value << shift) | (value >> (64 - shift))) & UINT64_MASK


def overlap_fingerprint_bytes(payload: bytes) -> bytes:
    """Project UTF-8 text into a case-folded, whitespace-flat flagging view.

    This fingerprint is only for overlap indexing. It is never training text.
    """
    text = payload.decode("utf-8")
    canonical = unicodedata.normalize("NFC", text)
    case_folded = unicodedata.normalize("NFC", canonical.casefold())
    return " ".join(case_folded.split()).encode("utf-8")


def rolling_chunks(
    payload: bytes, config: RollingChunkConfig = DEFAULT_ROLLING_CHUNK_CONFIG
) -> Iterator[ContentChunk]:
    """Yield SHA3-bound chunks whose boundaries come from a true rolling hash."""
    if not payload:
        return
    rolling = 0
    chunk_start = 0
    ordinal = 0
    window = config.window_bytes
    for index, incoming in enumerate(payload):
        if index < window:
            rolling = rotate_left_64(rolling, 1) ^ BUZHASH_TABLE[incoming]
        else:
            outgoing = payload[index - window]
            rolling = (
                rotate_left_64(rolling, 1)
                ^ rotate_left_64(BUZHASH_TABLE[outgoing], window)
                ^ BUZHASH_TABLE[incoming]
            )
        end = index + 1
        chunk_bytes = end - chunk_start
        eligible = chunk_bytes >= config.minimum_chunk_bytes and end >= window
        boundary = eligible and (
            (rolling & config.boundary_mask) == 0
            or chunk_bytes >= config.maximum_chunk_bytes
        )
        if boundary:
            body = payload[chunk_start:end]
            yield ContentChunk(
                ordinal, chunk_start, end, hashlib.sha3_256(body).digest()
            )
            ordinal += 1
            chunk_start = end
    if chunk_start < len(payload):
        body = payload[chunk_start:]
        yield ContentChunk(
            ordinal,
            chunk_start,
            len(payload),
            hashlib.sha3_256(body).digest(),
        )


class ContentOverlapIndex:
    """SQLite-backed document, chunk occurrence, and overlap-candidate index."""

    def __init__(
        self,
        path: Path,
        config: RollingChunkConfig = DEFAULT_ROLLING_CHUNK_CONFIG,
    ) -> None:
        self.path = path
        self.config = config
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.execute("PRAGMA journal_mode = WAL")
        self.connection.execute("PRAGMA synchronous = NORMAL")
        self._create_schema()
        self._bind_configuration()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self.connection.close()

    def _create_schema(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY,
                document_key TEXT NOT NULL UNIQUE,
                source_sha256 TEXT NOT NULL,
                source_bytes INTEGER NOT NULL,
                fingerprint_bytes INTEGER NOT NULL,
                chunk_occurrences INTEGER NOT NULL,
                unique_chunks INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                sha3_256 BLOB PRIMARY KEY,
                byte_length INTEGER NOT NULL,
                document_frequency INTEGER NOT NULL
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS document_chunks (
                document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                chunk_sha3_256 BLOB NOT NULL REFERENCES chunks(sha3_256),
                occurrences INTEGER NOT NULL,
                PRIMARY KEY (document_id, chunk_sha3_256)
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS document_chunks_by_hash
                ON document_chunks(chunk_sha3_256, document_id);
            CREATE TABLE IF NOT EXISTS chunk_occurrences (
                document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                ordinal INTEGER NOT NULL,
                start_byte INTEGER NOT NULL,
                end_byte INTEGER NOT NULL,
                chunk_sha3_256 BLOB NOT NULL REFERENCES chunks(sha3_256),
                PRIMARY KEY (document_id, ordinal)
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS chunk_occurrences_by_hash
                ON chunk_occurrences(chunk_sha3_256, document_id);
            """
        )

    def _bind_configuration(self) -> None:
        expected = json.dumps(asdict(self.config), sort_keys=True)
        row = self.connection.execute(
            "SELECT value FROM metadata WHERE key = 'rolling_chunk_config'"
        ).fetchone()
        if row is None:
            self.connection.execute(
                "INSERT INTO metadata(key, value) VALUES (?, ?)",
                ("rolling_chunk_config", expected),
            )
            self.connection.commit()
        elif str(row[0]) != expected:
            raise ValueError("overlap index uses different rolling chunk parameters")

    def _remove_document(self, document_id: int) -> None:
        hashes = [
            bytes(row[0])
            for row in self.connection.execute(
                "SELECT chunk_sha3_256 FROM document_chunks WHERE document_id = ?",
                (document_id,),
            )
        ]
        self.connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        self.connection.executemany(
            "UPDATE chunks SET document_frequency = document_frequency - 1 "
            "WHERE sha3_256 = ?",
            ((digest,) for digest in hashes),
        )
        self.connection.execute("DELETE FROM chunks WHERE document_frequency = 0")

    def index_document(self, document_key: str, payload: bytes) -> IndexedDocument:
        if not document_key:
            raise ValueError("document key must not be empty")
        source_sha256 = hashlib.sha256(payload).hexdigest()
        previous = self.connection.execute(
            "SELECT id, source_sha256 FROM documents WHERE document_key = ?",
            (document_key,),
        ).fetchone()
        if previous is not None and str(previous[1]) == source_sha256:
            result = self.document(document_key)
            if result is None:
                raise AssertionError("existing overlap document disappeared")
            return result

        fingerprint = overlap_fingerprint_bytes(payload)
        chunks = list(rolling_chunks(fingerprint, self.config))
        counts = Counter(chunk.sha3_256 for chunk in chunks)
        lengths = {chunk.sha3_256: chunk.byte_length for chunk in chunks}
        with self.connection:
            if previous is not None:
                self._remove_document(int(previous[0]))
            cursor = self.connection.execute(
                "INSERT INTO documents(document_key, source_sha256, source_bytes, "
                "fingerprint_bytes, chunk_occurrences, unique_chunks) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    document_key,
                    source_sha256,
                    len(payload),
                    len(fingerprint),
                    len(chunks),
                    len(counts),
                ),
            )
            if cursor.lastrowid is None:
                raise AssertionError("SQLite did not return an inserted document id")
            document_id = cursor.lastrowid
            for digest, occurrences in counts.items():
                self.connection.execute(
                    "INSERT INTO chunks(sha3_256, byte_length, document_frequency) "
                    "VALUES (?, ?, 1) ON CONFLICT(sha3_256) DO UPDATE SET "
                    "document_frequency = document_frequency + 1",
                    (digest, lengths[digest]),
                )
                self.connection.execute(
                    "INSERT INTO document_chunks(document_id, chunk_sha3_256, "
                    "occurrences) VALUES (?, ?, ?)",
                    (document_id, digest, occurrences),
                )
            self.connection.executemany(
                "INSERT INTO chunk_occurrences(document_id, ordinal, start_byte, "
                "end_byte, chunk_sha3_256) VALUES (?, ?, ?, ?, ?)",
                (
                    (
                        document_id,
                        chunk.ordinal,
                        chunk.start,
                        chunk.end,
                        chunk.sha3_256,
                    )
                    for chunk in chunks
                ),
            )
        result = self.document(document_key)
        if result is None:
            raise AssertionError("indexed overlap document disappeared")
        return result

    def document(self, document_key: str) -> IndexedDocument | None:
        row = self.connection.execute(
            "SELECT document_key, source_sha256, source_bytes, fingerprint_bytes, "
            "chunk_occurrences, unique_chunks FROM documents WHERE document_key = ?",
            (document_key,),
        ).fetchone()
        if row is None:
            return None
        return IndexedDocument(
            str(row[0]),
            str(row[1]),
            int(row[2]),
            int(row[3]),
            int(row[4]),
            int(row[5]),
        )

    def document_count(self) -> int:
        row = self.connection.execute("SELECT COUNT(*) FROM documents").fetchone()
        if row is None:
            raise AssertionError("SQLite did not return a document count")
        return int(row[0])

    def document_keys(self) -> tuple[str, ...]:
        return tuple(
            str(row[0])
            for row in self.connection.execute(
                "SELECT document_key FROM documents ORDER BY document_key"
            )
        )

    def remove_document(self, document_key: str) -> bool:
        """Remove one derived fingerprint document and repair chunk frequencies."""
        row = self.connection.execute(
            "SELECT id FROM documents WHERE document_key = ?", (document_key,)
        ).fetchone()
        if row is None:
            return False
        with self.connection:
            self._remove_document(int(row[0]))
        return True

    def overlap_candidates(
        self,
        document_key: str,
        *,
        minimum_shared_bytes: int = 2_048,
        maximum_chunk_document_frequency: int = 64,
    ) -> list[OverlapCandidate]:
        source_row = self.connection.execute(
            "SELECT id, fingerprint_bytes FROM documents WHERE document_key = ?",
            (document_key,),
        ).fetchone()
        if source_row is None:
            raise KeyError(document_key)
        source_id, source_bytes = int(source_row[0]), int(source_row[1])
        rows = self.connection.execute(
            """
            SELECT candidate.document_key, candidate.fingerprint_bytes,
                   SUM(chunk.byte_length) AS shared_bytes
            FROM document_chunks AS source_chunk
            JOIN chunks AS chunk
              ON chunk.sha3_256 = source_chunk.chunk_sha3_256
            JOIN document_chunks AS candidate_chunk
              ON candidate_chunk.chunk_sha3_256 = source_chunk.chunk_sha3_256
            JOIN documents AS candidate
              ON candidate.id = candidate_chunk.document_id
            WHERE source_chunk.document_id = ?
              AND candidate.id != ?
              AND chunk.document_frequency <= ?
            GROUP BY candidate.id
            HAVING shared_bytes >= ?
            ORDER BY shared_bytes DESC, candidate.document_key
            """,
            (
                source_id,
                source_id,
                maximum_chunk_document_frequency,
                minimum_shared_bytes,
            ),
        )
        candidates: list[OverlapCandidate] = []
        for key, candidate_bytes, shared_bytes in rows:
            shorter = min(source_bytes, int(candidate_bytes))
            longer = max(source_bytes, int(candidate_bytes))
            shared = int(shared_bytes)
            candidates.append(
                OverlapCandidate(
                    str(key),
                    shared,
                    shared / shorter if shorter else 0.0,
                    shared / longer if longer else 0.0,
                )
            )
        return candidates

    def overlap_edges(
        self,
        *,
        minimum_shared_bytes: int = 8_192,
        minimum_shorter_document_fraction: float = 0.10,
        maximum_chunk_document_frequency: int = 64,
    ) -> Iterator[OverlapEdge]:
        """Yield document-pair edges suitable for overlap-component splitting."""
        rows = self.connection.execute(
            """
            SELECT left_document.document_key,
                   right_document.document_key,
                   left_document.fingerprint_bytes,
                   right_document.fingerprint_bytes,
                   SUM(chunk.byte_length) AS shared_bytes
            FROM document_chunks AS left_chunk
            JOIN document_chunks AS right_chunk
              ON right_chunk.chunk_sha3_256 = left_chunk.chunk_sha3_256
             AND right_chunk.document_id > left_chunk.document_id
            JOIN chunks AS chunk
              ON chunk.sha3_256 = left_chunk.chunk_sha3_256
            JOIN documents AS left_document
              ON left_document.id = left_chunk.document_id
            JOIN documents AS right_document
              ON right_document.id = right_chunk.document_id
            WHERE chunk.document_frequency <= ?
            GROUP BY left_chunk.document_id, right_chunk.document_id
            HAVING shared_bytes >= ?
            ORDER BY left_chunk.document_id, right_chunk.document_id
            """,
            (maximum_chunk_document_frequency, minimum_shared_bytes),
        )
        for left_key, right_key, left_bytes, right_bytes, shared_bytes in rows:
            shorter = min(int(left_bytes), int(right_bytes))
            longer = max(int(left_bytes), int(right_bytes))
            shared = int(shared_bytes)
            shorter_fraction = shared / shorter if shorter else 0.0
            if shorter_fraction < minimum_shorter_document_fraction:
                continue
            yield OverlapEdge(
                str(left_key),
                str(right_key),
                shared,
                shorter_fraction,
                shared / longer if longer else 0.0,
            )


def index_manifest(
    index: ContentOverlapIndex, manifest: Path
) -> Iterator[dict[str, object]]:
    """Index JSONL records containing ``document_key`` and ``path``."""
    manifest_directory = manifest.resolve().parent
    for line_number, line in enumerate(
        manifest.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line:
            continue
        record: object = json.loads(line)
        if not isinstance(record, dict):
            raise TypeError(f"manifest line {line_number} is not an object")
        fields = cast(dict[str, object], record)
        document_key_value = fields.get("document_key")
        path_value = fields.get("path")
        if not isinstance(document_key_value, str) or not document_key_value:
            raise TypeError(f"manifest line {line_number} has no document_key string")
        if not isinstance(path_value, str) or not path_value:
            raise TypeError(f"manifest line {line_number} has no path string")
        document_key = document_key_value
        path = Path(path_value)
        if not path.is_absolute():
            path = manifest_directory / path
        result = index.index_document(document_key, path.read_bytes())
        yield {"event": "indexed", **asdict(result)}


def smoke() -> dict[str, object]:
    """Executable proof that shifted partial overlap is found and noise is not."""
    config = RollingChunkConfig(16, 128, 256, 1_024)
    shared = b"".join(
        f"Lemma {line:06d}: Alpha_{line} + Beta_{line} = Gamma_{line}\n".encode()
        for line in range(1_000)
    )
    first = b"first header\n" + shared + b"first ending\n"
    flattened_shared = shared.swapcase().replace(b" ", b"\t").replace(b"\n", b"\r\n")
    shifted = (
        b"a different and longer inserted header\n"
        + flattened_shared
        + b"other ending\n"
    )
    unrelated = b"unrelated zoological prose\n" * 300
    with (
        tempfile.TemporaryDirectory(prefix="phase-overlap-smoke-") as directory,
        ContentOverlapIndex(Path(directory) / "overlap.sqlite3", config) as index,
    ):
        index.index_document("first", first)
        index.index_document("shifted", shifted)
        index.index_document("unrelated", unrelated)
        candidates = index.overlap_candidates("first", minimum_shared_bytes=128)
        if not candidates or candidates[0].document_key != "shifted":
            raise AssertionError("rolling overlap smoke missed shifted duplicate")
        if any(item.document_key == "unrelated" for item in candidates):
            raise AssertionError("rolling overlap smoke admitted unrelated text")
        return {
            "event": "smoke_passed",
            "candidate": asdict(candidates[0]),
            "config": asdict(config),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    smoke_parser = subcommands.add_parser("smoke")
    smoke_parser.set_defaults(action="smoke")
    index_parser = subcommands.add_parser("index")
    index_parser.add_argument("database", type=Path)
    index_parser.add_argument("manifest", type=Path)
    index_parser.set_defaults(action="index")
    arguments = parser.parse_args()
    if arguments.action == "smoke":
        print(json.dumps(smoke(), indent=2, sort_keys=True))
        return
    database = Path(arguments.database)
    manifest = Path(arguments.manifest)
    with ContentOverlapIndex(database) as index:
        for event in index_manifest(index, manifest):
            print(json.dumps(event, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
