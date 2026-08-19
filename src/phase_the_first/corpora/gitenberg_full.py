#!/usr/bin/env python3
"""Resumable, commit-pinned full-English GITenberg corpus pipeline.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import re
import sqlite3
import subprocess
import tempfile
from collections.abc import Buffer, Generator, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO, Final, Protocol, cast

from phase_the_first.corpora.content_overlap import ContentOverlapIndex
from phase_the_first.corpora.gitenberg_shelves import (
    CatalogBook,
    Repository,
    build_org_index,
    clone_repository,
    load_catalog_selection,
    load_collision_ids,
    sha256,
    source_paths,
    write_atomic,
)

START_MARKER: Final = re.compile(
    r"^\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*\s*$",
    re.IGNORECASE | re.MULTILINE,
)
END_MARKER: Final = re.compile(
    r"^\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*\s*$",
    re.IGNORECASE | re.MULTILINE,
)
OVERLAP_DATABASE_NAME: Final = "content_overlap_casefold_v1.sqlite3"
ASSEMBLY_STEM: Final = "gitenberg_english_snapshot_v1"


@dataclass(frozen=True)
class HarvestedSource:
    document_key: str
    ebook_id: int
    title: str
    language: str
    shelves: tuple[str, ...]
    repository: str
    clone_url: str
    commit: str
    git_path: str
    source_encoding: str
    body_extraction: str
    source_bytes: int
    source_sha256: str
    body_bytes: int
    body_sha256: str
    body_sha3_256: str
    body_path: str


@dataclass(frozen=True)
class HarvestMaterial:
    source: HarvestedSource
    body: bytes


class IncrementalDigest(Protocol):
    def update(self, data: Buffer, /) -> None: ...


class DisjointSet:
    """Lexicographically rooted union-find for stable overlap components."""

    def __init__(self, keys: Sequence[str]) -> None:
        self.parents = {key: key for key in keys}

    def find(self, key: str) -> str:
        parent = self.parents[key]
        if parent != key:
            self.parents[key] = self.find(parent)
        return self.parents[key]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        root, child = sorted((left_root, right_root))
        self.parents[child] = root

    def components(self) -> dict[str, list[str]]:
        result: dict[str, list[str]] = {}
        for key in sorted(self.parents):
            result.setdefault(self.find(key), []).append(key)
        return result


def _json_object(line: str) -> dict[str, object]:
    value: object = json.loads(line)
    if not isinstance(value, dict):
        raise TypeError("JSONL record is not an object")
    return cast(dict[str, object], value)


def _required_string(record: dict[str, object], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str):
        raise TypeError(f"harvest record {key!r} is not a string")
    return value


def _required_integer(record: dict[str, object], key: str) -> int:
    value = record.get(key)
    if not isinstance(value, int):
        raise TypeError(f"harvest record {key!r} is not an integer")
    return value


def harvested_source_from_json(line: str) -> HarvestedSource:
    record = _json_object(line)
    shelf_value = record.get("shelves")
    if not isinstance(shelf_value, list):
        raise TypeError("harvest record 'shelves' is not a string list")
    shelf_values = cast(list[object], shelf_value)
    if not all(isinstance(value, str) for value in shelf_values):
        raise TypeError("harvest record 'shelves' is not a string list")
    shelves = tuple(cast(list[str], shelf_values))
    return HarvestedSource(
        document_key=_required_string(record, "document_key"),
        ebook_id=_required_integer(record, "ebook_id"),
        title=_required_string(record, "title"),
        language=_required_string(record, "language"),
        shelves=shelves,
        repository=_required_string(record, "repository"),
        clone_url=_required_string(record, "clone_url"),
        commit=_required_string(record, "commit"),
        git_path=_required_string(record, "git_path"),
        source_encoding=_required_string(record, "source_encoding"),
        body_extraction=_required_string(record, "body_extraction"),
        source_bytes=_required_integer(record, "source_bytes"),
        source_sha256=_required_string(record, "source_sha256"),
        body_bytes=_required_integer(record, "body_bytes"),
        body_sha256=_required_string(record, "body_sha256"),
        body_sha3_256=_required_string(record, "body_sha3_256"),
        body_path=_required_string(record, "body_path"),
    )


def load_harvested_sources(path: Path) -> list[HarvestedSource]:
    if not path.exists():
        return []
    return [
        harvested_source_from_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def append_json_line(stream: BinaryIO, record: object) -> None:
    payload = (json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n").encode()
    stream.write(payload)


def decode_source(payload: bytes) -> tuple[str, str]:
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return payload.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise AssertionError("latin-1 must decode every byte string")


def normalized_body(payload: bytes) -> tuple[bytes, str, str]:
    text, encoding = decode_source(payload)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    start = START_MARKER.search(text)
    end = END_MARKER.search(text, start.end() if start else 0)
    if start is not None and end is not None and end.start() > start.end():
        text = text[start.end() : end.start()]
        extraction = "project_gutenberg_markers_v1"
    else:
        extraction = "full_tracked_text_v1"
    body = text.strip().encode("utf-8") + b"\n"
    if len(body) < 512:
        raise ValueError(f"normalized body is implausibly short: {len(body)} bytes")
    return body, encoding, extraction


def selected_books_and_repositories(
    catalog_root: Path,
) -> tuple[list[CatalogBook], dict[int, Repository], str, int]:
    books, catalog_digest = load_catalog_selection(
        catalog_root,
        shelves=None,
        languages=frozenset({"en"}),
    )
    repositories = build_org_index(catalog_root)
    collision_ids = load_collision_ids(
        catalog_root / "gitenberg_repository_collisions.jsonl"
    )
    excluded_collision_count = sum(book.ebook_id in collision_ids for book in books)
    selected = [
        book
        for book in books
        if book.ebook_id in repositories and book.ebook_id not in collision_ids
    ]
    return selected, repositories, catalog_digest, excluded_collision_count


def corpus_census(catalog_root: Path) -> dict[str, object]:
    books, repositories, catalog_digest, collision_count = (
        selected_books_and_repositories(catalog_root)
    )
    return {
        "catalog_sha256": catalog_digest,
        "english_texts_with_unique_gitenberg_repository": len(books),
        "gitenberg_repositories": len(repositories),
        "ambiguous_repository_ids_excluded": collision_count,
    }


def harvest_one(
    repository_root: Path,
    book: CatalogBook,
    repository: Repository,
) -> HarvestMaterial:
    clone, commit = clone_repository(repository_root, repository)
    paths = source_paths(clone, "Canonical Text", book.ebook_id)
    if not paths:
        raise ValueError("no tracked canonical text file")
    path = paths[0]
    source_payload = (clone / path).read_bytes()
    body, encoding, extraction = normalized_body(source_payload)
    body_sha3 = hashlib.sha3_256(body).hexdigest()
    relative_body_path = Path("documents") / body_sha3[:2] / f"{body_sha3}.txt"
    source = HarvestedSource(
        document_key=f"gitenberg:{book.ebook_id}:{path.as_posix()}",
        ebook_id=book.ebook_id,
        title=book.title,
        language=book.language,
        shelves=book.shelves,
        repository=repository.full_name,
        clone_url=repository.clone_url,
        commit=commit,
        git_path=path.as_posix(),
        source_encoding=encoding,
        body_extraction=extraction,
        source_bytes=len(source_payload),
        source_sha256=sha256(source_payload),
        body_bytes=len(body),
        body_sha256=sha256(body),
        body_sha3_256=body_sha3,
        body_path=relative_body_path.as_posix(),
    )
    return HarvestMaterial(source, body)


def _batches[T](items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _persist_material(output_root: Path, material: HarvestMaterial) -> Path:
    path = output_root / material.source.body_path
    if path.exists():
        existing = path.read_bytes()
        if hashlib.sha3_256(existing).hexdigest() != material.source.body_sha3_256:
            raise ValueError(f"content-address collision at {path}")
        return path
    write_atomic(path, material.body)
    return path


def harvest(
    catalog_root: Path,
    output_root: Path,
    *,
    workers: int,
    limit: int | None,
) -> dict[str, object]:
    books, repositories, catalog_digest, collision_count = (
        selected_books_and_repositories(catalog_root)
    )
    if limit is not None:
        books = books[:limit]
    output_root.mkdir(parents=True, exist_ok=True)
    ledger_path = output_root / "harvest.jsonl"
    failures_path = output_root / "failures.jsonl"
    completed = {
        source.ebook_id: source for source in load_harvested_sources(ledger_path)
    }
    pending = [book for book in books if book.ebook_id not in completed]
    succeeded = 0
    failed = 0
    overlap_document_count = 0
    overlap_path = output_root / OVERLAP_DATABASE_NAME
    with (
        ledger_path.open("ab") as ledger,
        failures_path.open("ab") as failures,
        ContentOverlapIndex(overlap_path) as overlap,
        ThreadPoolExecutor(max_workers=workers) as executor,
    ):
        for batch in _batches(pending, max(workers * 4, 1)):
            futures: dict[Future[HarvestMaterial], CatalogBook] = {
                executor.submit(
                    harvest_one,
                    catalog_root,
                    book,
                    repositories[book.ebook_id],
                ): book
                for book in batch
            }
            for future in as_completed(futures):
                book = futures[future]
                try:
                    material = future.result()
                    body_path = _persist_material(output_root, material)
                    overlap.index_document(material.source.document_key, material.body)
                    append_json_line(ledger, asdict(material.source))
                    succeeded += 1
                    event: dict[str, object] = {
                        "event": "harvested",
                        "ebook_id": book.ebook_id,
                        "body_bytes": material.source.body_bytes,
                        "body_path": body_path.relative_to(output_root).as_posix(),
                    }
                except (
                    OSError,
                    RuntimeError,
                    subprocess.CalledProcessError,
                    ValueError,
                ) as error:
                    append_json_line(
                        failures,
                        {"ebook_id": book.ebook_id, "error": str(error)},
                    )
                    failed += 1
                    event = {
                        "event": "harvest_failure",
                        "ebook_id": book.ebook_id,
                        "error": str(error),
                    }
                print(json.dumps(event, ensure_ascii=False, sort_keys=True), flush=True)
            ledger.flush()
            failures.flush()
            os.fsync(ledger.fileno())
            os.fsync(failures.fileno())
        overlap_document_count = overlap.document_count()
    state: dict[str, object] = {
        "schema": "gitenberg_english_harvest.v1",
        "catalog_sha256": catalog_digest,
        "eligible_books": len(books),
        "already_complete": len(books) - len(pending),
        "completed_this_invocation": succeeded,
        "failed_this_invocation": failed,
        "ambiguous_repository_ids_excluded": collision_count,
        "overlap_indexed_documents": overlap_document_count,
    }
    write_atomic(
        output_root / "harvest_state.json",
        (json.dumps(state, indent=2, sort_keys=True) + "\n").encode(),
    )
    return state


def index_existing(output_root: Path) -> dict[str, object]:
    sources = load_harvested_sources(output_root / "harvest.jsonl")
    expected = {source.document_key: source for source in sources}
    if len(expected) != len(sources):
        raise ValueError("harvest ledger contains duplicate document keys")
    with ContentOverlapIndex(output_root / OVERLAP_DATABASE_NAME) as overlap:
        existing = set(overlap.document_keys())
        removed = sorted(existing - expected.keys())
        for document_key in removed:
            if not overlap.remove_document(document_key):
                raise AssertionError("overlap document disappeared during reconcile")
        missing = [source for key, source in expected.items() if key not in existing]
        for ordinal, source in enumerate(missing, start=1):
            path = output_root / source.body_path
            overlap.index_document(source.document_key, path.read_bytes())
            if ordinal % 100 == 0 or ordinal == len(missing):
                print(
                    json.dumps(
                        {
                            "event": "overlap_index_progress",
                            "indexed": ordinal,
                            "missing": len(missing),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
        return {
            "documents": overlap.document_count(),
            "added": len(missing),
            "removed": len(removed),
        }


def repair_harvested_source(
    catalog_root: Path, output_root: Path, *, ebook_id: int
) -> dict[str, object]:
    """Replace one harvested source after a selection-procedure correction."""
    books, repositories, _, _ = selected_books_and_repositories(catalog_root)
    matching_books = [book for book in books if book.ebook_id == ebook_id]
    if len(matching_books) != 1:
        raise ValueError(f"ebook {ebook_id} is not uniquely eligible")
    repository = repositories[ebook_id]
    material = harvest_one(catalog_root, matching_books[0], repository)
    _persist_material(output_root, material)

    ledger_path = output_root / "harvest.jsonl"
    sources = load_harvested_sources(ledger_path)
    previous = [source for source in sources if source.ebook_id == ebook_id]
    if len(previous) != 1:
        raise ValueError(f"ebook {ebook_id} does not have one harvested source")
    replacement = material.source
    revised = [
        replacement if source.ebook_id == ebook_id else source for source in sources
    ]
    ledger_payload = b"".join(
        (json.dumps(asdict(source), ensure_ascii=False, sort_keys=True) + "\n").encode()
        for source in revised
    )
    write_atomic(ledger_path, ledger_payload)
    index_result = index_existing(output_root)
    return {
        "event": "harvest_repaired",
        "ebook_id": ebook_id,
        "previous_document_key": previous[0].document_key,
        "replacement_document_key": replacement.document_key,
        "replacement_body_bytes": replacement.body_bytes,
        "overlap_indexed_documents": index_result["documents"],
    }


def _split_for_component(component: str, seed: int) -> str:
    bucket = (
        int.from_bytes(
            hashlib.sha3_256(f"{seed}:{component}".encode()).digest()[:8], "big"
        )
        % 20
    )
    if bucket == 18:
        return "val"
    if bucket == 19:
        return "test"
    return "train"


@contextmanager
def _native_overlap_snapshot(source: Path) -> Generator[Path]:
    """Stage one consistent SQLite snapshot away from slow DrvFS random I/O."""
    with tempfile.TemporaryDirectory(prefix="phase-gitenberg-overlap-") as directory:
        snapshot = Path(directory) / source.name
        with (
            sqlite3.connect(source) as source_database,
            sqlite3.connect(snapshot) as snapshot_database,
        ):
            source_database.backup(snapshot_database)
        yield snapshot


def _copy_body_mapped(
    source: Path,
    destination: mmap.mmap,
    offset: int,
    corpus_digest: IncrementalDigest,
) -> tuple[int, str]:
    size = source.stat().st_size
    if size == 0:
        return 0, hashlib.sha3_256().hexdigest()
    with (
        source.open("rb") as stream,
        mmap.mmap(stream.fileno(), length=0, access=mmap.ACCESS_READ) as source_map,
    ):
        destination[offset : offset + size] = source_map
        corpus_digest.update(source_map)
        body_sha3 = hashlib.sha3_256(source_map).hexdigest()
    return size, body_sha3


def assemble(catalog_root: Path, output_root: Path, *, seed: int) -> dict[str, object]:
    sources = load_harvested_sources(output_root / "harvest.jsonl")
    if not sources:
        raise ValueError("harvest ledger is empty")
    by_key = {source.document_key: source for source in sources}
    if len(by_key) != len(sources):
        raise ValueError("harvest ledger contains duplicate document keys")
    disjoint_set = DisjointSet(tuple(by_key))
    overlap_edge_count = 0
    with (
        _native_overlap_snapshot(output_root / OVERLAP_DATABASE_NAME) as snapshot,
        ContentOverlapIndex(snapshot) as overlap,
    ):
        if overlap.document_count() != len(sources):
            raise ValueError(
                "overlap index and harvest ledger differ; run the index stage first"
            )
        for edge in overlap.overlap_edges():
            disjoint_set.union(edge.left_document_key, edge.right_document_key)
            overlap_edge_count += 1

    canonical_by_body: dict[str, HarvestedSource] = {}
    for source in sorted(sources, key=lambda item: (item.ebook_id, item.git_path)):
        canonical_by_body.setdefault(source.body_sha3_256, source)
    documents = sorted(
        canonical_by_body.values(), key=lambda item: (item.ebook_id, item.git_path)
    )
    components = disjoint_set.components()
    component_for = {
        key: component for component, members in components.items() for key in members
    }

    books, _, catalog_digest, collision_count = selected_books_and_repositories(
        catalog_root
    )
    harvested_ebook_ids = {source.ebook_id for source in sources}
    missing_ebook_ids = sorted(
        book.ebook_id for book in books if book.ebook_id not in harvested_ebook_ids
    )
    failure_ids: set[int] = set()
    failures_path = output_root / "failures.jsonl"
    if failures_path.exists():
        for line in failures_path.read_text(encoding="utf-8").splitlines():
            if line:
                failure_ids.add(_required_integer(_json_object(line), "ebook_id"))
    unresolved_failure_ids = sorted(failure_ids.intersection(missing_ebook_ids))

    corpus_path = output_root / f"{ASSEMBLY_STEM}.bin"
    spans_path = output_root / f"{ASSEMBLY_STEM}_spans.tsv"
    manifest_path = output_root / f"{ASSEMBLY_STEM}_manifest.json"
    missing_path = output_root / f"{ASSEMBLY_STEM}_missing_ids.json"
    corpus_temporary = corpus_path.with_suffix(".bin.tmp")
    spans_temporary = spans_path.with_suffix(".tsv.tmp")
    corpus_digest = hashlib.sha3_256()
    offset = 0
    corpus_bytes = sum(source.body_bytes for source in documents) + len(documents) - 1
    split_counts = {"train": 0, "val": 0, "test": 0}
    with (
        corpus_temporary.open("w+b") as corpus_file,
        spans_temporary.open("w", encoding="utf-8", newline="") as spans,
    ):
        corpus_file.truncate(corpus_bytes)
        spans.write(
            "# split\tstart\tend\tdocument_id\toverlap_component\t"
            "ebook_id\tbody_sha3_256\n"
        )
        with mmap.mmap(
            corpus_file.fileno(), corpus_bytes, access=mmap.ACCESS_WRITE
        ) as corpus:
            for source in documents:
                if offset:
                    corpus[offset] = ord("\n")
                    corpus_digest.update(b"\n")
                    offset += 1
                start = offset
                body_path = output_root / source.body_path
                copied, body_sha3 = _copy_body_mapped(
                    body_path, corpus, offset, corpus_digest
                )
                if copied != source.body_bytes:
                    raise ValueError(f"body length mismatch for {source.document_key}")
                if body_sha3 != source.body_sha3_256:
                    raise ValueError(f"body digest mismatch for {source.document_key}")
                offset += copied
                component = component_for[source.document_key]
                split = _split_for_component(component, seed)
                split_counts[split] += 1
                spans.write(
                    f"{split}\t{start}\t{offset}\t{source.document_key}\t"
                    f"{component}\t{source.ebook_id}\t{source.body_sha3_256}\n"
                )
            corpus.flush()
    if offset != corpus_bytes:
        raise AssertionError("assembled corpus length differs from pre-sized mapping")
    os.replace(corpus_temporary, corpus_path)
    os.replace(spans_temporary, spans_path)
    missing_payload: dict[str, object] = {
        "schema": "gitenberg_english_missing_ids.v1",
        "eligible_books": len(books),
        "harvested_books": len(harvested_ebook_ids),
        "missing_ebook_ids": missing_ebook_ids,
        "unresolved_failure_ids": unresolved_failure_ids,
    }
    write_atomic(
        missing_path,
        (json.dumps(missing_payload, indent=2, sort_keys=True) + "\n").encode(),
    )
    manifest: dict[str, object] = {
        "schema": "gitenberg_english_snapshot_training_corpus.v1",
        "seed": seed,
        "snapshot_status": "complete" if not missing_ebook_ids else "partial",
        "catalog_sha256": catalog_digest,
        "eligible_books": len(books),
        "ambiguous_repository_ids_excluded": collision_count,
        "harvest_records": len(sources),
        "harvest_completion_fraction": len(harvested_ebook_ids) / len(books),
        "missing_ebook_ids": len(missing_ebook_ids),
        "unresolved_failure_ids": len(unresolved_failure_ids),
        "missing_ids_file": missing_path.name,
        "missing_ids_sha3_256": hashlib.sha3_256(missing_path.read_bytes()).hexdigest(),
        "harvest_ledger_sha3_256": hashlib.sha3_256(
            (output_root / "harvest.jsonl").read_bytes()
        ).hexdigest(),
        "exact_duplicate_records_removed": len(sources) - len(documents),
        "documents": len(documents),
        "bytes": offset,
        "overlap_edges": overlap_edge_count,
        "overlap_components": len(components),
        "split_counts": split_counts,
        "corpus_file": corpus_path.name,
        "corpus_sha3_256": corpus_digest.hexdigest(),
        "spans_file": spans_path.name,
        "spans_sha3_256": hashlib.sha3_256(spans_path.read_bytes()).hexdigest(),
    }
    write_atomic(
        manifest_path,
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode(),
    )
    write_atomic(
        output_root / "harvest_state.json",
        (
            json.dumps(
                {
                    "schema": "gitenberg_english_frozen_harvest.v1",
                    "status": "frozen_for_snapshot_v1",
                    "catalog_sha256": catalog_digest,
                    "eligible_books": len(books),
                    "harvested_books": len(harvested_ebook_ids),
                    "missing_ebook_ids": len(missing_ebook_ids),
                    "unresolved_failure_ids": len(unresolved_failure_ids),
                    "ambiguous_repository_ids_excluded": collision_count,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        ).encode(),
    )
    return manifest


def _default_roots() -> tuple[Path, Path]:
    repository_root = Path(__file__).resolve().parents[3]
    return (
        repository_root / "data" / "gitenberg_shelves",
        repository_root / "data" / "gitenberg_full",
    )


def main() -> None:
    default_catalog_root, default_output_root = _default_roots()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog-root", type=Path, default=default_catalog_root)
    parser.add_argument("--output-root", type=Path, default=default_output_root)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("census")
    harvest_parser = commands.add_parser("harvest")
    harvest_parser.add_argument("--workers", type=int, default=16)
    harvest_parser.add_argument("--limit", type=int)
    commands.add_parser("index")
    repair_parser = commands.add_parser("repair")
    repair_parser.add_argument("--ebook-id", type=int, required=True)
    assemble_parser = commands.add_parser("assemble")
    assemble_parser.add_argument("--seed", type=int, default=1_847_293_651)
    arguments = parser.parse_args()
    catalog_root = Path(arguments.catalog_root)
    output_root = Path(arguments.output_root)
    if arguments.command == "census":
        result = corpus_census(catalog_root)
    elif arguments.command == "harvest":
        result = harvest(
            catalog_root,
            output_root,
            workers=int(arguments.workers),
            limit=None if arguments.limit is None else int(arguments.limit),
        )
    elif arguments.command == "index":
        result = index_existing(output_root)
    elif arguments.command == "repair":
        result = repair_harvested_source(
            catalog_root, output_root, ebook_id=int(arguments.ebook_id)
        )
    elif arguments.command == "assemble":
        result = assemble(catalog_root, output_root, seed=int(arguments.seed))
    else:
        raise AssertionError(arguments.command)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
