"""Deterministic training-corpus assembly from harvested document ledgers.

Author: Carter Schonwald
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HarvestedDocument:
    shelf: str
    ebook_id: int
    body: bytes
    source_sha256: str


def _read_harvest(corpus_path: Path, spans_path: Path, shelf: str) -> list[HarvestedDocument]:
    corpus = corpus_path.read_bytes()
    documents: list[HarvestedDocument] = []
    with spans_path.open("r", encoding="utf-8", newline="") as handle:
        rows = csv.reader(
            (line for line in handle if not line.startswith("#")), delimiter="\t"
        )
        for row in rows:
            start, end, ebook_id = int(row[0]), int(row[1]), int(row[2])
            body = corpus[start:end]
            source_sha256 = row[4]
            if hashlib.sha256(body).hexdigest() != source_sha256:
                raise ValueError(f"source digest mismatch for ebook {ebook_id}")
            documents.append(
                HarvestedDocument(shelf, ebook_id, body, source_sha256)
            )
    return documents


def _stratified_splits(
    documents: list[HarvestedDocument], seed: int
) -> dict[int, str]:
    representatives: dict[int, HarvestedDocument] = {}
    for document in documents:
        representatives.setdefault(document.ebook_id, document)
    by_shelf: dict[str, list[HarvestedDocument]] = {}
    for document in representatives.values():
        by_shelf.setdefault(document.shelf, []).append(document)

    assignments: dict[int, str] = {}
    for shelf, members in sorted(by_shelf.items()):
        ranked = sorted(
            members,
            key=lambda document: hashlib.sha3_256(
                f"{seed}:{shelf}:{document.ebook_id}".encode()
            ).digest(),
        )
        holdout = max(2, round(0.05 * len(ranked)))
        if 2 * holdout >= len(ranked):
            raise ValueError(f"shelf {shelf!r} is too small for stratified splits")
        for index, document in enumerate(ranked):
            if index < holdout:
                split = "val"
            elif index < 2 * holdout:
                split = "test"
            else:
                split = "train"
            assignments[document.ebook_id] = split
    return assignments


def assemble_math_science_fiction(
    harvested_root: Path,
    output_root: Path,
    *,
    seed: int,
) -> tuple[Path, Path, Path]:
    """Deduplicate, stratify by shelf, and emit the runner's span schema."""
    sources = (
        (
            "Mathematics",
            harvested_root / "gitenberg_mathematics.bin",
            harvested_root / "gitenberg_mathematics_spans.tsv",
        ),
        (
            "Science Fiction",
            harvested_root / "gitenberg_science_fiction.bin",
            harvested_root / "gitenberg_science_fiction_spans.tsv",
        ),
    )
    deduplicated: dict[str, HarvestedDocument] = {}
    primary_shelf: dict[int, str] = {}
    duplicate_shelves: dict[int, list[str]] = {}
    for shelf, corpus_path, spans_path in sources:
        for document in _read_harvest(corpus_path, spans_path, shelf):
            chosen_shelf = primary_shelf.setdefault(document.ebook_id, shelf)
            if chosen_shelf != document.shelf:
                document = HarvestedDocument(
                    chosen_shelf,
                    document.ebook_id,
                    document.body,
                    document.source_sha256,
                )
                duplicate_shelves.setdefault(document.ebook_id, [chosen_shelf]).append(
                    shelf
                )
            previous = deduplicated.get(document.source_sha256)
            if previous is None:
                deduplicated[document.source_sha256] = document
                continue
            if previous.body != document.body:
                raise ValueError(f"SHA-256 collision for ebook {document.ebook_id}")

    documents = sorted(
        deduplicated.values(), key=lambda document: (document.shelf, document.ebook_id)
    )
    assignments = _stratified_splits(documents, seed)
    output_root.mkdir(parents=True, exist_ok=True)
    corpus_path = output_root / "gitenberg_math_scifi_v1.bin"
    spans_path = output_root / "gitenberg_math_scifi_v1_spans.tsv"
    manifest_path = output_root / "gitenberg_math_scifi_v1_manifest.json"

    corpus_temporary = corpus_path.with_suffix(".bin.tmp")
    spans_temporary = spans_path.with_suffix(".tsv.tmp")
    offset = 0
    split_counts = {"train": 0, "val": 0, "test": 0}
    with (
        corpus_temporary.open("wb") as corpus,
        spans_temporary.open("w", encoding="utf-8", newline="") as spans,
    ):
        spans.write("# split\tstart\tend\tdocument_id\n")
        for document in documents:
            if offset:
                separator = b"\n\n"
                corpus.write(separator)
                offset += len(separator)
            start = offset
            corpus.write(document.body)
            offset += len(document.body)
            split = assignments[document.ebook_id]
            split_counts[split] += 1
            document_id = (
                f"gitenberg:{document.shelf}:{document.ebook_id}:"
                f"{document.source_sha256[:12]}"
            )
            spans.write(f"{split}\t{start}\t{offset}\t{document_id}\n")

    corpus_temporary.replace(corpus_path)
    spans_temporary.replace(spans_path)
    manifest = {
        "schema": "gitenberg_math_scifi_training_corpus.v1",
        "seed": seed,
        "documents": len(documents),
        "bytes": corpus_path.stat().st_size,
        "split_counts": split_counts,
        "duplicate_shelves": duplicate_shelves,
        "corpus_sha3_256": hashlib.sha3_256(corpus_path.read_bytes()).hexdigest(),
        "spans_sha3_256": hashlib.sha3_256(spans_path.read_bytes()).hexdigest(),
        "sources": [
            {
                "shelf": shelf,
                "corpus": str(corpus),
                "spans": str(spans),
            }
            for shelf, corpus, spans in sources
        ],
    }
    manifest_temporary = manifest_path.with_suffix(".json.tmp")
    manifest_temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest_temporary.replace(manifest_path)
    return corpus_path, spans_path, manifest_path
