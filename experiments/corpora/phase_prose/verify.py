#!/usr/bin/env python3
"""Verify content addressing and structural integrity of phase corpus v2.

Author: Carter Schonwald
Provenance: renamed from ``scripts/verify_expanded_phase_corpus---draft-v1.py``
at Git commit ``1f7695ff74704c3c9c009e92f13f944050e7c383``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

HASH_SUFFIX = re.compile(r"_([0-9a-f]{12})\.[^.]+$")


def verify_filename_hash(path: Path) -> None:
    match = HASH_SUFFIX.search(path.name)
    if match is None:
        raise AssertionError(f"{path.name} lacks a 12-digit hash suffix")
    actual = hashlib.sha3_256(path.read_bytes()).hexdigest()[:12]
    if actual != match.group(1):
        raise AssertionError(f"{path.name}: filename hash {match.group(1)} != {actual}")


def read_ledger(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def read_spans(path: Path) -> list[tuple[str, int, int, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = csv.reader(
            (line for line in handle if not line.startswith("#")), delimiter="\t"
        )
        return [(row[0], int(row[1]), int(row[2]), row[3]) for row in rows]


def verify(corpus_path: Path, ledger_path: Path, spans_path: Path) -> dict[str, object]:
    for path in (corpus_path, ledger_path, spans_path):
        verify_filename_hash(path)
    corpus = corpus_path.read_bytes()
    ledger = read_ledger(ledger_path)
    spans = read_spans(spans_path)
    if len(ledger) != 27 or len(spans) != 27:
        raise AssertionError(
            f"expected 27 writings, got ledger={len(ledger)} spans={len(spans)}"
        )
    counts = Counter(str(record["corpus_split"]) for record in ledger)
    if counts != Counter({"train": 25, "test": 1, "val": 1}):
        raise AssertionError(f"unexpected split counts: {counts}")
    document_ids = [str(record["document_id"]) for record in ledger]
    if len(set(document_ids)) != len(document_ids):
        raise AssertionError("document IDs are not unique")
    if sum(record["kind"] == "https" for record in ledger) != 20:
        raise AssertionError("expected exactly 20 new HTTPS sources")

    previous_end = 0
    ledger_by_id = {str(record["document_id"]): record for record in ledger}
    for split, start, end, document_id in spans:
        if not 0 <= previous_end <= start < end <= len(corpus):
            raise AssertionError(f"invalid or overlapping span for {document_id}")
        previous_end = end
        record = ledger_by_id[document_id]
        if (split, start, end) != (
            str(record["corpus_split"]),
            int(record["body_start"]),
            int(record["body_end"]),
        ):
            raise AssertionError(f"ledger/span mismatch for {document_id}")
        body = corpus[start:end]
        if hashlib.sha256(body).hexdigest() != record["written_sha256"]:
            raise AssertionError(f"body hash mismatch for {document_id}")

    return {
        "bytes": len(corpus),
        "documents": len(ledger),
        "split_counts": dict(sorted(counts.items())),
        "new_https_sources": sum(record["kind"] == "https" for record in ledger),
        "titles": [
            record.get("title") for record in ledger if record["kind"] == "https"
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("spans", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            verify(args.corpus, args.ledger, args.spans), indent=2, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
