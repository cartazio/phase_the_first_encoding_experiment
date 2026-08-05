#!/usr/bin/env python3
"""Build a provenance-bound 27-writing phase prose corpus.

The seven v1 document bodies are imported byte-for-byte.  Twenty additional
public-domain writings come from official Project Gutenberg UTF-8 endpoints.
Every downloaded payload is hash-bound in the source ledger.

Author: Carter Schonwald
Provenance: renamed from ``scripts/build_expanded_phase_corpus---draft-v1.py``
at Git commit ``1f7695ff74704c3c9c009e92f13f944050e7c383``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class GutenbergSource:
    ebook_id: int
    expected_title_word: str
    tags: tuple[str, ...]

    @property
    def url(self) -> str:
        return f"https://www.gutenberg.org/cache/epub/{self.ebook_id}/pg{self.ebook_id}.txt"


ADDITIONAL_SOURCES = (
    GutenbergSource(84, "Frankenstein", ("science-fiction", "gothic")),
    GutenbergSource(159, "Moreau", ("science-fiction",)),
    GutenbergSource(5230, "Invisible", ("science-fiction",)),
    GutenbergSource(83, "Moon", ("science-fiction", "adventure")),
    GutenbergSource(68, "Mars", ("science-fantasy",)),
    GutenbergSource(72, "Mars", ("science-fantasy",)),
    GutenbergSource(1268, "Island", ("science-fiction", "adventure")),
    GutenbergSource(139, "World", ("science-fiction", "adventure")),
    GutenbergSource(103, "World", ("science-fiction", "adventure")),
    GutenbergSource(18857, "Earth", ("science-fiction", "adventure")),
    GutenbergSource(624, "Looking", ("utopian", "science-fiction")),
    GutenbergSource(1906, "Erewhon", ("utopian", "satire")),
    GutenbergSource(2130, "Utopia", ("utopian", "philosophy")),
    GutenbergSource(86, "Yankee", ("time-travel", "satire")),
    GutenbergSource(20869, "Skylark", ("science-fiction", "space-opera")),
    GutenbergSource(20782, "Triplanetary", ("science-fiction", "space-opera")),
    GutenbergSource(20857, "Spacehounds", ("science-fiction", "space-opera")),
    GutenbergSource(11696, "Gods", ("science-fiction",)),
    GutenbergSource(52501, "Moon", ("science-fiction",)),
    GutenbergSource(18247, "Last", ("science-fiction", "apocalyptic")),
)

START_MARKER = re.compile(
    r"^\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*\s*$",
    re.IGNORECASE | re.MULTILINE,
)
END_MARKER = re.compile(
    r"^\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha3_prefix(data: bytes) -> str:
    return hashlib.sha3_256(data).hexdigest()[:12]


def download(source: GutenbergSource, attempts: int = 3) -> bytes:
    request = urllib.request.Request(
        source.url,
        headers={
            "User-Agent": "phase-token-corpus-builder/1.0 (research corpus provenance)"
        },
    )
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = response.read()
            if len(payload) < 20_000:
                raise ValueError(
                    f"ebook {source.ebook_id} payload is implausibly short: {len(payload)}"
                )
            return payload
        except (OSError, urllib.error.URLError) as error:
            if attempt == attempts:
                raise RuntimeError(f"failed to download {source.url}") from error
            time.sleep(attempt)
    raise AssertionError("unreachable")


def decode_and_strip(source: GutenbergSource, payload: bytes) -> tuple[str, str, bytes]:
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"ebook {source.ebook_id} is not UTF-8") from error
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    start = START_MARKER.search(text)
    end = END_MARKER.search(text, start.end() if start else 0)
    if start is None or end is None or end.start() <= start.end():
        raise ValueError(
            f"ebook {source.ebook_id} lacks unambiguous Gutenberg body markers"
        )
    header = text[: start.start()]
    title_match = re.search(
        r"^Title:\s*(.+?)\s*$", header, re.MULTILINE | re.IGNORECASE
    )
    author_match = re.search(
        r"^Author:\s*(.+?)\s*$", header, re.MULTILINE | re.IGNORECASE
    )
    if title_match is None or author_match is None:
        raise ValueError(f"ebook {source.ebook_id} lacks Title/Author metadata")
    title = title_match.group(1).strip()
    author = author_match.group(1).strip()
    if source.expected_title_word.casefold() not in title.casefold():
        raise ValueError(
            f"ebook {source.ebook_id} title {title!r} does not contain expected word "
            f"{source.expected_title_word!r}"
        )
    body = text[start.end() : end.start()].strip().encode("utf-8") + b"\n"
    if len(body) < 20_000:
        raise ValueError(
            f"ebook {source.ebook_id} stripped body is too short: {len(body)}"
        )
    return title, author, body


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def append_document(
    corpus: bytearray,
    ledger: list[dict[str, Any]],
    spans: list[tuple[str, int, int, str]],
    body: bytes,
    record: dict[str, Any],
) -> None:
    envelope_record = {
        "document_id": record["document_id"],
        "source": record["url"],
        "title": record.get("title"),
        "author": record.get("author"),
    }
    envelope = (
        "\n<<<PHASE_DOCUMENT_V2>>>\n"
        + json.dumps(envelope_record, ensure_ascii=False, sort_keys=True)
        + "\n<<<BODY>>>\n"
    ).encode("utf-8")
    envelope_start = len(corpus)
    corpus.extend(envelope)
    body_start = len(corpus)
    corpus.extend(body)
    body_end = len(corpus)
    written = dict(record)
    written.update(
        {
            "start": envelope_start,
            "body_start": body_start,
            "body_end": body_end,
            "end": body_end,
            "written_sha256": sha256(body),
        }
    )
    ledger.append(written)
    spans.append(
        (str(record["corpus_split"]), body_start, body_end, str(record["document_id"]))
    )


def write_atomic(path: Path, data: bytes) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def build(root: Path) -> dict[str, str]:
    data = root / "data"
    old_corpus_path = data / "phase_prose_corpus_v1_20260804T134524NYC_c0a840af0ebb.txt"
    old_ledger_path = (
        data / "phase_prose_sources_v1_20260804T134524NYC_c0c054c2b001.jsonl"
    )
    old_corpus = old_corpus_path.read_bytes()
    old_ledger = read_jsonl(old_ledger_path)

    corpus = bytearray()
    ledger: list[dict[str, Any]] = []
    spans: list[tuple[str, int, int, str]] = []
    for old_record in old_ledger:
        body = old_corpus[int(old_record["body_start"]) : int(old_record["body_end"])]
        record = dict(old_record)
        record["imported_from"] = old_corpus_path.name
        append_document(corpus, ledger, spans, body, record)

    retrieved_at = datetime.now(tz=ZoneInfo("America/New_York")).isoformat()
    for source in ADDITIONAL_SOURCES:
        payload = download(source)
        title, author, body = decode_and_strip(source, payload)
        payload_digest = sha256(payload)
        identity = hashlib.sha256(
            f"{source.url}\0{payload_digest}".encode()
        ).hexdigest()
        record = {
            "kind": "https",
            "url": source.url,
            "gutenberg_id": source.ebook_id,
            "title": title,
            "author": author,
            "retrieved_at": retrieved_at,
            "payload_sha256": payload_digest,
            "document_id": identity,
            "corpus_split": "train",
            "tags": list(source.tags),
        }
        append_document(corpus, ledger, spans, body, record)

    training_documents = sum(record["corpus_split"] == "train" for record in ledger)
    if training_documents < 20:
        raise AssertionError(
            f"expanded corpus has only {training_documents} training writings"
        )

    ledger_bytes = b"".join(
        (json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        for record in ledger
    )
    span_lines = ["# phase-corpus-spans-v2 split\tbody_start\tbody_end\tdocument_id\n"]
    span_lines.extend(
        f"{split}\t{start}\t{end}\t{document_id}\n"
        for split, start, end, document_id in spans
    )
    spans_bytes = "".join(span_lines).encode("utf-8")
    corpus_bytes = bytes(corpus)
    timestamp = datetime.now(tz=ZoneInfo("America/New_York")).strftime(
        "%Y%m%dT%H%M%SNYC"
    )

    outputs = {
        "corpus": data
        / f"phase_prose_corpus_v2_{timestamp}_{sha3_prefix(corpus_bytes)}.txt",
        "sources": data
        / f"phase_prose_sources_v2_{timestamp}_{sha3_prefix(ledger_bytes)}.jsonl",
        "spans": data
        / f"phase_prose_spans_v2_{timestamp}_{sha3_prefix(spans_bytes)}.tsv",
    }
    write_atomic(outputs["corpus"], corpus_bytes)
    write_atomic(outputs["sources"], ledger_bytes)
    write_atomic(outputs["spans"], spans_bytes)
    return {name: str(path) for name, path in outputs.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[3]
    )
    args = parser.parse_args()
    print(json.dumps(build(args.root), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
