# pyright: strict

"""Audit H-step provenance transition support without materializing test text.

This is an independent byte-level parser oracle for the nested paragraph,
line-within-paragraph, and byte-within-line state used by the v12 runner.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, cast
from zoneinfo import ZoneInfo

AUTHOR = "Carter Schonwald"
ANALYZER_VERSION = 1
DEFAULT_HORIZON = 8
EXPECTED_CORPUS_SHA3_256 = (
    "c0a840af0ebb889b79be01cba8319bedb88318312a0ee248dc4ae4fb5346943e"
)
EXPECTED_LEDGER_SHA3_256 = (
    "c0c054c2b0018aab7ba6090fe8c8d2c4a802b0b2f983fcaabd6aa87c3454ed11"
)

type MaterializedSplit = Literal["train", "val"]
type TransitionKind = Literal[
    "no_boundary_continuation",
    "line_boundary",
    "paragraph_boundary",
]

MATERIALIZED_SPLITS: tuple[MaterializedSplit, ...] = ("train", "val")
TRANSITION_KINDS: tuple[TransitionKind, ...] = (
    "no_boundary_continuation",
    "line_boundary",
    "paragraph_boundary",
)


def require_mapping(value: object, context: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{context} must be an object")
    mapping = cast(dict[object, object], value)
    if any(not isinstance(key, str) for key in mapping):
        raise TypeError(f"{context} keys must be strings")
    return cast(dict[str, object], mapping)


def require_key(mapping: Mapping[str, object], key: str, context: str) -> object:
    if key not in mapping:
        raise KeyError(f"{context} is missing {key!r}")
    return mapping[key]


def require_string(value: object, context: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{context} must be a string")
    return value


def require_int(value: object, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{context} must be an integer")
    return value


def require_sha256(value: object, context: str) -> str:
    digest = require_string(value, context)
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError(f"{context} must be a lowercase SHA-256 digest")
    return digest


def sha3_bytes(data: bytes) -> str:
    return hashlib.sha3_256(data).hexdigest()


@dataclass(frozen=True, slots=True)
class ProvenancePoint:
    paragraph: int
    line_within_paragraph: int
    byte_within_line: int
    global_line: int


def provenance_path(body: bytes) -> tuple[ProvenancePoint, ...]:
    if not body:
        raise ValueError("document body must be nonempty")
    paragraph = -1
    global_line = -1
    paragraph_line_origin = 0
    byte_within_line = -1
    path: list[ProvenancePoint] = []
    for index, _token in enumerate(body):
        line_start = index == 0 or body[index - 1] == 10
        paragraph_start = index == 0 or (
            line_start and index >= 2 and body[index - 2] == 10
        )
        if line_start:
            global_line += 1
            byte_within_line = 0
        else:
            byte_within_line += 1
        if paragraph_start:
            paragraph += 1
            paragraph_line_origin = global_line
        line_within_paragraph = global_line - paragraph_line_origin
        if paragraph < 0 or line_within_paragraph < 0 or byte_within_line < 0:
            raise AssertionError("provenance parser produced a negative coordinate")
        path.append(
            ProvenancePoint(
                paragraph,
                line_within_paragraph,
                byte_within_line,
                global_line,
            )
        )
    return tuple(path)


def transition_kind(
    source: ProvenancePoint,
    target: ProvenancePoint,
    horizon: int,
) -> TransitionKind:
    if target.paragraph != source.paragraph:
        return "paragraph_boundary"
    if target.line_within_paragraph != source.line_within_paragraph:
        return "line_boundary"
    if target.byte_within_line != source.byte_within_line + horizon:
        raise AssertionError("same-line H-step transition is not a byte translation")
    return "no_boundary_continuation"


@dataclass(slots=True)
class TransitionAudit:
    comparisons: int
    kind_counts: Counter[str]
    paragraph_crossings: Counter[int]
    global_line_crossings: Counter[int]
    same_paragraph_line_deltas: Counter[int]
    paragraph_boundary_target_lines: Counter[int]
    boundary_target_bytes: Counter[int]
    line_boundary_target_bytes: Counter[int]
    paragraph_boundary_target_bytes: Counter[int]
    maximum_source_byte: int
    maximum_target_byte: int

    @classmethod
    def empty(cls) -> TransitionAudit:
        return cls(
            0,
            Counter(),
            Counter(),
            Counter(),
            Counter(),
            Counter(),
            Counter(),
            Counter(),
            Counter(),
            0,
            0,
        )

    def observe(
        self,
        source: ProvenancePoint,
        target: ProvenancePoint,
        horizon: int,
    ) -> None:
        kind = transition_kind(source, target, horizon)
        paragraph_crossings = target.paragraph - source.paragraph
        global_line_crossings = target.global_line - source.global_line
        if paragraph_crossings < 0 or global_line_crossings < 0:
            raise AssertionError("source provenance moved backward")
        self.comparisons += 1
        self.kind_counts[kind] += 1
        self.paragraph_crossings[paragraph_crossings] += 1
        self.global_line_crossings[global_line_crossings] += 1
        self.maximum_source_byte = max(
            self.maximum_source_byte, source.byte_within_line
        )
        self.maximum_target_byte = max(
            self.maximum_target_byte, target.byte_within_line
        )
        if kind == "line_boundary":
            line_delta = (
                target.line_within_paragraph - source.line_within_paragraph
            )
            if line_delta <= 0:
                raise AssertionError("same-paragraph line boundary did not advance")
            self.same_paragraph_line_deltas[line_delta] += 1
            self.boundary_target_bytes[target.byte_within_line] += 1
            self.line_boundary_target_bytes[target.byte_within_line] += 1
        elif kind == "paragraph_boundary":
            if paragraph_crossings <= 0:
                raise AssertionError("paragraph boundary did not advance")
            self.paragraph_boundary_target_lines[
                target.line_within_paragraph
            ] += 1
            self.boundary_target_bytes[target.byte_within_line] += 1
            self.paragraph_boundary_target_bytes[target.byte_within_line] += 1

    def merge(self, other: TransitionAudit) -> None:
        self.comparisons += other.comparisons
        self.kind_counts.update(other.kind_counts)
        self.paragraph_crossings.update(other.paragraph_crossings)
        self.global_line_crossings.update(other.global_line_crossings)
        self.same_paragraph_line_deltas.update(other.same_paragraph_line_deltas)
        self.paragraph_boundary_target_lines.update(
            other.paragraph_boundary_target_lines
        )
        self.boundary_target_bytes.update(other.boundary_target_bytes)
        self.line_boundary_target_bytes.update(other.line_boundary_target_bytes)
        self.paragraph_boundary_target_bytes.update(
            other.paragraph_boundary_target_bytes
        )
        self.maximum_source_byte = max(
            self.maximum_source_byte, other.maximum_source_byte
        )
        self.maximum_target_byte = max(
            self.maximum_target_byte, other.maximum_target_byte
        )

    @staticmethod
    def counter_payload(counter: Counter[int] | Counter[str]) -> dict[str, int]:
        return {
            str(key): count
            for key, count in sorted(counter.items(), key=lambda item: str(item[0]))
        }

    def payload(self) -> dict[str, object]:
        if self.comparisons <= 0:
            raise ValueError("transition audit has no comparisons")
        kind_counts = {
            kind: self.kind_counts[kind] for kind in TRANSITION_KINDS
        }
        if sum(kind_counts.values()) != self.comparisons:
            raise AssertionError("transition kinds do not partition comparisons")
        return {
            "comparisons": self.comparisons,
            "kind_counts": kind_counts,
            "kind_rates": {
                kind: kind_counts[kind] / self.comparisons
                for kind in TRANSITION_KINDS
            },
            "paragraph_crossings": self.counter_payload(
                self.paragraph_crossings
            ),
            "global_line_crossings": self.counter_payload(
                self.global_line_crossings
            ),
            "same_paragraph_line_deltas": self.counter_payload(
                self.same_paragraph_line_deltas
            ),
            "paragraph_boundary_target_lines": self.counter_payload(
                self.paragraph_boundary_target_lines
            ),
            "boundary_target_bytes": self.counter_payload(
                self.boundary_target_bytes
            ),
            "line_boundary_target_bytes": self.counter_payload(
                self.line_boundary_target_bytes
            ),
            "paragraph_boundary_target_bytes": self.counter_payload(
                self.paragraph_boundary_target_bytes
            ),
            "maximum_paragraph_crossings": max(self.paragraph_crossings),
            "maximum_global_line_crossings": max(self.global_line_crossings),
            "maximum_same_paragraph_line_delta": (
                max(self.same_paragraph_line_deltas)
                if self.same_paragraph_line_deltas
                else 0
            ),
            "maximum_paragraph_boundary_target_line": (
                max(self.paragraph_boundary_target_lines)
                if self.paragraph_boundary_target_lines
                else 0
            ),
            "maximum_boundary_target_byte": (
                max(self.boundary_target_bytes)
                if self.boundary_target_bytes
                else 0
            ),
            "maximum_source_byte": self.maximum_source_byte,
            "maximum_target_byte": self.maximum_target_byte,
        }


def audit_document(body: bytes, horizon: int) -> TransitionAudit:
    path = provenance_path(body)
    if len(path) <= horizon:
        raise ValueError("document is shorter than the forecast horizon")
    audit = TransitionAudit.empty()
    for index in range(len(path) - horizon):
        audit.observe(path[index], path[index + horizon], horizon)
    return audit


def stamped_json(out_dir: Path, payload: Mapping[str, object]) -> Path:
    data = (
        json.dumps({"author": AUTHOR, **payload}, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    digest = hashlib.sha3_256(data).hexdigest()[:12]
    stamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%MNYC")
    filename = (
        f"h8_provenance_transition_support_v{ANALYZER_VERSION}_"
        f"{stamp}_{digest}.json"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / filename
    draft = out_dir / f".{filename}.draft"
    if final.exists() or draft.exists():
        raise FileExistsError(final)
    draft.write_bytes(data)
    _ = draft.replace(final)
    return final


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path(
            "data/phase_prose_corpus_v1_20260804T134524NYC_c0a840af0ebb.txt"
        ),
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=Path(
            "data/phase_prose_sources_v1_20260804T134524NYC_c0c054c2b001.jsonl"
        ),
    )
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/phase_token_transformer"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    corpus_path = cast(Path, args.corpus)
    ledger_path = cast(Path, args.ledger)
    horizon = cast(int, args.horizon)
    out_dir = cast(Path, args.out_dir)
    if horizon <= 0:
        raise ValueError("forecast horizon must be positive")
    corpus = corpus_path.read_bytes()
    ledger = ledger_path.read_bytes()
    corpus_sha3 = sha3_bytes(corpus)
    ledger_sha3 = sha3_bytes(ledger)
    if corpus_sha3 != EXPECTED_CORPUS_SHA3_256:
        raise ValueError("corpus SHA3-256 changed")
    if ledger_sha3 != EXPECTED_LEDGER_SHA3_256:
        raise ValueError("ledger SHA3-256 changed")
    records = tuple(
        require_mapping(json.loads(line), f"ledger[{index}]")
        for index, line in enumerate(ledger.decode("utf-8").splitlines())
    )
    split_audits: dict[MaterializedSplit, TransitionAudit] = {
        split: TransitionAudit.empty() for split in MATERIALIZED_SPLITS
    }
    document_payloads: list[dict[str, object]] = []
    sealed_test_documents = 0
    for index, record in enumerate(records):
        context = f"ledger[{index}]"
        split = require_string(
            require_key(record, "corpus_split", context),
            f"{context}.corpus_split",
        )
        if split == "test":
            sealed_test_documents += 1
            continue
        if split not in MATERIALIZED_SPLITS:
            raise ValueError(f"{context} has unknown split {split!r}")
        materialized_split = split
        body_start = require_int(
            require_key(record, "body_start", context),
            f"{context}.body_start",
        )
        body_end = require_int(
            require_key(record, "body_end", context),
            f"{context}.body_end",
        )
        if not 0 <= body_start < body_end <= len(corpus):
            raise ValueError(f"{context} has an invalid body span")
        body = corpus[body_start:body_end]
        expected_payload_sha256 = require_sha256(
            require_key(record, "payload_sha256", context),
            f"{context}.payload_sha256",
        )
        actual_payload_sha256 = hashlib.sha256(body).hexdigest()
        if actual_payload_sha256 != expected_payload_sha256:
            raise ValueError(f"{context} payload SHA-256 mismatch")
        audit = audit_document(body, horizon)
        split_audits[materialized_split].merge(audit)
        document_payloads.append(
            {
                "document_id": require_string(
                    require_key(record, "document_id", context),
                    f"{context}.document_id",
                ),
                "split": materialized_split,
                "body_bytes": len(body),
                "payload_sha256": actual_payload_sha256,
                "transition_audit": audit.payload(),
            }
        )
    if sealed_test_documents <= 0:
        raise ValueError("ledger has no sealed test document")
    combined = TransitionAudit.empty()
    for audit in split_audits.values():
        combined.merge(audit)
    source_path = Path(__file__)
    output = stamped_json(
        out_dir,
        {
            "analyzer_version": ANALYZER_VERSION,
            "analyzer_source": {
                "path": str(source_path),
                "sha3_256": sha3_bytes(source_path.read_bytes()),
            },
            "horizon": horizon,
            "corpus": {
                "path": str(corpus_path),
                "sha3_256": corpus_sha3,
            },
            "ledger": {
                "path": str(ledger_path),
                "sha3_256": ledger_sha3,
            },
            "test_policy": {
                "materialized_test_documents": 0,
                "sealed_test_ledger_records": sealed_test_documents,
                "note": (
                    "The combined corpus file is read for its binding, but no test "
                    "body span is sliced, parsed, or summarized."
                ),
            },
            "documents": tuple(document_payloads),
            "splits": {
                split: split_audits[split].payload()
                for split in MATERIALIZED_SPLITS
            },
            "train_validation_combined": combined.payload(),
            "rate_sum_error": abs(
                sum(
                    count / combined.comparisons
                    for count in combined.kind_counts.values()
                )
                - 1.0
            ),
            "finite_rate_law": all(
                math.isfinite(count / combined.comparisons)
                for count in combined.kind_counts.values()
            ),
        },
    )
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
