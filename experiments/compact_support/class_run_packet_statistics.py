"""Measure class-run packet tokenization on a byte corpus.

Segments the corpus into maximal same-kind byte runs using the repo's exact
rules (semantic_coordinates._classify_cp1252_byte collapsed through
semantic_structure.SemanticRunKind: alphanumeric = letter|number, whitespace,
symbolic = punctuation|symbol, other = control|undefined|other), then reports
the packetization economics for candidate packet capacities k: run-length
distribution per kind, packets per byte, bytes per packet, continuation-packet
fraction, and the emergent vocabulary of distinct packed alphanumeric runs.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

LETTER, NUMBER, WHITESPACE, PUNCTUATION, SYMBOL, CONTROL, OTHER, UNDEFINED = range(8)


def classify_byte(value: int) -> int:
    try:
        character = bytes((value,)).decode("cp1252")
    except UnicodeDecodeError:
        return UNDEFINED
    if character.isspace():
        return WHITESPACE
    if character.isalpha():
        return LETTER
    if character.isnumeric():
        return NUMBER
    family = unicodedata.category(character)[0]
    if family == "P":
        return PUNCTUATION
    if family == "S":
        return SYMBOL
    if family == "C":
        return CONTROL
    return OTHER


RUN_KIND_NAMES = ("alphanumeric", "whitespace", "symbolic", "other")


def run_kind_table() -> np.ndarray:
    classes = np.array([classify_byte(value) for value in range(256)], dtype=np.int64)
    kinds = np.full(256, 3, dtype=np.int64)
    kinds[(classes == LETTER) | (classes == NUMBER)] = 0
    kinds[classes == WHITESPACE] = 1
    kinds[(classes == PUNCTUATION) | (classes == SYMBOL)] = 2
    return kinds


def maximal_runs(data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kinds = run_kind_table()[data]
    boundary = np.flatnonzero(np.diff(kinds)) + 1
    starts = np.concatenate(([0], boundary))
    ends = np.concatenate((boundary, [data.size]))
    return starts, ends, kinds[starts]


def percentiles(lengths: np.ndarray) -> dict[str, float]:
    if lengths.size == 0:
        return {}
    p50, p90, p99 = np.percentile(lengths, [50, 90, 99])
    return {
        "count": int(lengths.size),
        "mean": round(float(lengths.mean()), 3),
        "p50": float(p50),
        "p90": float(p90),
        "p99": float(p99),
        "max": int(lengths.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--capacities", type=int, nargs="+", default=[2, 4, 6, 8, 12, 16])
    arguments = parser.parse_args()

    data = np.frombuffer(Path(arguments.corpus).read_bytes(), dtype=np.uint8)
    starts, ends, kinds = maximal_runs(data)
    lengths = ends - starts

    report: dict[str, object] = {
        "corpus_bytes": int(data.size),
        "maximal_runs": int(lengths.size),
        "bytes_per_run_overall": percentiles(lengths),
        "bytes_per_run_by_kind": {
            RUN_KIND_NAMES[kind]: percentiles(lengths[kinds == kind])
            for kind in range(4)
        },
        "run_share_by_kind": {
            RUN_KIND_NAMES[kind]: round(float((kinds == kind).mean()), 4)
            for kind in range(4)
        },
    }

    packet_rows = []
    for capacity in arguments.capacities:
        packets = np.ceil(lengths / capacity).astype(np.int64)
        total_packets = int(packets.sum())
        packet_rows.append(
            {
                "capacity_k": capacity,
                "total_packets": total_packets,
                "bytes_per_packet": round(float(data.size) / total_packets, 3),
                "continuation_fraction": round(
                    float((packets > 1).sum() / lengths.size), 4
                ),
                "bytes_in_256_packets": int(round(256 * data.size / total_packets)),
                "phase_lanes_for_bytes": 8 * capacity,
            }
        )
    report["packetization"] = packet_rows

    alnum = kinds == 0
    vocabulary = Counter(
        data[start:end].tobytes()
        for start, end in zip(starts[alnum], ends[alnum])
    )
    top = vocabulary.most_common(10)
    coverage = np.cumsum(sorted(vocabulary.values(), reverse=True)) / sum(
        vocabulary.values()
    )
    report["alphanumeric_vocabulary"] = {
        "distinct_runs": len(vocabulary),
        "occurrences": int(sum(vocabulary.values())),
        "top10": [
            {"run": item.decode("cp1252", errors="replace"), "count": count}
            for item, count in top
        ],
        "types_for_50pct_coverage": int(np.searchsorted(coverage, 0.5) + 1),
        "types_for_90pct_coverage": int(np.searchsorted(coverage, 0.9) + 1),
    }

    Path(arguments.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
