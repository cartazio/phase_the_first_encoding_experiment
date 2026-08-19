"""Measure grapheme-aware class-run packetization on a UTF-8 byte corpus.

The model-side transducer decodes only to locate extended grapheme clusters,
merges adjacent clusters with the same four-way class, and emits the original
byte spans. This script reports packetization economics for candidate packet
capacities without changing the corpus representation.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from phase_the_first.tokenization import classify_utf8_class_runs

RUN_KIND_NAMES = ("alphanumeric", "whitespace", "symbolic", "other")


def maximal_runs(data: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    runs = classify_utf8_class_runs(data)
    return runs.run_starts, runs.run_ends, runs.run_kinds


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
    parser.add_argument(
        "--capacities", type=int, nargs="+", default=[2, 4, 6, 8, 12, 16]
    )
    arguments = parser.parse_args()

    corpus = Path(arguments.corpus).read_bytes()
    data = np.frombuffer(corpus, dtype=np.uint8)
    starts, ends, kinds = maximal_runs(corpus)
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
                "bytes_in_256_packets": round(256 * data.size / total_packets),
                "phase_lanes_for_bytes": 8 * capacity,
            }
        )
    report["packetization"] = packet_rows

    alnum = kinds == 0
    vocabulary = Counter(
        data[start:end].tobytes() for start, end in zip(starts[alnum], ends[alnum])
    )
    top = vocabulary.most_common(10)
    coverage = np.cumsum(sorted(vocabulary.values(), reverse=True)) / sum(
        vocabulary.values()
    )
    report["alphanumeric_vocabulary"] = {
        "distinct_runs": len(vocabulary),
        "occurrences": int(sum(vocabulary.values())),
        "top10": [
            {"run": item.decode("utf-8", errors="strict"), "count": count}
            for item, count in top
        ],
        "types_for_50pct_coverage": int(np.searchsorted(coverage, 0.5) + 1),
        "types_for_90pct_coverage": int(np.searchsorted(coverage, 0.9) + 1),
    }

    Path(arguments.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
