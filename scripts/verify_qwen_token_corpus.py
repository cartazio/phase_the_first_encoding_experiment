#!/usr/bin/env python3
"""Verify a prepared Qwen token corpus and selected embedding table.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
import safetensors.torch

from phase_the_first.token_corpus import file_sha3_256


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    return parser.parse_args()


def parsed_manifest(path: Path) -> dict[str, object]:
    value: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("manifest must be a JSON object")
    return cast(dict[str, object], value)


def manifest_path(root: Path, record: dict[str, object], key: str) -> Path:
    value = record.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"manifest field {key!r} must be a path")
    return (root / value).resolve()


def manifest_int(record: dict[str, object], key: str) -> int:
    value = record.get(key)
    if not isinstance(value, int) or value < 1:
        raise ValueError(f"manifest field {key!r} must be positive")
    return value


def rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(
            csv.DictReader((line.removeprefix("# ") for line in stream), delimiter="\t")
        )


def uint32_map(path: Path, count: int) -> npt.NDArray[np.uint32]:
    if path.stat().st_size != count * 4:
        raise ValueError(f"unexpected uint32 file size: {path}")
    return np.memmap(path, mode="r", dtype="<u4", shape=(count,))


def verify_hashes(root: Path, record: dict[str, object]) -> dict[str, str]:
    raw_hashes = record.get("file_sha3_256")
    if not isinstance(raw_hashes, dict):
        raise TypeError("manifest file_sha3_256 must be an object")
    hashes = cast(dict[object, object], raw_hashes)
    verified: dict[str, str] = {}
    for raw_name, raw_expected in hashes.items():
        if not isinstance(raw_name, str) or not isinstance(raw_expected, str):
            raise TypeError("manifest hashes must map strings to strings")
        path = root / raw_name
        observed = file_sha3_256(path)
        if observed != raw_expected:
            raise ValueError(f"hash mismatch for {path}")
        verified[raw_name] = observed
    return verified


def verify_spans(
    source_spans: Path, token_spans: Path, token_count: int
) -> tuple[int, int]:
    source_rows = rows(source_spans)
    token_rows = rows(token_spans)
    if len(source_rows) != len(token_rows):
        raise ValueError("source and token span counts differ")
    source_bytes = 0
    token_cursor = 0
    for source, token in zip(source_rows, token_rows, strict=True):
        if source["document_id"] != token["document_id"]:
            raise ValueError("source and token document orders differ")
        if source["body_sha3_256"] != token["body_sha3_256"]:
            raise ValueError("source and token document hashes differ")
        source_bytes += int(source["end"]) - int(source["start"])
        if int(token["start"]) != token_cursor:
            raise ValueError("token spans are not contiguous")
        token_cursor = int(token["end"])
    if token_cursor != token_count:
        raise ValueError("token spans do not cover the token stream")
    return len(source_rows), source_bytes


def main() -> None:
    args = arguments()
    manifest = args.manifest.resolve()
    root = manifest.parent
    record = parsed_manifest(manifest)
    token_count = manifest_int(record, "token_count")
    vocabulary_size = manifest_int(record, "active_vocabulary_size")
    compact_path = manifest_path(root, record, "compact_tokens")
    lengths_path = manifest_path(root, record, "source_byte_lengths")
    active_path = manifest_path(root, record, "active_source_token_ids")
    token_spans = manifest_path(root, record, "spans")
    embeddings_path = manifest_path(root, record, "pretrained_embeddings")
    source_spans = manifest_path(Path(), record, "source_spans")

    verified_hashes = verify_hashes(root, record)
    compact = uint32_map(compact_path, token_count)
    lengths = uint32_map(lengths_path, token_count)
    active = uint32_map(active_path, vocabulary_size)
    if int(compact.min()) != 0 or int(compact.max()) != vocabulary_size - 1:
        raise ValueError("compact token IDs do not span the active vocabulary")
    if not bool(np.all(active[1:] > active[:-1])):
        raise ValueError("active source token IDs are not strictly increasing")

    document_count, expected_source_bytes = verify_spans(
        source_spans, token_spans, token_count
    )
    owned_source_bytes = int(lengths.sum(dtype=np.uint64))
    if owned_source_bytes != expected_source_bytes:
        raise ValueError("token byte ownership does not conserve source bytes")

    archive = safetensors.torch.load_file(embeddings_path, device="cpu")
    source_ids = archive["source_token_ids"]
    weights = archive["weight"]
    if not np.array_equal(source_ids.numpy(), active.astype(np.int64)):
        raise ValueError("embedding source IDs differ from active source IDs")
    if weights.shape[0] != vocabulary_size:
        raise ValueError("embedding row count differs from active vocabulary")
    if weights.ndim != 2 or weights.shape[1] != 1024:
        raise ValueError("unexpected Qwen embedding shape")
    weight_values = weights.numpy()
    if not bool(np.isfinite(weight_values).all()):
        raise ValueError("pretrained embeddings contain nonfinite values")

    report = {
        "manifest": str(manifest),
        "manifest_sha3_256": file_sha3_256(manifest),
        "tokenizer_repository": record["tokenizer_repository"],
        "tokenizer_revision": record["tokenizer_revision"],
        "documents": document_count,
        "tokens": token_count,
        "owned_source_bytes": owned_source_bytes,
        "active_vocabulary_size": vocabulary_size,
        "compact_token_min": int(compact.min()),
        "compact_token_max": int(compact.max()),
        "embedding_shape": list(weights.shape),
        "embedding_dtype": str(weights.dtype),
        "verified_file_hashes": verified_hashes,
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
