#!/usr/bin/env python3
"""Replay exact document-run batches from a training checkpoint.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import mmap
from pathlib import Path
from typing import cast

import torch
from torch import Tensor

from phase_the_first.corpus_sampling import DocumentRunSampler, PackedByteCorpus
from phase_the_first.phase_scalar_hybrid import parse_spans, partition_corpus

MARKERS = (
    b"PROJECT GUTENBERG",
    b"PRODUCED BY",
    b"START OF",
    b"END OF",
    b"CHAPTER",
    b"CONTENTS",
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--spans", type=Path, required=True)
    parser.add_argument(
        "--steps",
        required=True,
        help="comma-separated completed update numbers after the checkpoint",
    )
    parser.add_argument("--excerpt-lanes", type=int, default=3)
    parser.add_argument(
        "--verify-checkpoint",
        type=Path,
        help="prove replay alignment against this later checkpoint",
    )
    return parser.parse_args()


def integer(config: dict[str, object], key: str) -> int:
    value = config.get(key)
    if not isinstance(value, int):
        raise TypeError(f"checkpoint config {key!r} is not an integer")
    return value


def floating(config: dict[str, object], key: str) -> float:
    value = config.get(key)
    if not isinstance(value, (int, float)):
        raise TypeError(f"checkpoint config {key!r} is not numeric")
    return float(value)


def requested_steps(raw: str, checkpoint_step: int) -> tuple[int, ...]:
    try:
        steps = tuple(sorted({int(item.strip()) for item in raw.split(",")}))
    except ValueError as error:
        raise ValueError("steps must be comma-separated integers") from error
    if not steps or steps[0] <= checkpoint_step:
        raise ValueError("every replay step must follow the checkpoint step")
    return steps


def load_checkpoint(path: Path) -> dict[str, object]:
    loaded: object = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(loaded, dict):
        raise TypeError(f"checkpoint {path} is not a mapping")
    return cast(dict[str, object], loaded)


def checkpoint_step(checkpoint: dict[str, object]) -> int:
    value = checkpoint.get("step")
    if not isinstance(value, int):
        raise TypeError("checkpoint step is not an integer")
    return value


def checkpoint_sampler_state(checkpoint: dict[str, object]) -> dict[str, Tensor]:
    value = checkpoint.get("sampler_state")
    if not isinstance(value, dict):
        raise TypeError("checkpoint sampler state is not a mapping")
    return cast(dict[str, Tensor], value)


def byte_statistics(targets: Tensor) -> dict[str, float | int]:
    flattened = targets.flatten().to(torch.int64)
    counts = torch.bincount(flattened, minlength=256).to(torch.float64)
    probability = counts[counts > 0] / flattened.numel()
    entropy = float(-(probability * torch.log2(probability)).sum())
    printable = (
        ((flattened >= 32) & (flattened <= 126))
        | flattened.eq(9)
        | flattened.eq(10)
        | flattened.eq(13)
    )
    control = (
        (flattened < 32) & ~flattened.eq(9) & ~flattened.eq(10) & ~flattened.eq(13)
    )
    return {
        "targets": flattened.numel(),
        "empirical_byte_entropy": entropy,
        "printable_ascii_fraction": float(printable.float().mean()),
        "high_bit_fraction": float(flattened.ge(128).float().mean()),
        "control_fraction": float(control.float().mean()),
        "newline_fraction": float(flattened.eq(10).float().mean()),
        "space_fraction": float(flattened.eq(32).float().mean()),
        "distinct_byte_values": int(counts.gt(0).sum()),
    }


def tensor_octets(value: Tensor) -> bytes:
    return bytes(cast(list[int], value.to(torch.uint8).tolist()))


def scalar_integer(value: Tensor) -> int:
    return int(value.item())


def excerpt(row: Tensor, final_target: Tensor, limit: int = 320) -> str:
    octets = tensor_octets(row) + bytes((scalar_integer(final_target),))
    text = octets.decode("utf-8", errors="replace")
    return " ".join(text.split())[:limit]


def batch_record(
    step: int,
    inputs: Tensor,
    targets: Tensor,
    positions: Tensor,
    documents: Tensor,
    document_ids: list[str],
    excerpt_lanes: int,
) -> dict[str, object]:
    lanes: list[dict[str, object]] = []
    marker_lane_indices: list[int] = []
    for lane in range(inputs.shape[0]):
        document_index = scalar_integer(documents[lane])
        row = tensor_octets(inputs[lane]).upper()
        markers = [marker.decode("ascii") for marker in MARKERS if marker in row]
        if markers:
            marker_lane_indices.append(lane)
        lanes.append(
            {
                "lane": lane,
                "document_index": document_index,
                "document_id": document_ids[document_index],
                "position_start": scalar_integer(positions[lane, 0]),
                "position_end": scalar_integer(positions[lane, -1]),
                "markers": markers,
            }
        )
    selected_lanes = list(
        dict.fromkeys(marker_lane_indices + list(range(excerpt_lanes)))
    )
    return {
        "event": "replayed_batch",
        "step": step,
        "byte_statistics": byte_statistics(targets),
        "unique_documents": documents.unique().numel(),
        "marker_lane_count": len(marker_lane_indices),
        "lanes": lanes,
        "excerpts": [
            {
                **lanes[lane],
                "text": excerpt(inputs[lane], targets[lane, -1]),
            }
            for lane in selected_lanes
        ],
    }


def main() -> None:
    args = arguments()
    checkpoint = load_checkpoint(args.checkpoint)
    first_step = checkpoint_step(checkpoint)
    replay_steps = requested_steps(args.steps, first_step)
    config_object = checkpoint.get("config")
    if not isinstance(config_object, dict):
        raise TypeError("checkpoint config is not a mapping")
    config = cast(dict[str, object], config_object)
    sampler_state = checkpoint_sampler_state(checkpoint)
    verification: dict[str, object] | None = None
    verification_step: int | None = None
    if args.verify_checkpoint is not None:
        verification = load_checkpoint(args.verify_checkpoint)
        verification_step = checkpoint_step(verification)
        if verification_step <= first_step:
            raise ValueError(
                "verification checkpoint must follow the replay checkpoint"
            )
        if verification.get("config") != config:
            raise ValueError("verification checkpoint config differs")

    sequence_length = integer(config, "sequence_length")
    spans = parse_spans(args.spans)
    partitions = partition_corpus(
        spans,
        sequence_length,
        floating(config, "iid_validation_fraction"),
        integer(config, "iid_validation_segments_per_document"),
    )
    with args.corpus.open("rb") as stream:
        mapping = mmap.mmap(stream.fileno(), length=0, access=mmap.ACCESS_COPY)
    packed = PackedByteCorpus(
        torch.frombuffer(mapping, dtype=torch.uint8),
        "not_rehashed_for_sampler_replay",
        "checkpoint_bound_replay",
        mapping,
    )
    sampler = DocumentRunSampler(
        packed,
        partitions.train,
        "replayed train",
        sequence_length,
        torch.device("cpu"),
        integer(config, "seed") + 1,
    )
    sampler.load_state_dict(sampler_state)
    document_ids = [span.document_id for span in spans]
    wanted = frozenset(replay_steps)
    batch_size = integer(config, "batch_size")
    final_step = max(replay_steps[-1], verification_step or 0)
    for step in range(first_step + 1, final_step + 1):
        inputs, targets, positions, documents = sampler.sample(batch_size)
        if step in wanted:
            print(
                json.dumps(
                    batch_record(
                        step,
                        inputs,
                        targets,
                        positions,
                        documents,
                        document_ids,
                        args.excerpt_lanes,
                    ),
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        if verification is not None and step == verification_step:
            actual_state = sampler.state_dict()
            expected_state = checkpoint_sampler_state(verification)
            mismatches = sorted(
                key
                for key in actual_state.keys() | expected_state.keys()
                if key not in actual_state
                or key not in expected_state
                or not torch.equal(actual_state[key].cpu(), expected_state[key].cpu())
            )
            print(
                json.dumps(
                    {
                        "event": "replay_alignment",
                        "step": step,
                        "matching_sampler_state": not mismatches,
                        "mismatches": mismatches,
                    },
                    sort_keys=True,
                )
            )
            if mismatches:
                raise AssertionError(f"sampler replay diverged: {mismatches}")


if __name__ == "__main__":
    main()
