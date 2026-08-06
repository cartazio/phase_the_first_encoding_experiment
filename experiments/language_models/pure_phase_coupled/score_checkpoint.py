#!/usr/bin/env python3
"""Score a fixed-coordinate pure-phase checkpoint on its corpus splits."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from phase_the_first.corpus_sampling import DocumentSampler, Segment, pack_corpus
from phase_the_first.coupled_training import evaluate_objective
from phase_the_first.phase_scalar_hybrid import parse_spans, partition_corpus
from phase_the_first.pure_phase_language_model import (
    FIXED_BIT_ARCHITECTURE_KEY,
    ORTHOGONAL_RAY_ARCHITECTURE_KEY,
    PurePhaseByteLanguageModel,
    PurePhaseConfig,
)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CORPUS = ROOT / "data/training_corpora/gitenberg_math_scifi_v1.bin"
DEFAULT_SPANS = ROOT / "data/training_corpora/gitenberg_math_scifi_v1_spans.tsv"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--spans", type=Path, default=DEFAULT_SPANS)
    parser.add_argument("--eval-batches", type=int)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    if not torch.cuda.is_available():
        raise RuntimeError("checkpoint scoring requires CUDA")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("architecture_key") not in {
        FIXED_BIT_ARCHITECTURE_KEY,
        ORTHOGONAL_RAY_ARCHITECTURE_KEY,
    }:
        raise ValueError("checkpoint is not a fixed-coordinate pure-phase model")
    config = PurePhaseConfig(**checkpoint["config"])
    if args.eval_batches is not None:
        if args.eval_batches < 1:
            raise ValueError("evaluation batches must be positive")
        config = replace(config, eval_batches=args.eval_batches)

    device = torch.device("cuda")
    corpus = pack_corpus(args.corpus.read_bytes(), device)
    spans = parse_spans(args.spans)
    partitions = partition_corpus(
        spans,
        config.sequence_length,
        config.iid_validation_fraction,
        config.iid_validation_segments_per_document,
    )

    def sampler(
        segments: list[Segment], label: str, seed_offset: int
    ) -> DocumentSampler:
        return DocumentSampler(
            corpus,
            segments,
            label,
            config.sequence_length,
            device,
            config.seed + seed_offset,
        )

    model = PurePhaseByteLanguageModel(config, len(spans)).to(device)
    model.load_state_dict(checkpoint["model"])
    model.retract_phase_parameters_()
    result = {
        "checkpoint": str(args.checkpoint),
        "step": int(checkpoint["step"]),
        "bpb_definition": "objective-native checkpoint measurement",
        "validation_iid": evaluate_objective(
            model,
            sampler(partitions.iid_validation, "IID validation", 2),
            config,
            device,
        ),
        "validation_ood": evaluate_objective(
            model,
            sampler(partitions.ood_validation, "OOD validation", 3),
            config,
            device,
        ),
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
