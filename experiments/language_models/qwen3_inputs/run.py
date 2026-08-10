#!/usr/bin/env python3
"""Run one explicit Qwen3-nano input treatment for 1,000 updates.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
from pathlib import Path

from phase_the_first.qwen3_training import (
    InputTreatment,
    TrainingConfig,
    TrainingPaths,
    run,
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--treatment",
        choices=tuple(treatment.value for treatment in InputTreatment),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-directory", type=Path, required=True)
    parser.add_argument("--byte-corpus", type=Path)
    parser.add_argument("--byte-spans", type=Path)
    parser.add_argument("--token-manifest", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=5_024_853_525_237_355_514)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--evaluation-batches", type=int, default=8)
    parser.add_argument("--evaluation-interval", type=int, default=25)
    parser.add_argument(
        "--dtype", choices=("float16", "bfloat16", "float32"), default="float32"
    )
    parser.add_argument("--eager", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    treatment = InputTreatment(args.treatment)
    default_batch_size = 256 if treatment is InputTreatment.BYTE else 32
    run(
        TrainingConfig(
            treatment=treatment,
            seed=args.seed,
            steps=args.steps,
            batch_size=(
                default_batch_size if args.batch_size is None else args.batch_size
            ),
            sequence_length=args.sequence_length,
            evaluation_batches=args.evaluation_batches,
            evaluation_interval=args.evaluation_interval,
            compile_model=not args.eager,
            dtype=args.dtype,
        ),
        TrainingPaths(
            output=args.output,
            checkpoint_directory=args.checkpoint_directory,
            byte_corpus=args.byte_corpus,
            byte_spans=args.byte_spans,
            token_manifest=args.token_manifest,
            resume=args.resume,
        ),
    )


if __name__ == "__main__":
    main()
