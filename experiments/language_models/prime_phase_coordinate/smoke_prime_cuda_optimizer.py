"""One logical-batch CUDA optimizer step using exact microbatch accumulation.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import time
from typing import cast

import torch
import torch.nn.functional as F

from phase_the_first.phase_scalar_hybrid import optimizer_parameter_groups
from phase_the_first.prime_phase_language_model import PrimePhaseLanguageModel
from phase_the_first.semantic_coordinates import (
    CP1252SemanticClassifier,
    LayerSequencePosition,
    TokenInputFacts,
    context_position_phase,
    sentence_in_paragraph_phase,
    word_in_sentence_phase,
)

LOGICAL_BATCH_SIZE = 41
DEFAULT_MAXIMUM_MICROBATCH_SIZE = 9
SEQUENCE_LENGTH = 257


def _capped_chunks(total: int, maximum: int) -> tuple[int, ...]:
    full_chunks, remainder = divmod(total, maximum)
    return (maximum,) * full_chunks + (() if remainder == 0 else (remainder,))


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--maximum-microbatch-size",
        type=int,
        default=DEFAULT_MAXIMUM_MICROBATCH_SIZE,
    )
    return parser.parse_args()


def main() -> None:
    args = arguments()
    if args.maximum_microbatch_size < 1:
        raise ValueError("maximum microbatch size must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("prime optimizer smoke requires CUDA")
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(0xC0FFEE)
    torch.cuda.manual_seed_all(0xC0FFEE)
    device = torch.device("cuda")
    tokens = torch.randint(
        0,
        256,
        (LOGICAL_BATCH_SIZE, SEQUENCE_LENGTH),
        dtype=torch.int64,
        device=device,
    )
    targets = torch.randint_like(tokens, 0, 256)
    positions = torch.arange(SEQUENCE_LENGTH, device=device).expand(
        LOGICAL_BATCH_SIZE, -1
    )
    item_counts = torch.full_like(positions, SEQUENCE_LENGTH)
    classifier = CP1252SemanticClassifier().to(device)
    model = PrimePhaseLanguageModel().to(device)
    optimizer = torch.optim.AdamW(
        optimizer_parameter_groups(model, weight_decay=0.1),
        lr=3.0e-4,
        betas=(0.9, 0.95),
        fused=True,
    )
    chunks = _capped_chunks(LOGICAL_BATCH_SIZE, args.maximum_microbatch_size)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    weighted_loss = torch.zeros((), device=device)
    start = 0
    for chunk_size in chunks:
        stop = start + chunk_size
        chunk_tokens = tokens[start:stop]
        chunk_positions = positions[start:stop]
        chunk_counts = item_counts[start:stop]
        input_facts = TokenInputFacts(
            word_in_sentence_phase(chunk_positions, chunk_counts),
            sentence_in_paragraph_phase(chunk_positions, chunk_counts),
            classifier(chunk_tokens),
        )
        sequence_position = LayerSequencePosition(
            context_position_phase(chunk_positions)
        )
        prediction = model(chunk_tokens, input_facts, sequence_position)
        chunk_loss = F.cross_entropy(
            prediction.byte.values.flatten(0, 1), targets[start:stop].flatten()
        )
        weight = chunk_size / LOGICAL_BATCH_SIZE
        (weight * chunk_loss).backward()
        weighted_loss += weight * chunk_loss.detach()
        start = stop

    gradient_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    optimizer.step()
    model.project_parameters_()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    print(
        json.dumps(
            {
                "chunks": chunks,
                "device": torch.cuda.get_device_name(),
                "dtype": "float32",
                "elapsed_seconds": elapsed,
                "gradient_norm": cast(float, gradient_norm.item()),
                "logical_batch": LOGICAL_BATCH_SIZE,
                "loss": cast(float, weighted_loss.item()),
                "optimizer": "fused AdamW",
                "parameters": sum(
                    parameter.numel() for parameter in model.parameters()
                ),
                "peak_memory_gib": torch.cuda.max_memory_allocated() / (1024**3),
                "sequence_length": SEQUENCE_LENGTH,
                "target_bytes_per_second": (
                    LOGICAL_BATCH_SIZE * SEQUENCE_LENGTH / elapsed
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
