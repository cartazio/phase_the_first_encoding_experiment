"""Actual-shape CUDA forward/backward smoke for the prime phase model.

Author: Carter Schonwald
"""

from __future__ import annotations

import json
import time
from typing import cast

import torch
import torch.nn.functional as F

from phase_the_first.prime_phase_language_model import PrimePhaseLanguageModel
from phase_the_first.semantic_coordinates import (
    CP1252SemanticClassifier,
    LayerSequencePosition,
    TokenInputFacts,
    context_position_phase,
    sentence_in_paragraph_phase,
    word_in_sentence_phase,
)

BATCH_SIZE = 41
SEQUENCE_LENGTH = 257


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("actual-shape prime smoke requires CUDA")
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(0xC0FFEE)
    torch.cuda.manual_seed_all(0xC0FFEE)
    device = torch.device("cuda")

    tokens = torch.randint(
        0,
        256,
        (BATCH_SIZE, SEQUENCE_LENGTH),
        dtype=torch.int64,
        device=device,
    )
    targets = torch.randint_like(tokens, 0, 256)
    positions = torch.arange(SEQUENCE_LENGTH, device=device).expand(BATCH_SIZE, -1)
    item_counts = torch.full_like(positions, SEQUENCE_LENGTH)
    input_facts = TokenInputFacts(
        word_in_sentence_phase(positions, item_counts),
        sentence_in_paragraph_phase(positions, item_counts),
        CP1252SemanticClassifier().to(device)(tokens),
    )
    sequence_position = LayerSequencePosition(context_position_phase(positions))
    model = PrimePhaseLanguageModel().to(device)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    prediction = model(tokens, input_facts, sequence_position)
    loss = F.cross_entropy(prediction.byte.values.flatten(0, 1), targets.flatten())
    loss.backward()
    model.project_parameters_()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    finite_gradients = all(
        parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
        for parameter in model.parameters()
    )
    if not finite_gradients:
        raise AssertionError("prime CUDA smoke produced nonfinite gradients")
    print(
        json.dumps(
            {
                "batch": BATCH_SIZE,
                "device": torch.cuda.get_device_name(),
                "dtype": "float32",
                "elapsed_seconds": elapsed,
                "finite_gradients": finite_gradients,
                "loss": cast(float, loss.item()),
                "output_shape": list(prediction.byte.values.shape),
                "parameters": sum(
                    parameter.numel() for parameter in model.parameters()
                ),
                "peak_memory_gib": torch.cuda.max_memory_allocated() / (1024**3),
                "sequence_length": SEQUENCE_LENGTH,
                "target_bytes_per_second": (BATCH_SIZE * SEQUENCE_LENGTH / elapsed),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
