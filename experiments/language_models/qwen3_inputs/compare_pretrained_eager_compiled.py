#!/usr/bin/env python3
"""Compare FP32 eager and compiled pretrained-input Qwen loss and gradients.

Author: Carter Schonwald
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from phase_the_first.qwen3_nano import LanguageModelLogits
from phase_the_first.qwen3_training import (
    InputTreatment,
    TrainingConfig,
    TrainingPaths,
    prepare_treatment,
)

ROOT = Path(r"C:\Users\carte\Documents\carter_code_science\phase_the_first_transformer")
MANIFEST = ROOT / "data/qwen3_pretrained_inputs_v1/manifest.json"
SEED = 5_024_853_525_237_355_514


def loss(
    model: Callable[[Tensor, Tensor, Tensor], object],
    tokens: Tensor,
    targets: Tensor,
) -> Tensor:
    position = torch.arange(tokens.shape[1], device=tokens.device)[None].expand_as(
        tokens
    )
    document = torch.zeros(tokens.shape[0], device=tokens.device, dtype=torch.long)
    logits = cast(LanguageModelLogits, model(tokens, position, document)).total
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())


def gradient_distance(
    eager: nn.Module, compiled: nn.Module
) -> tuple[dict[str, float], list[dict[str, float | str]]]:
    difference_square_sum = torch.zeros((), device="cuda")
    eager_square_sum = torch.zeros((), device="cuda")
    compiled_square_sum = torch.zeros((), device="cuda")
    dot_product = torch.zeros((), device="cuda")
    maximum_absolute = torch.zeros((), device="cuda")
    per_parameter: list[dict[str, float | str]] = []
    for (eager_name, eager_parameter), (compiled_name, compiled_parameter) in zip(
        eager.named_parameters(), compiled.named_parameters(), strict=True
    ):
        if eager_name != compiled_name:
            raise ValueError("model parameter orders differ")
        if not eager_parameter.requires_grad:
            continue
        if eager_parameter.grad is None or compiled_parameter.grad is None:
            raise ValueError(f"missing trainable gradient for {eager_name}")
        eager_gradient = eager_parameter.grad.float()
        compiled_gradient = compiled_parameter.grad.float()
        difference = eager_gradient - compiled_gradient
        local_maximum = difference.abs().max()
        difference_square_sum += difference.square().sum()
        eager_square_sum += eager_gradient.square().sum()
        compiled_square_sum += compiled_gradient.square().sum()
        dot_product += (eager_gradient * compiled_gradient).sum()
        maximum_absolute = torch.maximum(maximum_absolute, local_maximum)
        per_parameter.append(
            {
                "parameter": eager_name,
                "maximum_absolute": float(local_maximum),
                "relative_l2": float(
                    torch.sqrt(
                        difference.square().sum()
                        / eager_gradient.square().sum().clamp_min(1.0e-30)
                    )
                ),
            }
        )
    relative_l2 = torch.sqrt(
        difference_square_sum / eager_square_sum.clamp_min(1.0e-30)
    )
    cosine = dot_product / torch.sqrt(
        (eager_square_sum * compiled_square_sum).clamp_min(1.0e-30)
    )
    summary = {
        "cosine": float(cosine),
        "maximum_absolute": float(maximum_absolute),
        "relative_l2": float(relative_l2),
    }
    return summary, sorted(
        per_parameter,
        key=lambda item: float(item["maximum_absolute"]),
        reverse=True,
    )


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("comparison requires CUDA")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    config = TrainingConfig(
        treatment=InputTreatment.PRETRAINED_QWEN_EMBEDDING,
        steps=2,
        batch_size=2,
        sequence_length=16,
        evaluation_batches=1,
        evaluation_interval=1,
        compile_model=False,
        dtype="float32",
    )
    prepared = prepare_treatment(
        config,
        TrainingPaths(
            output=ROOT / "runs/qwen3_pretrained_smoke_unused.ndjson",
            checkpoint_directory=ROOT / "runs/qwen3_pretrained_smoke_unused",
            token_manifest=MANIFEST,
        ),
        device,
    )
    batch = prepared.train.sample(config.batch_size)
    eager_model = prepared.model.to(device=device, dtype=torch.float32)
    compiled_model = copy.deepcopy(eager_model)
    compiled_forward = torch.compile(
        compiled_model,
        fullgraph=True,
        dynamic=False,
        mode="default",
    )

    eager_loss = loss(eager_model, batch.tokens, batch.targets)
    eager_loss.backward()
    compiled_loss = loss(compiled_forward, batch.tokens, batch.targets)
    compiled_loss.backward()
    torch.cuda.synchronize()

    if not bool(torch.isfinite(eager_loss)) or not bool(torch.isfinite(compiled_loss)):
        raise ValueError("eager or compiled loss is nonfinite")
    distance, per_parameter = gradient_distance(eager_model, compiled_model)
    loss_difference = abs(
        float(eager_loss.detach()) - float(compiled_loss.detach())
    )
    if loss_difference > 1.0e-4:
        raise ValueError(f"compiled loss differs by {loss_difference}")
    if distance["relative_l2"] > 1.0e-3 or distance["cosine"] < 0.999:
        raise ValueError(f"compiled gradients differ: {distance}")

    print(
        json.dumps(
            {
                "batch_shape": list(batch.tokens.shape),
                "compiled_loss": float(compiled_loss.detach()),
                "eager_loss": float(eager_loss.detach()),
                "gradient_distance": distance,
                "largest_gradient_disagreements": per_parameter[:10],
                "loss_absolute_difference": loss_difference,
                "manifest": str(MANIFEST),
                "precision": "float32",
                "torch": torch.__version__,
                "torch_git": torch.version.git_version,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
