#!/usr/bin/env python3
"""Noise and quantization robustness of induced calculators.

Trains both calculator arms to their solved state (phase: character prior
recipe; real: canonical grokking recipe), then measures full-table accuracy
under (a) embedding noise - wrapped angular jitter on the phase codebook
versus Gaussian jitter on the real embedding, matched as a fraction of each
representation's own scale - and (b) embedding quantization to b-bit grids:
roots of unity for angles, per-dimension uniform for real coordinates.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from phase_calculator_lab import (
    accuracy_and_loss,
    build_phase_arm,
    build_real_arm,
    build_table,
    split_table,
    train_arm,
)
from compact_phase_qwen_screen import git_commit
from torch import nn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modulus", type=int, default=97)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--threads", type=int, default=1)
    arguments = parser.parse_args()
    torch.set_num_threads(max(1, arguments.threads))
    p, seed = arguments.modulus, arguments.seed

    table = build_table(p, subtraction=False)
    data = split_table(*table, train_fraction=0.5, seed=seed)
    inputs = torch.cat((data[0], data[2]))
    targets = torch.cat((data[1], data[3]))

    arms: dict[str, nn.Module] = {}
    for arm in ("phase", "real"):
        model: nn.Module = (
            build_phase_arm(p, seed) if arm == "phase" else build_real_arm(p, seed)
        )
        train_arm(
            arm, model, data, steps=30000, batch=512, learning_rate=1.0e-3,
            weight_decay=1.0, evaluate_every=200, seed=seed,
            stop_at_validation_accuracy=0.999, modulus=p,
            angle_weight_decay=0.0 if arm == "phase" else None,
            spectral_prior=0.1 if arm == "phase" else 0.0,
        )
        arms[arm] = model

    records = []
    for arm, model in arms.items():
        embedding = (
            model.codebook if arm == "phase" else model.embedding.weight
        )
        clean = embedding.detach().clone()
        scale = (
            math.tau if arm == "phase" else float(2.0 * clean.abs().max())
        )
        base_accuracy, _ = accuracy_and_loss(model, inputs, targets, 4096)
        generator = torch.Generator().manual_seed(seed + 99)
        with torch.no_grad():
            for fraction in (0.0, 0.01, 0.02, 0.05, 0.1, 0.2):
                accs = []
                for _ in range(3):
                    noise = fraction * scale * torch.randn(
                        clean.shape, generator=generator
                    )
                    embedding.copy_(clean + noise)
                    accs.append(accuracy_and_loss(model, inputs, targets, 4096)[0])
                embedding.copy_(clean)
                records.append({
                    "arm": arm, "kind": "noise", "fraction_of_scale": fraction,
                    "accuracies": accs, "mean_accuracy": sum(accs) / len(accs),
                })
            for bits in (3, 4, 5, 6, 8, 10):
                if arm == "phase":
                    step = math.tau / (1 << bits)
                    embedding.copy_(torch.round(clean / step) * step)
                else:
                    low, high = clean.min(), clean.max()
                    span = (high - low).clamp_min(1e-9)
                    levels = (1 << bits) - 1
                    embedding.copy_(
                        torch.round((clean - low) / span * levels)
                        / levels * span + low
                    )
                acc, _ = accuracy_and_loss(model, inputs, targets, 4096)
                embedding.copy_(clean)
                records.append({
                    "arm": arm, "kind": "quantization", "bits": bits,
                    "accuracy": acc,
                })
        records.append({"arm": arm, "kind": "baseline", "accuracy": base_accuracy})

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("w", encoding="utf-8") as sink:
        sink.write(json.dumps({
            "kind": "header", "modulus": p, "seed": seed,
            "torch_version": torch.__version__, "git_commit": git_commit(),
        }, sort_keys=True) + "\n")
        for record in records:
            sink.write(json.dumps(record, sort_keys=True) + "\n")
    print(json.dumps([r for r in records if r["kind"] == "baseline"]))


if __name__ == "__main__":
    main()
