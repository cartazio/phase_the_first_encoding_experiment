#!/usr/bin/env python3
"""Does a finite root grid give the induced calculator an error-correction margin?

A calculator whose message lives on ``2**b`` roots of unity has a cell of
width ``tau / 2**b``; any perturbation smaller than half a cell is exactly
undone by snapping back to the grid. This probe trains the phase calculator
on the grid, then measures full-table accuracy under wrapped jitter both
without and with snap-decoding, against the continuous calculator measured by
`calculator_noise_probe.py`.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from compact_phase_qwen_screen import git_commit
from phase_calculator_lab import (
    accuracy_and_loss,
    build_phase_arm,
    build_table,
    split_table,
    train_arm,
)

TAU = 2.0 * math.pi


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modulus", type=int, default=97)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--bits", type=int, action="append", required=True)
    parser.add_argument("--threads", type=int, default=1)
    arguments = parser.parse_args()
    torch.set_num_threads(max(1, arguments.threads))
    p, seed = arguments.modulus, arguments.seed

    data = split_table(
        *build_table(p, subtraction=False), train_fraction=0.5, seed=seed
    )
    inputs = torch.cat((data[0], data[2]))
    targets = torch.cat((data[1], data[3]))

    records = []
    for raw_bits in arguments.bits:
        bits = int(raw_bits)
        model = build_phase_arm(p, seed)
        summary = train_arm(
            "phase", model, data, steps=30000, batch=512, learning_rate=1.0e-3,
            weight_decay=1.0, evaluate_every=200, seed=seed,
            stop_at_validation_accuracy=0.999, modulus=p,
            angle_weight_decay=0.0, spectral_prior=0.1, angle_grid_bits=bits,
        )
        step_size = TAU / (1 << bits)
        clean = model.codebook.detach().clone()
        generator = torch.Generator().manual_seed(seed + 99)
        base, _ = accuracy_and_loss(model, inputs, targets, 4096)
        records.append({
            "kind": "baseline", "bits": bits, "solved_step": summary["solved_step"],
            "accuracy": base, "half_cell_fraction_of_turn": step_size / 2.0 / TAU,
        })
        with torch.no_grad():
            for fraction in (0.005, 0.01, 0.02, 0.05, 0.1):
                raw, corrected = [], []
                for _ in range(3):
                    noise = fraction * TAU * torch.randn(
                        clean.shape, generator=generator
                    )
                    model.codebook.copy_(clean + noise)
                    raw.append(accuracy_and_loss(model, inputs, targets, 4096)[0])
                    model.codebook.copy_(
                        torch.round((clean + noise) / step_size) * step_size
                    )
                    corrected.append(
                        accuracy_and_loss(model, inputs, targets, 4096)[0]
                    )
                model.codebook.copy_(clean)
                records.append({
                    "kind": "noise", "bits": bits, "fraction_of_turn": fraction,
                    "mean_accuracy_raw": sum(raw) / len(raw),
                    "mean_accuracy_snap_decoded": sum(corrected) / len(corrected),
                })
                print(json.dumps(records[-1]), flush=True)

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("w", encoding="utf-8") as sink:
        sink.write(json.dumps({
            "kind": "header", "modulus": p, "seed": seed,
            "comparison": "results/phase_calculator/noise_probe_mod97_seed20260810.jsonl",
            "torch_version": torch.__version__, "git_commit": git_commit(),
        }, sort_keys=True) + "\n")
        for record in records:
            sink.write(json.dumps(record, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
