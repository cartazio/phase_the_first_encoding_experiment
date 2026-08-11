#!/usr/bin/env python3
"""Per-operator support-sensitivity probe on trained compact models.

For each sine observation family of a trained compact screen arm, two
post-training perturbations are applied to the emitted coefficients (with the
angles restored afterwards), and validation BPB is re-measured:

* **scale probe**: ``w -> (1 +/- delta) w``. Sensitivity to mis-allocating
  the operator's coefficient range. Clamped inside the observation image, so
  the probe never leaves the sine sheet's domain.
* **resolution probe**: ``w -> w + epsilon * std(w) * noise`` with an
  antithetic noise pair. Sensitivity to coefficient resolution error, the
  damage law that support collisions and finite grids impose.

The probe reports, per family, the mean absolute BPB delta of each probe,
normalized into a sensitivity weight the support allocator can consume:
resolution damage per unit of relative coefficient error.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from compact_phase_qwen_screen import (
    PreparedData,
    ScreenConfig,
    Variant,
    corpus_sha3_12,
    evaluate_bpb,
    git_commit,
    is_compact_variant,
    prepare_data,
    sine_observations,
    train_variant,
)
from phase_the_first.observed_space_adam import nearest_sine_lift
from torch import Tensor, nn


@torch.no_grad()
def perturbed_bpb(
    model: nn.Module,
    data: PreparedData,
    config: ScreenConfig,
    angle: nn.Parameter,
    amplitude: float,
    perturb: Tensor,
) -> float:
    """Evaluate with ``w + perturb`` lifted back to angles, then restore."""

    saved = angle.detach().clone()
    emitted = amplitude * torch.sin(saved)
    margin = 1.0 - 64 * torch.finfo(saved.dtype).eps
    proposed = (emitted + perturb).clamp(-amplitude * margin, amplitude * margin)
    angle.copy_(nearest_sine_lift(proposed, amplitude, saved))
    try:
        return evaluate_bpb(model, data, config)
    finally:
        angle.copy_(saved)


def probe_variant(
    variant: Variant,
    config: ScreenConfig,
    data: PreparedData,
    *,
    scale_delta: float,
    resolution_epsilon: float,
) -> dict[str, object]:
    if not is_compact_variant(variant):
        raise ValueError("the sensitivity probe only reads compact variants")
    sink: list[nn.Module] = []
    result = train_variant(variant, config, data, trained_model_sink=sink)
    model = sink[0]
    baseline = float(result["validation_bpb"])

    families = []
    for index, item in enumerate(sine_observations(model)):
        emitted = item.amplitude * torch.sin(item.angle.detach())
        emitted_std = float(emitted.std()) if emitted.numel() > 1 else 0.0
        generator = torch.Generator().manual_seed(config.seed * 1000 + index)
        noise = torch.randn(emitted.shape, generator=generator)

        scale_deltas = []
        for sign in (1.0, -1.0):
            bpb = perturbed_bpb(
                model, data, config, item.angle, item.amplitude,
                sign * scale_delta * emitted,
            )
            scale_deltas.append(bpb - baseline)
        resolution_deltas = []
        for sign in (1.0, -1.0):
            bpb = perturbed_bpb(
                model, data, config, item.angle, item.amplitude,
                sign * resolution_epsilon * emitted_std * noise,
            )
            resolution_deltas.append(bpb - baseline)

        families.append(
            {
                "family": item.name,
                "scalars": int(item.angle.numel()),
                "amplitude": item.amplitude,
                "emitted_std": emitted_std,
                "scale_probe_delta_bpb": scale_deltas,
                "scale_sensitivity": (
                    sum(abs(value) for value in scale_deltas)
                    / (2.0 * scale_delta)
                ),
                "resolution_probe_delta_bpb": resolution_deltas,
                "resolution_sensitivity": (
                    sum(abs(value) for value in resolution_deltas)
                    / (2.0 * resolution_epsilon)
                ),
            }
        )
    return {
        "kind": "sensitivity_probe",
        "variant": variant,
        "seed": config.seed,
        "baseline_validation_bpb": baseline,
        "scale_delta": scale_delta,
        "resolution_epsilon": resolution_epsilon,
        "families": families,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, action="append", required=True)
    parser.add_argument(
        "--variant",
        action="append",
        choices=("qwen_micro_compact", "phase_realqk_compact"),
        required=True,
    )
    parser.add_argument("--scale-delta", type=float, default=0.05)
    parser.add_argument("--resolution-epsilon", type=float, default=0.05)
    parser.add_argument("--threads", type=int, default=1)
    arguments = parser.parse_args()
    torch.set_num_threads(max(1, arguments.threads))

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with arguments.output.open("w", encoding="utf-8") as sink:
        header = {
            "kind": "header",
            "corpus_sha3_12": corpus_sha3_12(arguments.corpus),
            "steps": arguments.steps,
            "seeds": arguments.seed,
            "variants": arguments.variant,
            "compact_optimizer": "observed",
            "scale_delta": arguments.scale_delta,
            "resolution_epsilon": arguments.resolution_epsilon,
            "torch_version": torch.__version__,
            "git_commit": git_commit(),
        }
        sink.write(json.dumps(header, sort_keys=True) + "\n")
        for seed in arguments.seed:
            config = ScreenConfig(
                corpus=str(arguments.corpus),
                steps=arguments.steps,
                seed=seed,
                threads=arguments.threads,
                compact_optimizer="observed",
            )
            data = prepare_data(config)
            for raw_variant in arguments.variant:
                record = probe_variant(
                    raw_variant,
                    config,
                    data,
                    scale_delta=arguments.scale_delta,
                    resolution_epsilon=arguments.resolution_epsilon,
                )
                sink.write(json.dumps(record, sort_keys=True) + "\n")
                sink.flush()
                print(
                    json.dumps(
                        {
                            "variant": raw_variant,
                            "seed": seed,
                            "families": len(record["families"]),
                            "seconds": round(time.perf_counter() - started, 1),
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
