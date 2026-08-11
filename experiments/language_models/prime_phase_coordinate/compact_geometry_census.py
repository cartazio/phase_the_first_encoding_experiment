#!/usr/bin/env python3
"""Census the learned geometry inside trained compact-circle models.

The loss panels say circle-backed storage is at parity; this instrument asks
what the compact space actually holds after training. For every sine
observation family ``w = A sin(theta)`` it records, per operator:

* circular concentration: first and second trigonometric moment resultants
  (the second moment respects the ``theta -> pi - theta`` sheet symmetry of
  the sine observation);
* sheet occupancy and migration: how much probability mass leaves the
  principal branch ``|theta| <= pi/2`` that initialization placed it on;
* support utilization: quantiles of ``|w|/A`` and boundary pressure, plus
  the realized coefficient standard deviation against the declared bound;
* coefficient demand: quantiles of emitted-coefficient movement
  ``|w_final - w_initial|`` and of wrapped angular movement, the dense-pilot
  demand estimate the support allocator needs;
* angle entropy on a 10-bit wrapped grid, an upper-bound estimate of the
  phase bits the trained distribution actually occupies.

Training reuses ``train_variant`` from the matched screen, so the census is
taken on exactly the models the recorded panels measure.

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
    CompactOptimizerTreatment,
    PreparedData,
    ScreenConfig,
    Variant,
    build_model,
    corpus_sha3_12,
    git_commit,
    is_compact_variant,
    prepare_data,
    sine_observations,
    train_variant,
)
from torch import Tensor, nn


def wrapped_difference(left: Tensor, right: Tensor) -> Tensor:
    difference = torch.remainder(left - right + math.pi, math.tau) - math.pi
    return difference


def quantiles(values: Tensor, points: tuple[float, ...]) -> dict[str, float]:
    flattened = values.flatten().float()
    result = {}
    for point in points:
        result[f"q{point:g}"] = float(torch.quantile(flattened, point))
    result["max"] = float(flattened.max())
    result["mean"] = float(flattened.mean())
    return result


def angle_entropy_bits(angles: Tensor, *, grid_bits: int = 10) -> float:
    bins = 1 << grid_bits
    wrapped = torch.remainder(angles.flatten().float(), math.tau)
    indices = torch.clamp((wrapped / math.tau * bins).long(), max=bins - 1)
    counts = torch.bincount(indices, minlength=bins).float()
    probabilities = counts / counts.sum()
    mask = probabilities > 0
    return float(-(probabilities[mask] * probabilities[mask].log2()).sum())


def family_census(
    name: str,
    initial_angles: Tensor,
    final_angles: Tensor,
    amplitude: float,
) -> dict[str, object]:
    initial = initial_angles.float()
    final = final_angles.float()
    emitted_initial = amplitude * torch.sin(initial)
    emitted_final = amplitude * torch.sin(final)

    first_resultant = torch.complex(final.cos(), final.sin()).mean()
    doubled = 2.0 * final
    second_resultant = torch.complex(doubled.cos(), doubled.sin()).mean()

    principal_initial = (initial.abs() <= math.pi / 2.0).float()
    principal_final = (final.abs() <= math.pi / 2.0).float()
    migrated = (principal_initial != principal_final).float()

    utilization = emitted_final.abs() / amplitude
    movement = (emitted_final - emitted_initial).abs()
    angular_movement = wrapped_difference(final, initial).abs()

    return {
        "family": name,
        "scalars": int(final.numel()),
        "amplitude": amplitude,
        "circular_moments": {
            "first_resultant_length": float(first_resultant.abs()),
            "first_mean_angle": float(
                torch.atan2(first_resultant.imag, first_resultant.real)
            ),
            "second_resultant_length": float(second_resultant.abs()),
        },
        "sheet": {
            "principal_fraction_initial": float(principal_initial.mean()),
            "principal_fraction_final": float(principal_final.mean()),
            "migrated_fraction": float(migrated.mean()),
        },
        "support_utilization": {
            **quantiles(utilization, (0.5, 0.9, 0.99)),
            "boundary_pressure_0p95": float((utilization > 0.95).float().mean()),
            "emitted_std_over_amplitude": float(emitted_final.std() / amplitude),
        },
        "demand": {
            "emitted_movement": quantiles(movement, (0.5, 0.9, 0.99)),
            "angular_movement": quantiles(angular_movement, (0.5, 0.9, 0.99)),
            "emitted_movement_over_amplitude_mean": float(
                movement.mean() / amplitude
            ),
        },
        "angle_entropy_bits_10bit_grid": angle_entropy_bits(final),
    }


def census_variant(
    variant: Variant,
    config: ScreenConfig,
    data: PreparedData,
) -> dict[str, object]:
    if not is_compact_variant(variant):
        raise ValueError("the geometry census only reads compact variants")
    probe_starts = torch.arange(config.batch) % (
        data.training.numel() - config.length - 1
    )
    probe_tokens = data.training[
        probe_starts[:, None] + torch.arange(config.length)[None, :]
    ]
    reference_model, _ = build_model(
        variant, seed=config.seed, probe_tokens=probe_tokens
    )
    initial_by_name = {
        item.name: item.angle.detach().clone()
        for item in sine_observations(reference_model)
    }

    sink: list[nn.Module] = []
    result = train_variant(variant, config, data, trained_model_sink=sink)
    trained_model = sink[0]

    families = []
    for item in sine_observations(trained_model):
        families.append(
            family_census(
                item.name,
                initial_by_name[item.name],
                item.angle.detach(),
                item.amplitude,
            )
        )
    return {
        "kind": "geometry_census",
        "variant": variant,
        "seed": config.seed,
        "validation_bpb": result["validation_bpb"],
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
    parser.add_argument(
        "--compact-optimizer",
        choices=("live_cosine", "observed"),
        default="observed",
    )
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
            "compact_optimizer": arguments.compact_optimizer,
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
                compact_optimizer=arguments.compact_optimizer,
            )
            data = prepare_data(config)
            for raw_variant in arguments.variant:
                record = census_variant(raw_variant, config, data)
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
