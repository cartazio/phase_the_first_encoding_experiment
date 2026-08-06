"""Report geometry-aware parameter distributions for pure-phase checkpoints.

Block matrices remain Euclidean even when their outputs denote phase turns.
Decoder prototypes are the model's only learned circular parameters.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor

from phase_the_first.pure_phase_language_model import ARCHITECTURE_KEY

QUANTILES = torch.tensor((0.01, 0.05, 0.5, 0.95, 0.99))


def load_state(path: Path) -> tuple[int, Mapping[str, Tensor]]:
    """Load one trusted local checkpoint and validate its architecture."""
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict) or raw.get("architecture_key") != ARCHITECTURE_KEY:
        raise ValueError(f"{path} is not a {ARCHITECTURE_KEY} checkpoint")
    checkpoint = cast(dict[str, object], raw)
    step = checkpoint.get("step")
    state = checkpoint.get("model")
    if not isinstance(step, int) or not isinstance(state, Mapping):
        raise TypeError(f"{path} has malformed step/model fields")
    return step, cast(Mapping[str, Tensor], state)


def linear_summary(current: Tensor, reference: Tensor) -> dict[str, float | int]:
    """Summarize a Euclidean parameter and its displacement."""
    values = current.detach().float().flatten()
    initial = reference.detach().float().flatten()
    if values.shape != initial.shape:
        raise ValueError("current/reference parameter shapes differ")
    quantiles = torch.quantile(values, QUANTILES.to(values))
    displacement = values - initial
    reference_rms = initial.square().mean().sqrt()
    return {
        "count": values.numel(),
        "mean": values.mean().item(),
        "std": values.std(unbiased=False).item(),
        "rms": values.square().mean().sqrt().item(),
        "q01": quantiles[0].item(),
        "q05": quantiles[1].item(),
        "q50": quantiles[2].item(),
        "q95": quantiles[3].item(),
        "q99": quantiles[4].item(),
        "max_abs": values.abs().max().item(),
        "reference_rms": reference_rms.item(),
        "rms_over_reference": (
            values.square().mean().sqrt() / reference_rms.clamp_min(1.0e-12)
        ).item(),
        "movement_rms": displacement.square().mean().sqrt().item(),
        "movement_over_initial_rms": (
            displacement.square().mean().sqrt()
            / reference_rms.clamp_min(1.0e-12)
        ).item(),
    }


def wrapped_delta(current: Tensor, reference: Tensor) -> Tensor:
    return torch.atan2(
        torch.sin(current.float() - reference.float()),
        torch.cos(current.float() - reference.float()),
    )


def circular_summary(current: Tensor, reference: Tensor) -> dict[str, object]:
    """Summarize angles without inventing a privileged branch cut."""
    angles = current.detach().float().flatten()
    mean_sine = angles.sin().mean()
    mean_cosine = angles.cos().mean()
    resultant = torch.hypot(mean_sine, mean_cosine)
    movement = wrapped_delta(current.detach(), reference.detach()).flatten()
    absolute_movement = movement.abs()
    movement_quantiles = torch.quantile(
        absolute_movement,
        torch.tensor((0.5, 0.95, 0.99), device=absolute_movement.device),
    )
    channel_resultants = torch.hypot(
        current.float().sin().mean(dim=0), current.float().cos().mean(dim=0)
    )
    return {
        "count": angles.numel(),
        "circular_mean": torch.atan2(mean_sine, mean_cosine).item(),
        "mean_resultant_length": resultant.item(),
        "circular_variance": (1.0 - resultant).item(),
        "movement_rms_radians": movement.square().mean().sqrt().item(),
        "movement_abs_q50_radians": movement_quantiles[0].item(),
        "movement_abs_q95_radians": movement_quantiles[1].item(),
        "movement_abs_q99_radians": movement_quantiles[2].item(),
        "channel_resultant_mean": channel_resultants.mean().item(),
        "channel_resultant_q95": torch.quantile(channel_resultants, 0.95).item(),
        "uniform_resultant_reference": 0.0,
        "branch_cut": [-math.pi, math.pi],
    }


def split_components(state: Mapping[str, Tensor], layer: int) -> dict[str, Tensor]:
    """Expose semantically distinct slices of fused layer matrices."""
    prefix = f"blocks.{layer}."
    qkv_weight = state[prefix + "attention.qkv_turn.weight"].chunk(3, dim=0)
    qkv_bias = state[prefix + "attention.qkv_turn.bias"].chunk(3, dim=0)
    gate_value_weight = state[prefix + "mlp.gate_value.weight"].chunk(2, dim=0)
    gate_value_bias = state[prefix + "mlp.gate_value.bias"].chunk(2, dim=0)
    return {
        "attention.q_turn.weight": qkv_weight[0],
        "attention.k_turn.weight": qkv_weight[1],
        "attention.v_turn.weight": qkv_weight[2],
        "attention.q_turn.bias": qkv_bias[0],
        "attention.k_turn.bias": qkv_bias[1],
        "attention.v_turn.bias": qkv_bias[2],
        "attention.oriented_payload.weight": state[
            prefix + "attention.oriented_real_value.weight"
        ],
        "attention.phase_write.weight": state[prefix + "attention.output.weight"],
        "mlp.gate.weight": gate_value_weight[0],
        "mlp.value.weight": gate_value_weight[1],
        "mlp.gate.bias": gate_value_bias[0],
        "mlp.value.bias": gate_value_bias[1],
        "mlp.phase_write.weight": state[prefix + "mlp.output.weight"],
    }


def analyze(reference_path: Path, current_path: Path) -> dict[str, Any]:
    reference_step, reference = load_state(reference_path)
    current_step, current = load_state(current_path)
    layers: dict[str, dict[str, dict[str, float | int]]] = {}
    layer = 0
    while f"blocks.{layer}.attention.qkv_turn.weight" in current:
        current_components = split_components(current, layer)
        reference_components = split_components(reference, layer)
        layers[str(layer)] = {
            name: linear_summary(values, reference_components[name])
            for name, values in current_components.items()
        }
        layer += 1
    phase_name = "decoder.phase_prototypes"
    scale_name = "decoder.phase_logit_scale"
    return {
        "architecture_key": ARCHITECTURE_KEY,
        "reference_checkpoint": str(reference_path),
        "reference_step": reference_step,
        "current_checkpoint": str(current_path),
        "current_step": current_step,
        "parameter_geometry": {
            "blocks": "euclidean weights; selected outputs denote tangent angles",
            "decoder.phase_prototypes": "S1 angles",
            "decoder.phase_logit_scale": "real scalar gain",
            "input_embedding.*": "fixed buffers, not parameters",
        },
        "layers": layers,
        "decoder_phase_prototypes": circular_summary(
            current[phase_name], reference[phase_name]
        ),
        "decoder_phase_logit_scale": linear_summary(
            current[scale_name], reference[scale_name]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    report = analyze(arguments.reference, arguments.current)
    rendered = json.dumps(report, indent=2) + "\n"
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
