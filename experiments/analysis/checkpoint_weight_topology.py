#!/usr/bin/env python3
"""Inspect learned weight geometry and thresholded mixer topology.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple, cast

import torch
from torch import Tensor


class Distribution(NamedTuple):
    element_count: int
    mean: float
    standard_deviation: float
    absolute_median: float
    absolute_p90: float
    absolute_p99: float
    absolute_maximum: float
    fraction_below_1e_3: float
    fraction_below_1e_2: float


class CircularDistribution(NamedTuple):
    element_count: int
    mean_angle: float
    resultant: float
    circular_standard_deviation: float


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--edge-fractions",
        default="0.0005,0.001,0.002,0.005,0.01,0.02,0.05",
        help="comma-separated fractions of strongest channel edges to retain",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="aggregate SCC results by mixer family instead of emitting every layer",
    )
    return parser.parse_args()


def distribution(values: Tensor) -> Distribution:
    flat = values.detach().float().flatten()
    absolute = flat.abs()
    return Distribution(
        element_count=flat.numel(),
        mean=flat.mean().item(),
        standard_deviation=flat.std(unbiased=False).item(),
        absolute_median=absolute.quantile(0.5).item(),
        absolute_p90=absolute.quantile(0.9).item(),
        absolute_p99=absolute.quantile(0.99).item(),
        absolute_maximum=absolute.max().item(),
        fraction_below_1e_3=(absolute < 1.0e-3).float().mean().item(),
        fraction_below_1e_2=(absolute < 1.0e-2).float().mean().item(),
    )


def circular_distribution(values: Tensor) -> CircularDistribution:
    flat = values.detach().float().flatten()
    mean_cosine = flat.cos().mean()
    mean_sine = flat.sin().mean()
    resultant = torch.hypot(mean_cosine, mean_sine).item()
    return CircularDistribution(
        element_count=flat.numel(),
        mean_angle=math.atan2(mean_sine.item(), mean_cosine.item()),
        resultant=resultant,
        circular_standard_deviation=math.sqrt(
            max(
                0.0,
                -2.0 * math.log(max(resultant, torch.finfo(torch.float32).tiny)),
            )
        ),
    )


def parameter_family(name: str) -> str | None:
    if ".amplitudes.values" in name:
        return "compact_amplitude"
    if ".phase_offsets.values" in name:
        return "phase_angle"
    if name.endswith(".weight"):
        return "euclidean_weight"
    if name.endswith(".bias"):
        return "scalar_bias"
    return None


def layer_number(name: str) -> int | None:
    match = re.match(r"blocks\.(\d+)\.", name)
    return None if match is None else int(match.group(1))


def paired_channel_strength(weight: Tensor) -> Tensor:
    """Collapse cosine/sine input columns into one phase-channel edge strength."""
    if weight.ndim != 2 or weight.shape[1] % 2:
        raise ValueError(
            f"expected an even-column matrix, received {tuple(weight.shape)}"
        )
    paired = weight.detach().float().reshape(weight.shape[0], -1, 2)
    return paired.square().sum(dim=-1).sqrt()


def strongly_connected_components(adjacency: Tensor) -> list[list[int]]:
    """Kosaraju SCCs for a small dense Boolean adjacency matrix."""
    size = adjacency.shape[0]
    dense = cast(list[list[bool]], adjacency.tolist())
    forward = [
        [neighbor for neighbor, connected in enumerate(row) if connected]
        for row in dense
    ]
    reverse: list[list[int]] = [[] for _ in range(size)]
    for source, targets in enumerate(forward):
        for target in targets:
            reverse[target].append(source)

    visited = [False] * size
    order: list[int] = []
    for root in range(size):
        if visited[root]:
            continue
        stack: list[tuple[int, bool]] = [(root, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
                continue
            if visited[node]:
                continue
            visited[node] = True
            stack.append((node, True))
            stack.extend(
                (neighbor, False) for neighbor in forward[node] if not visited[neighbor]
            )

    assigned = [False] * size
    components: list[list[int]] = []
    for root in reversed(order):
        if assigned[root]:
            continue
        component: list[int] = []
        component_stack = [root]
        assigned[root] = True
        while component_stack:
            node = component_stack.pop()
            component.append(node)
            for neighbor in reverse[node]:
                if not assigned[neighbor]:
                    assigned[neighbor] = True
                    component_stack.append(neighbor)
        components.append(component)
    return components


def topology_at_threshold(
    strength: Tensor, edge_fraction: float, threshold: Tensor
) -> dict[str, float | int]:
    if strength.shape[0] != strength.shape[1]:
        raise ValueError("SCC analysis requires a square channel-strength matrix")
    output_by_input = strength >= threshold
    adjacency = output_by_input.T.contiguous()
    components = strongly_connected_components(adjacency)
    component_sizes = sorted((len(component) for component in components), reverse=True)
    retained = strength[output_by_input]
    return {
        "requested_edge_fraction": edge_fraction,
        "actual_edge_fraction": output_by_input.float().mean().item(),
        "threshold": threshold.item(),
        "retained_l2_fraction": (
            retained.square().sum() / strength.square().sum()
        ).item(),
        "scc_count": len(components),
        "largest_scc": component_sizes[0],
        "largest_scc_fraction": component_sizes[0] / strength.shape[0],
        "singleton_sccs": sum(size == 1 for size in component_sizes),
    }


def topology_filtration(
    strength: Tensor, edge_fractions: tuple[float, ...]
) -> list[dict[str, float | int]]:
    ordered = strength.flatten().sort().values
    count = ordered.numel()
    return [
        topology_at_threshold(
            strength,
            fraction,
            ordered[min(count - 1, max(0, math.floor((1.0 - fraction) * count)))],
        )
        for fraction in edge_fractions
    ]


def mixer_strengths(state: dict[str, Tensor]) -> dict[str, Tensor]:
    mixers: dict[str, Tensor] = {}
    layers = sorted(
        {layer for name in state if (layer := layer_number(name)) is not None}
    )
    for layer in layers:
        prefix = f"blocks.{layer}.attention."
        qkv = state[f"{prefix}qkv_turn.weight"]
        for label, weight in zip(("query", "key", "value"), qkv.chunk(3, dim=0)):
            mixers[f"layer_{layer}/{label}"] = paired_channel_strength(weight)
        for label in ("oriented_real_value", "output"):
            mixers[f"layer_{layer}/{label}"] = paired_channel_strength(
                state[f"{prefix}{label}.weight"]
            )
    return mixers


def main() -> None:
    args = arguments()
    fractions = tuple(float(value) for value in args.edge_fractions.split(","))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state: dict[str, Tensor] = checkpoint["model"]

    family_values: dict[str, list[Tensor]] = defaultdict(list)
    layer_values: dict[str, list[Tensor]] = defaultdict(list)
    for name, value in state.items():
        family = parameter_family(name)
        if family is None:
            continue
        family_values[family].append(value)
        layer = layer_number(name)
        if layer is not None:
            layer_values[f"layer_{layer}/{family}"].append(value)

    distributions = {
        family: distribution(torch.cat([value.flatten() for value in values]))._asdict()
        for family, values in family_values.items()
        if family != "phase_angle"
    }
    distributions["phase_angle"] = circular_distribution(
        torch.cat([value.flatten() for value in family_values["phase_angle"]])
    )._asdict()
    per_layer = {
        label: (
            circular_distribution(
                torch.cat([value.flatten() for value in values])
            )._asdict()
            if label.endswith("/phase_angle")
            else distribution(
                torch.cat([value.flatten() for value in values])
            )._asdict()
        )
        for label, values in layer_values.items()
    }
    topology = {
        label: topology_filtration(strength, fractions)
        for label, strength in mixer_strengths(state).items()
    }
    if args.summary:
        buckets: dict[tuple[str, float], list[tuple[str, dict[str, float | int]]]] = (
            defaultdict(list)
        )
        for label, observations in topology.items():
            mixer = label.split("/", maxsplit=1)[1]
            for observation in observations:
                buckets[(mixer, float(observation["requested_edge_fraction"]))].append(
                    (label, observation)
                )
        topology_report: object = {
            f"{mixer}@{fraction:g}": {
                "mean_scc_count": sum(float(row["scc_count"]) for _, row in rows)
                / len(rows),
                "mean_largest_scc_fraction": sum(
                    float(row["largest_scc_fraction"]) for _, row in rows
                )
                / len(rows),
                "minimum_largest_scc_fraction": min(
                    float(row["largest_scc_fraction"]) for _, row in rows
                ),
                "minimum_largest_scc_layer": min(
                    rows, key=lambda item: float(item[1]["largest_scc_fraction"])
                )[0],
                "maximum_largest_scc_fraction": max(
                    float(row["largest_scc_fraction"]) for _, row in rows
                ),
                "maximum_largest_scc_layer": max(
                    rows, key=lambda item: float(item[1]["largest_scc_fraction"])
                )[0],
                "mean_retained_l2_fraction": sum(
                    float(row["retained_l2_fraction"]) for _, row in rows
                )
                / len(rows),
            }
            for (mixer, fraction), rows in sorted(buckets.items())
        }
    else:
        topology_report = topology
    print(
        json.dumps(
            {
                "checkpoint": str(args.checkpoint),
                "step": checkpoint["step"],
                "distribution_by_geometry": distributions,
                "distribution_by_layer_and_geometry": per_layer,
                "mixer_topology": topology_report,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
