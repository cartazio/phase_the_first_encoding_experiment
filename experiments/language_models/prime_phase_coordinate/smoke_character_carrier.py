"""Executable structural checks for the direct character-convolution carrier.

Author: Carter Schonwald
"""

from __future__ import annotations

import json
import math

import torch

from phase_the_first.byte_language_model import shortest_arc_distance
from phase_the_first.character_convolution import (
    ATTENTION_HEADS,
    CONVOLVED_PER_HEAD,
    DIRECT_PER_HEAD,
    HEAD_KERNELS,
    MODEL_LAYERS,
    PHASES_PER_HEAD,
    RESIDUAL_PHASES,
    DirectCharacterConvolutionCarrier,
)
from phase_the_first.geometry import Phase

FLOAT32_PHASE_TOLERANCE = 1.0e-4


def _direct_lanes(carrier: torch.Tensor) -> torch.Tensor:
    heads: list[torch.Tensor] = []
    for head, direct_count in enumerate(DIRECT_PER_HEAD):
        heads.append(carrier[..., head, :direct_count])
    return torch.cat(heads, dim=-1)


def main() -> None:
    generator = torch.Generator().manual_seed(0xD06E7)
    residual = Phase(
        math.tau * torch.rand(2, 3, RESIDUAL_PHASES, generator=generator) - math.pi
    )
    integer_turns = torch.randint(
        -3,
        4,
        residual.radians.shape,
        generator=generator,
        dtype=torch.int64,
    )
    gauge_turn = torch.tensor(0.371, dtype=torch.float32)
    quotient_max = 0.0
    covariance_max = 0.0
    covered_centers: set[int] = set()

    for layer_index in range(MODEL_LAYERS):
        module = DirectCharacterConvolutionCarrier(layer_index)
        base = module(residual).radians
        if base.shape != (2, 3, ATTENTION_HEADS, PHASES_PER_HEAD):
            raise AssertionError(f"unexpected carrier shape {base.shape}")

        recovered_direct = _direct_lanes(base)
        expected_direct = residual.radians.index_select(-1, module.direct_indices)
        if not torch.equal(recovered_direct, expected_direct):
            raise AssertionError(
                "direct carrier lanes did not preserve residual phases"
            )

        shifted = Phase(residual.radians + math.tau * integer_turns)
        quotient_distance = shortest_arc_distance(module(shifted).radians, base)
        quotient_max = max(quotient_max, float(quotient_distance.max()))

        gauge_shifted = module(Phase(residual.radians + gauge_turn)).radians
        covariance_distance = shortest_arc_distance(gauge_shifted, base + gauge_turn)
        covariance_max = max(covariance_max, float(covariance_distance.max()))
        covered_centers.update(
            int(value.item()) for value in module.convolution_indices[:, 2]
        )

    nonzero_taps = [
        sum(coefficient != 0 for coefficient in row) for row in HEAD_KERNELS
    ]
    if set(nonzero_taps) != {3, 5}:
        raise AssertionError("character kernels must contain three or five active taps")
    if any(sum(row) != 1 for row in HEAD_KERNELS):
        raise AssertionError("character kernels must preserve global phase covariance")
    if any(
        direct + convolved != PHASES_PER_HEAD
        for direct, convolved in zip(DIRECT_PER_HEAD, CONVOLVED_PER_HEAD, strict=True)
    ):
        raise AssertionError("head allocations must pack exactly 37 phases")
    if quotient_max > FLOAT32_PHASE_TOLERANCE:
        raise AssertionError(f"quotient error {quotient_max} exceeds tolerance")
    if covariance_max > FLOAT32_PHASE_TOLERANCE:
        raise AssertionError(
            f"gauge covariance error {covariance_max} exceeds tolerance"
        )
    if len(covered_centers) != RESIDUAL_PHASES:
        raise AssertionError(
            f"layer rotations cover {len(covered_centers)} of {RESIDUAL_PHASES} centers"
        )

    print(
        json.dumps(
            {
                "attention_shape": [ATTENTION_HEADS, PHASES_PER_HEAD],
                "convolution_taps": sorted(set(nonzero_taps)),
                "covered_centers": len(covered_centers),
                "gauge_covariance_max_radians": covariance_max,
                "quotient_max_radians": quotient_max,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
