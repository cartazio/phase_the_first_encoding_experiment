"""Deterministic phase-code and coordinate-packing functions.

Author: Carter Schonwald
Provenance: extracted without semantic changes from ``phase_scalar_hybrid.py``
at Git commit ``88ac608``.
"""

from __future__ import annotations

import hashlib
import math
from typing import cast

import torch
from torch import Tensor

from .geometry import chordal_distance_matrix, phase_lift


def greedy_farthest_code(candidates: Tensor, code_count: int, first: int) -> Tensor:
    if code_count > candidates.shape[0]:
        raise ValueError("code count exceeds candidate count")
    lifted = phase_lift(candidates)
    chosen = torch.empty(code_count, dtype=torch.long)
    minimum_squared_distance = torch.full((candidates.shape[0],), float("inf"))
    index = int(first)
    for code_index in range(code_count):
        chosen[code_index] = index
        similarity = lifted @ lifted[index]
        squared_distance = (2.0 - 2.0 * similarity).clamp_min(0.0)
        minimum_squared_distance = torch.minimum(
            minimum_squared_distance, squared_distance
        )
        minimum_squared_distance[chosen[: code_index + 1]] = -1.0
        index = int(torch.argmax(minimum_squared_distance))
    return candidates[chosen].contiguous()


def gauge_hemisphere_maximin_codebook(
    code_count: int,
    dimensions: int,
    seed: int,
    candidate_factor: int,
    margin: float,
    *,
    maximum_draw_batches: int = 128,
) -> Tensor:
    """Deterministic greedy-farthest code on a gauge-facing torus hemisphere."""
    if dimensions < 1 or code_count < 2:
        raise ValueError("packing needs positive dimensions and at least two codes")
    if candidate_factor < 2:
        raise ValueError("packing candidate factor must be at least two")
    if not 0.0 <= margin < 1.0:
        raise ValueError("hemisphere margin must lie in [0, 1)")
    if maximum_draw_batches < 1:
        raise ValueError("maximum draw batches must be positive")
    candidate_count = code_count * candidate_factor
    generator = torch.Generator(device="cpu").manual_seed(seed)
    accepted: list[Tensor] = []
    accepted_count = 0
    for _ in range(maximum_draw_batches):
        if accepted_count >= candidate_count:
            break
        draw_count = max(1024, 3 * (candidate_count - accepted_count))
        angles = (
            torch.rand(draw_count, dimensions, generator=generator) * math.tau - math.pi
        )
        gauge_alignment = torch.cos(angles).mean(dim=-1)
        remaining = candidate_count - accepted_count
        batch = angles[gauge_alignment >= margin][:remaining]
        if batch.shape[0]:
            accepted.append(batch)
        accepted_count += batch.shape[0]
    if accepted_count < candidate_count:
        raise RuntimeError(
            "gauge-hemisphere packing rejected too many candidates: "
            f"accepted {accepted_count}/{candidate_count} after "
            f"{maximum_draw_batches} batches (dimensions={dimensions}, margin={margin})"
        )
    candidates = torch.cat(accepted, dim=0)[:candidate_count]
    alignment = torch.cos(candidates).mean(dim=-1)
    first = int(torch.argmin(alignment))
    return greedy_farthest_code(candidates, code_count, first)


def centered_arc_maximin_codebook(
    code_count: int,
    dimensions: int,
    seed: int,
    candidate_factor: int,
    arc_width: float,
) -> Tensor:
    if not 0.0 < arc_width <= math.tau:
        raise ValueError("arc width must lie in (0, 2 pi]")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    candidates = (
        torch.rand(code_count * candidate_factor, dimensions, generator=generator) - 0.5
    ) * arc_width
    first = int(torch.argmax(candidates.square().sum(dim=-1)))
    return greedy_farthest_code(candidates, code_count, first)


def centered_radix_document_codebook(
    code_count: int,
    dimensions: int,
    arc_width: float,
    *,
    radix: int = 4,
) -> Tensor:
    """Encode exact document IDs as compact phase digits plus parity lanes."""
    if code_count < 1 or dimensions < 1:
        raise ValueError("document codebook needs positive counts and dimensions")
    if radix < 2:
        raise ValueError("document codebook radix must be at least two")
    if not 0.0 < arc_width <= math.tau:
        raise ValueError("arc width must lie in (0, 2 pi]")
    information_dimensions = 0
    capacity = 1
    while capacity < code_count:
        capacity *= radix
        information_dimensions += 1
    if information_dimensions > dimensions:
        raise ValueError(
            f"{dimensions} base-{radix} lanes cannot encode {code_count} documents"
        )
    index = torch.arange(code_count, dtype=torch.int64)
    powers = radix ** torch.arange(information_dimensions, dtype=torch.int64)
    digits = index[:, None].floor_divide(powers[None, :]).remainder(radix)
    if information_dimensions < dimensions:
        parity_lanes: list[Tensor] = []
        digit_index = torch.arange(information_dimensions, dtype=torch.int64)
        for lane in range(dimensions - information_dimensions):
            coefficients = (digit_index + 2 * lane + 1).remainder(radix - 1) + 1
            parity_lanes.append((digits * coefficients).sum(dim=-1).remainder(radix))
        digits = torch.cat((digits, torch.stack(parity_lanes, dim=-1)), dim=-1)
    phase_cell = (digits.to(torch.float32) + 0.5) / radix
    return (phase_cell - 0.5) * arc_width


def tensor_content_hash(tensor: Tensor) -> str:
    octets = cast(
        list[int],
        tensor.detach().cpu().contiguous().view(torch.uint8).flatten().tolist(),
    )
    payload = bytes(octets)
    return hashlib.sha3_256(payload).hexdigest()


def minimum_off_diagonal_distance(angles: Tensor) -> float:
    distance = chordal_distance_matrix(angles)
    distance.fill_diagonal_(float("inf"))
    return float(distance.min())


def centered_modular_arc(index: Tensor, periods: Tensor, arc_width: float) -> Tensor:
    phase_cell = index[..., None].remainder(periods) / periods
    return (phase_cell - 0.5) * arc_width
