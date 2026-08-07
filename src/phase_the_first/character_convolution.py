"""Direct-plus-convolved phase carriers for prime-width attention.

The carrier preserves every residual phase exactly once and appends small integer
characters.  It is an injective torus embedding, not a learned compression.

Author: Carter Schonwald
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn

from .geometry import Phase, retract_phase

RESIDUAL_PHASES = 263
ATTENTION_HEADS = 13
PHASES_PER_HEAD = 37
ATTENTION_PHASES = ATTENTION_HEADS * PHASES_PER_HEAD
CONVOLVED_PHASES = ATTENTION_PHASES - RESIDUAL_PHASES
MODEL_LAYERS = 11

DIRECT_PER_HEAD = (21, 21, 21) + (20,) * 10
CONVOLVED_PER_HEAD = (16, 16, 16) + (17,) * 10

# Tap dilation, not sequence stride. Every value is invertible modulo prime 263.
HEAD_DILATIONS = (1, 2, 3, 5, 7, 11, 17, 23, 31, 43, 61, 89, 127)
LAYER_PERMUTATION_STRIDES = (1, 2, 3, 5, 7, 11, 17, 23, 31, 43, 61)

# Three- and five-tap integer characters. Every row is primitive and sums to one,
# so a global phase rotation produces the same global rotation at the output.
HEAD_KERNELS = (
    (0, 1, 1, -1, 0),
    (0, -1, 1, 1, 0),
    (0, 2, -2, 1, 0),
    (0, 1, -2, 2, 0),
    (0, -2, 2, 1, 0),
    (0, 1, 2, -2, 0),
    (1, 1, 1, -1, -1),
    (-1, 1, 1, 1, -1),
    (-1, -1, 1, 1, 1),
    (1, -1, 1, -1, 1),
    (2, -1, 1, -2, 1),
    (1, -2, 1, -1, 2),
    (-2, 1, 1, 2, -1),
)


def _require_total(values: Sequence[int], expected: int, name: str) -> None:
    if len(values) != ATTENTION_HEADS:
        raise ValueError(f"{name} must specify one value per attention head")
    if sum(values) != expected:
        raise ValueError(f"{name} must sum to {expected}")


def _layer_permutation(layer_index: int) -> Tensor:
    if not 0 <= layer_index < MODEL_LAYERS:
        raise ValueError(f"layer index must lie in 0..{MODEL_LAYERS - 1}")
    stride = LAYER_PERMUTATION_STRIDES[layer_index]
    if math.gcd(stride, RESIDUAL_PHASES) != 1:
        raise ValueError("layer permutation stride must be invertible")
    offset = (layer_index * PHASES_PER_HEAD) % RESIDUAL_PHASES
    coordinate = torch.arange(RESIDUAL_PHASES, dtype=torch.int64)
    permutation = torch.remainder(coordinate * stride + offset, RESIDUAL_PHASES)
    if permutation.unique().numel() != RESIDUAL_PHASES:
        raise ValueError("layer coordinate permutation is not injective")
    return permutation


def _convolution_geometry(layer_index: int) -> tuple[Tensor, Tensor]:
    permutation = _layer_permutation(layer_index)
    centers = permutation[:CONVOLVED_PHASES]
    tap_offsets = torch.arange(-2, 3, dtype=torch.int64)
    index_rows: list[Tensor] = []
    coefficient_rows: list[Tensor] = []
    center_offset = 0
    for head, count in enumerate(CONVOLVED_PER_HEAD):
        dilation = HEAD_DILATIONS[head]
        head_centers = centers[center_offset : center_offset + count]
        head_indices = torch.remainder(
            head_centers[:, None] + dilation * tap_offsets[None, :],
            RESIDUAL_PHASES,
        )
        kernel = torch.tensor(HEAD_KERNELS[head], dtype=torch.int64)
        index_rows.append(head_indices)
        coefficient_rows.append(kernel.expand(count, -1))
        center_offset += count
    indices = torch.cat(index_rows, dim=0)
    coefficients = torch.cat(coefficient_rows, dim=0)
    if indices.shape != (CONVOLVED_PHASES, 5):
        raise ValueError("convolution index geometry has the wrong shape")
    if not bool((coefficients.sum(dim=-1) == 1).all()):
        raise ValueError("every character kernel must preserve global phase covariance")
    return indices, coefficients


class DirectCharacterConvolutionCarrier(nn.Module):
    """Embed `Phase[..., 263]` as direct plus small-character head phases."""

    direct_indices: Tensor
    convolution_indices: Tensor
    convolution_coefficients: Tensor

    def __init__(self, layer_index: int) -> None:
        super().__init__()
        _require_total(DIRECT_PER_HEAD, RESIDUAL_PHASES, "direct head allocation")
        _require_total(
            CONVOLVED_PER_HEAD, CONVOLVED_PHASES, "convolved head allocation"
        )
        if len(HEAD_DILATIONS) != ATTENTION_HEADS:
            raise ValueError("head dilation table must cover every head")
        if len(HEAD_KERNELS) != ATTENTION_HEADS:
            raise ValueError("character kernel table must cover every head")
        direct_indices = _layer_permutation(layer_index)
        convolution_indices, convolution_coefficients = _convolution_geometry(
            layer_index
        )
        self.register_buffer("direct_indices", direct_indices, persistent=True)
        self.register_buffer(
            "convolution_indices", convolution_indices, persistent=True
        )
        self.register_buffer(
            "convolution_coefficients",
            convolution_coefficients,
            persistent=True,
        )

    def forward(self, residual: Phase) -> Phase:
        radians = residual.radians.float()
        if radians.shape[-1] != RESIDUAL_PHASES:
            raise ValueError(f"carrier requires exactly {RESIDUAL_PHASES} phases")
        direct = radians.index_select(-1, self.direct_indices)
        selected = radians[..., self.convolution_indices]
        coefficient = self.convolution_coefficients.to(dtype=torch.float32)
        convolved = retract_phase(Phase((selected * coefficient).sum(dim=-1))).radians

        heads: list[Tensor] = []
        direct_offset = 0
        convolved_offset = 0
        for direct_count, convolved_count in zip(
            DIRECT_PER_HEAD, CONVOLVED_PER_HEAD, strict=True
        ):
            direct_head = direct[..., direct_offset : direct_offset + direct_count]
            convolved_head = convolved[
                ..., convolved_offset : convolved_offset + convolved_count
            ]
            heads.append(torch.cat((direct_head, convolved_head), dim=-1))
            direct_offset += direct_count
            convolved_offset += convolved_count
        carrier = torch.stack(heads, dim=-2)
        if carrier.shape[-2:] != (ATTENTION_HEADS, PHASES_PER_HEAD):
            raise ValueError(
                "packed carrier does not match the attention head geometry"
            )
        return Phase(carrier)
