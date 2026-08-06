"""Shared typed boundary for checkpointable byte language models."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .geometry import DecoderLogits, ResidualLayout


class FixedBitPhaseCoordinates(NamedTuple):
    """Eight phase coordinates plus the set-bit representative in each slot."""

    radians: Tensor
    set_bit_radians: Tensor


BytePrediction = DecoderLogits | FixedBitPhaseCoordinates


class ObjectiveMeasurement(NamedTuple):
    """Differentiable objective and named scalar observations of it."""

    loss: Tensor
    metrics: dict[str, Tensor]


def shortest_arc_distance(left: Tensor, right: Tensor) -> Tensor:
    """Unsigned length of the shorter arc between two angles."""
    remainder = torch.remainder(torch.abs(left.float() - right.float()), math.tau)
    return torch.minimum(remainder, math.tau - remainder)


def fixed_bit_targets(targets: Tensor, set_bit_radians: Tensor) -> Tensor:
    """Encode little-endian byte bits in eight independently specified slots."""
    if set_bit_radians.shape != (8,):
        raise ValueError("fixed bit phase code must specify exactly eight slots")
    lane = torch.arange(8, device=targets.device, dtype=torch.int64)
    bits = torch.bitwise_and(
        torch.bitwise_right_shift(targets.to(torch.int64)[..., None], lane), 1
    )
    return bits.float() * set_bit_radians.to(device=targets.device, dtype=torch.float32)


def measure_prediction(
    prediction: BytePrediction, targets: Tensor
) -> ObjectiveMeasurement:
    """Apply the measurement law carried by the prediction's explicit type."""
    if isinstance(prediction, DecoderLogits):
        loss = F.cross_entropy(prediction.total.flatten(0, 1), targets.flatten())
        return ObjectiveMeasurement(
            loss,
            {
                "bpb": loss.float() / math.log(2.0),
                "logits/phase_rms": prediction.phase.float().square().mean().sqrt(),
                "logits/scalar_rms": prediction.scalar.float().square().mean().sqrt(),
            },
        )

    predicted = prediction.radians.float()
    set_bit_radians = prediction.set_bit_radians.float()
    target = fixed_bit_targets(targets, set_bit_radians)
    if predicted.shape != target.shape:
        raise ValueError(
            f"fixed bit prediction shape {predicted.shape} differs from {target.shape}"
        )
    distance = shortest_arc_distance(predicted, target)
    zero = torch.zeros_like(set_bit_radians)
    code_separation = shortest_arc_distance(zero, set_bit_radians)
    normalized_distance = distance / code_separation
    soft_hamming_per_byte = normalized_distance.sum(dim=-1)

    zero = torch.zeros_like(predicted)
    set_bit = set_bit_radians.to(device=predicted.device, dtype=predicted.dtype)
    predicted_bit_is_one = shortest_arc_distance(
        predicted, set_bit
    ) < shortest_arc_distance(predicted, zero)
    target_bit_is_one = target.bool()
    incorrect_bit = predicted_bit_is_one != target_bit_is_one
    return ObjectiveMeasurement(
        soft_hamming_per_byte.mean(),
        {
            "distance/soft_hamming": soft_hamming_per_byte.mean(),
            "distance/hard_hamming": incorrect_bit.sum(dim=-1).float().mean(),
            "distance/bit_error_rate": incorrect_bit.float().mean(),
            "distance/exact_byte_accuracy": (~incorrect_bit.any(dim=-1)).float().mean(),
            "distance/mean_short_arc_radians": distance.mean(),
        },
    )


class ByteLanguageModel(nn.Module, ABC):
    """Minimal model law required by the shared byte-LM trainer."""

    layout: ResidualLayout

    @abstractmethod
    def forward(
        self, tokens: Tensor, position: Tensor, document: Tensor
    ) -> BytePrediction:
        raise NotImplementedError

    @abstractmethod
    def retract_phase_parameters_(self) -> None:
        raise NotImplementedError
