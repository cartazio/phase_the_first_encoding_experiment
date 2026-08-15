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


class OrthogonalRayBitCoordinates(NamedTuple):
    """Eight phases decoded against two orthogonal rays per bit."""

    radians: Tensor
    zero_ray_radians: Tensor
    one_ray_radians: Tensor


BytePrediction = DecoderLogits | FixedBitPhaseCoordinates | OrthogonalRayBitCoordinates


class ObjectiveMeasurement(NamedTuple):
    """Differentiable objective and named scalar observations of it."""

    loss: Tensor
    metrics: dict[str, Tensor]


def shortest_arc_distance(left: Tensor, right: Tensor) -> Tensor:
    """Unsigned length of the shorter arc between two angles."""
    remainder = torch.remainder(torch.abs(left - right), math.tau)
    return torch.minimum(remainder, math.tau - remainder)


def byte_bits(targets: Tensor) -> Tensor:
    """Expand bytes into eight little-endian binary coordinates."""
    lane = torch.arange(8, device=targets.device, dtype=torch.int64)
    return torch.bitwise_and(
        torch.bitwise_right_shift(targets.to(torch.int64)[..., None], lane), 1
    )


def binary_phase_targets(
    targets: Tensor,
    zero_bit_radians: Tensor,
    one_bit_radians: Tensor,
) -> Tensor:
    """Encode byte bits using explicit zero and one representatives."""
    if zero_bit_radians.shape != (8,) or one_bit_radians.shape != (8,):
        raise ValueError("binary phase code must specify exactly eight slots")
    bits = byte_bits(targets).bool()
    zero = zero_bit_radians.to(device=targets.device, dtype=torch.float32)
    one = one_bit_radians.to(device=targets.device, dtype=torch.float32)
    return torch.where(bits, one, zero)


def fixed_bit_targets(targets: Tensor, set_bit_radians: Tensor) -> Tensor:
    """Encode bits with zero angle as zero and explicit set-bit phases."""
    return binary_phase_targets(
        targets, torch.zeros_like(set_bit_radians), set_bit_radians
    )


def projective_ray_distance(left: Tensor, right: Tensor) -> Tensor:
    """Unoriented angular distance after identifying antipodal vectors."""
    oriented = shortest_arc_distance(left, right)
    return torch.minimum(oriented, math.pi - oriented)


def measure_orthogonal_ray_prediction(
    prediction: OrthogonalRayBitCoordinates, targets: Tensor
) -> ObjectiveMeasurement:
    """Measure the intrinsic Bernoulli distribution induced by orthogonal ray projection."""
    predicted = prediction.radians.float()
    zero_ray = prediction.zero_ray_radians.float()
    one_ray = prediction.one_ray_radians.float()
    target_bits = byte_bits(targets).to(torch.int64)
    squared_projections = torch.stack(
        (
            torch.cos(predicted - zero_ray).square(),
            torch.cos(predicted - one_ray).square(),
        ),
        dim=-1,
    )
    probabilities = squared_projections / squared_projections.sum(dim=-1, keepdim=True)
    correct_probability = probabilities.gather(
        dim=-1, index=target_bits[..., None]
    ).squeeze(-1)
    finite_probability = correct_probability.clamp_min(
        torch.finfo(correct_probability.dtype).tiny
    )
    nll_per_byte = -torch.log(finite_probability).sum(dim=-1)
    loss = nll_per_byte.mean()

    target = binary_phase_targets(targets, zero_ray, one_ray)
    distance = projective_ray_distance(predicted, target)
    code_separation = projective_ray_distance(zero_ray, one_ray)
    soft_hamming_per_byte = (distance / code_separation).sum(dim=-1)
    predicted_bits = probabilities[..., 1] > probabilities[..., 0]
    incorrect_bit = predicted_bits != target_bits.bool()
    return ObjectiveMeasurement(
        loss,
        {
            "bpb": loss / math.log(2.0),
            "byte_perplexity": torch.exp(loss),
            "distance/soft_hamming": soft_hamming_per_byte.mean(),
            "distance/hard_hamming": incorrect_bit.sum(dim=-1).float().mean(),
            "distance/bit_error_rate": incorrect_bit.float().mean(),
            "distance/exact_byte_accuracy": (~incorrect_bit.any(dim=-1)).float().mean(),
            "distance/mean_projective_radians": distance.mean(),
        },
    )


def measure_prediction(
    prediction: BytePrediction, targets: Tensor
) -> ObjectiveMeasurement:
    """Apply the measurement function carried by the prediction's explicit type."""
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

    if isinstance(prediction, OrthogonalRayBitCoordinates):
        return measure_orthogonal_ray_prediction(prediction, targets)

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
    """Minimal model interface required by the shared byte-LM trainer."""

    layout: ResidualLayout

    @abstractmethod
    def forward(
        self, tokens: Tensor, position: Tensor, document: Tensor
    ) -> BytePrediction:
        raise NotImplementedError

    @abstractmethod
    def retract_phase_parameters_(self) -> None:
        raise NotImplementedError

    @torch.no_grad()
    def project_parameters_(self) -> None:
        """Return constrained parameters to their declared manifolds/supports."""
        self.retract_phase_parameters_()

    def diagnostic_metrics(self) -> dict[str, float]:
        """Optional cheap model-native measurements recorded at heartbeats."""
        return {}
