#!/usr/bin/env python3
"""Standalone wall-clock experiment for a persistent polar-cone transformer.

The ``polar_native`` arm carries a typed homogeneous polar state through every
block.  Its magnitude is explicit and its phase is an S¹ ray which contracts
continuously into the unit disk at the cone apex.  Scalar angles are accepted
only when constructing coordinate rotations; the recurrent forward graph never
recovers an angle with inverse trigonometry.

The earlier real, paired-phase, coordinate-real, and plain-real arms remain as
controls.  Their checkpoints and semantics are intentionally unchanged.

Author: Carter Schonwald
Provenance: semantic-path continuation of
``experiments/phase_token_transformer/evil_polar_native_lm---draft-v1.py`` at
Git commit ``7e18a78f24ddf578b926a542d7431e01ab8474c6``. The paired-only ancestor
and intermediate polar checkpoint are indexed in ``experiments/HISTORY.md``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal, NamedTuple, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

Arm = Literal[
    "real",
    "phase",
    "coord_real",
    "plain_real",
    "polar_native",
    "polar_angle",
]


@dataclass(frozen=True)
class Config:
    arm: Arm = "phase"
    seed: int = 20260804
    steps: int = 10_000
    batch_size: int = 256
    sequence_length: int = 64
    layers: int = 8
    model_width: int = 256
    heads: int = 8
    mlp_ratio: int = 4
    mlp_width: int | None = None
    learning_rate: float = 3.0e-4
    min_learning_rate: float = 3.0e-5
    warmup_steps: int = 500
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 250
    eval_batches: int = 64
    checkpoint_interval: int = 1_000
    timing_warmup_updates: int = 3
    iid_validation_fraction: float = 0.05
    iid_validation_segments_per_document: int = 4
    score_test: bool = False
    compile_model: bool = True
    dtype: str = "bfloat16"
    polar_floor: float = 1.0e-4

    @property
    def targets_per_update(self) -> int:
        return self.batch_size * self.sequence_length

    @property
    def hidden_width(self) -> int:
        return self.mlp_width or self.model_width * self.mlp_ratio


class Span(NamedTuple):
    split: str
    start: int
    end: int
    document_id: str


class Segment(NamedTuple):
    start: int
    end: int
    document_index: int
    document_offset: int


class CorpusPartitions(NamedTuple):
    train: list[Segment]
    iid_validation: list[Segment]
    ood_validation: list[Segment]
    test: list[Segment]


def parse_spans(path: Path) -> list[Span]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        lines = (line for line in handle if not line.startswith("#"))
        rows = csv.reader(lines, delimiter="\t")
        return [Span(row[0], int(row[1]), int(row[2]), row[3]) for row in rows]


def whole_document_segment(span: Span, document_index: int) -> Segment:
    return Segment(span.start, span.end, document_index, 0)


def partition_corpus(
    spans: list[Span],
    sequence_length: int,
    validation_fraction: float,
    validation_segments_per_document: int,
) -> CorpusPartitions:
    """Carve guarded IID holdouts from every training document.

    Holdouts are spread evenly through each writing.  A sequence-length guard on
    both sides is excluded from training, so no training context or target can
    overlap an IID validation byte.
    """
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("IID validation fraction must be between zero and one half")
    if validation_segments_per_document < 1:
        raise ValueError("IID validation needs at least one segment per document")

    train: list[Segment] = []
    iid_validation: list[Segment] = []
    ood_validation: list[Segment] = []
    test: list[Segment] = []
    guard = sequence_length

    for document_index, span in enumerate(spans):
        if span.split == "val":
            ood_validation.append(whole_document_segment(span, document_index))
            continue
        if span.split == "test":
            test.append(whole_document_segment(span, document_index))
            continue
        if span.split != "train":
            raise ValueError(f"unknown corpus split {span.split!r}")

        document_length = span.end - span.start
        holdout_length = max(
            sequence_length + 1,
            int(
                document_length * validation_fraction / validation_segments_per_document
            ),
        )
        minimum_required = validation_segments_per_document * (
            holdout_length + 2 * guard
        )
        if document_length <= minimum_required:
            raise ValueError(
                f"training document {span.document_id} is too short for guarded holdouts"
            )

        holdouts: list[tuple[int, int]] = []
        for index in range(validation_segments_per_document):
            center = (
                (2 * index + 1)
                * document_length
                // (2 * validation_segments_per_document)
            )
            local_start = max(
                guard,
                min(
                    center - holdout_length // 2,
                    document_length - guard - holdout_length,
                ),
            )
            local_end = local_start + holdout_length
            holdouts.append((local_start, local_end))
            iid_validation.append(
                Segment(
                    span.start + local_start,
                    span.start + local_end,
                    document_index,
                    local_start,
                )
            )

        cursor = 0
        for local_start, local_end in holdouts:
            training_end = local_start - guard
            if training_end - cursor > sequence_length + 1:
                train.append(
                    Segment(
                        span.start + cursor,
                        span.start + training_end,
                        document_index,
                        cursor,
                    )
                )
            cursor = local_end + guard
        if document_length - cursor > sequence_length + 1:
            train.append(Segment(span.start + cursor, span.end, document_index, cursor))

    if not train or not iid_validation or not ood_validation or not test:
        raise ValueError("corpus partition is missing a required component")
    return CorpusPartitions(train, iid_validation, ood_validation, test)


class DocumentSampler:
    """Vectorized, source-aware sampler with the entire tiny corpus on the GPU."""

    def __init__(
        self,
        corpus: bytes,
        segments: list[Segment],
        label: str,
        sequence_length: int,
        device: torch.device,
        seed: int,
    ) -> None:
        if not segments:
            raise ValueError(f"no segments for {label!r}")
        documents = [
            torch.tensor(list(corpus[segment.start : segment.end]), dtype=torch.uint8)
            for segment in segments
        ]
        minimum = min(document.numel() for document in documents)
        if minimum <= sequence_length:
            raise ValueError(f"shortest {label} segment has only {minimum} bytes")
        maximum = max(document.numel() for document in documents)
        padded = torch.zeros((len(documents), maximum), dtype=torch.uint8)
        for index, document in enumerate(documents):
            padded[index, : document.numel()] = document
        self.documents = padded.to(device)
        self.lengths = torch.tensor([d.numel() for d in documents], device=device)
        self.global_document = torch.tensor(
            [segment.document_index for segment in segments], device=device
        )
        self.document_offset = torch.tensor(
            [segment.document_offset for segment in segments], device=device
        )
        available = self.lengths - sequence_length - 1
        self.segment_probability = available / available.sum()
        self.segment_count = len(documents)
        self.sequence_length = sequence_length
        self.device = device
        self.seed = seed
        self.generator = torch.Generator(device=device).manual_seed(seed)

    def sample(self, batch_size: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        segment = torch.multinomial(
            self.segment_probability,
            batch_size,
            replacement=True,
            generator=self.generator,
        )
        available = self.lengths[segment] - self.sequence_length - 1
        unit = torch.rand(batch_size, generator=self.generator, device=self.device)
        start = torch.floor(unit * available).to(torch.long)
        offsets = torch.arange(self.sequence_length + 1, device=self.device)
        segment_position = start[:, None] + offsets[None, :]
        tokens = self.documents[segment[:, None], segment_position].to(torch.long)
        document_position = self.document_offset[segment, None] + segment_position
        return (
            tokens[:, :-1],
            tokens[:, 1:],
            document_position[:, :-1],
            self.global_document[segment],
        )


def pair_view(x: Tensor) -> Tensor:
    if x.shape[-1] % 2:
        raise ValueError("paired-real channels require an even final dimension")
    return cast(Tensor, x.unflatten(-1, (-1, 2)))


def rotate_pairs(x: Tensor, angle: Tensor) -> Tensor:
    """Rotate adjacent real pairs.  Zero stays zero; residual mixing may revive it."""
    pairs = pair_view(x)
    cosine = torch.cos(angle)
    sine = torch.sin(angle)
    real, imag = pairs.unbind(dim=-1)
    return torch.stack(
        (real * cosine - imag * sine, real * sine + imag * cosine), dim=-1
    ).flatten(-2)


class PhaseRay(NamedTuple):
    """An S¹ group element represented by its cosine and sine coordinates."""

    cosine: Tensor
    sine: Tensor

    @classmethod
    def from_angle(cls, angle: Tensor) -> PhaseRay:
        return cls(angle.cos(), angle.sin())

    @classmethod
    def from_components(
        cls,
        cosine: Tensor,
        sine: Tensor,
        *,
        floor: float | Tensor,
    ) -> PhaseRay:
        squared_norm = cosine.square() + sine.square()
        chart_floor = torch.as_tensor(floor, dtype=cosine.dtype, device=cosine.device)
        active = squared_norm > chart_floor.square()
        inverse_norm = torch.rsqrt(torch.clamp_min(squared_norm, chart_floor.square()))
        normalized_cosine = cosine * inverse_norm
        normalized_sine = sine * inverse_norm
        return cls(
            torch.where(active, normalized_cosine, torch.ones_like(cosine)),
            torch.where(active, normalized_sine, torch.zeros_like(sine)),
        )

    @classmethod
    def identity_like(cls, tensor: Tensor) -> PhaseRay:
        return cls(torch.ones_like(tensor), torch.zeros_like(tensor))

    def to_pairs(self) -> Tensor:
        return torch.stack((self.cosine, self.sine), dim=-1)

    def compose(self, other: PhaseRay) -> PhaseRay:
        return PhaseRay(
            self.cosine * other.cosine - self.sine * other.sine,
            self.sine * other.cosine + self.cosine * other.sine,
        )

    def inverse(self) -> PhaseRay:
        return PhaseRay(self.cosine, -self.sine)

    def relative_to(self, reference: PhaseRay) -> PhaseRay:
        return reference.inverse().compose(self)


class PhaseDisk(NamedTuple):
    """Phase evidence in the closed unit disk; zero carries no direction."""

    cosine_evidence: Tensor
    sine_evidence: Tensor

    @classmethod
    def from_pairs(cls, pairs: Tensor) -> PhaseDisk:
        cosine_evidence, sine_evidence = pairs.unbind(dim=-1)
        return cls(cosine_evidence, sine_evidence)

    def to_pairs(self) -> Tensor:
        return torch.stack((self.cosine_evidence, self.sine_evidence), dim=-1)

    def evidence(self) -> Tensor:
        return cast(Tensor, torch.linalg.vector_norm(self.to_pairs(), dim=-1))

    def unit_ray(self, floor: float | Tensor) -> PhaseRay:
        return PhaseRay.from_components(
            self.cosine_evidence,
            self.sine_evidence,
            floor=floor,
        )

    def rotate(self, rotation: PhaseRay) -> PhaseDisk:
        return PhaseDisk(
            self.cosine_evidence * rotation.cosine - self.sine_evidence * rotation.sine,
            self.sine_evidence * rotation.cosine + self.cosine_evidence * rotation.sine,
        )


def phase_ray(angle: Tensor) -> PhaseRay:
    """Construct an S¹ value outside the recurrent hot path."""
    return PhaseRay.from_angle(angle)


class PolarConeState(NamedTuple):
    """Homogeneous chart for the pointed polar cone.

    Nonzero phase values live on S¹.  Within ``floor`` of the apex the phase
    ray contracts into the unit disk, so exact zero has no invented direction
    while ``to_pairs(from_pairs(z)) == z`` keeps the identity recovery Jacobian.
    """

    scale: Tensor
    phase: PhaseDisk
    floor: Tensor

    @classmethod
    def from_pairs(cls, pairs: Tensor, floor: float | Tensor) -> PolarConeState:
        if pairs.shape[-1] != 2:
            raise ValueError("polar pairs need a final dimension of two")
        geometry = (
            pairs.float() if pairs.dtype in (torch.float16, torch.bfloat16) else pairs
        )
        chart_floor = torch.as_tensor(
            floor, dtype=geometry.dtype, device=geometry.device
        )
        squared_radius = geometry.square().sum(dim=-1)
        scale = torch.sqrt(torch.clamp_min(squared_radius, chart_floor.square()))
        return cls(
            scale,
            PhaseDisk.from_pairs(geometry / scale[..., None]),
            chart_floor,
        )

    @classmethod
    def from_radius_and_ray(
        cls,
        radius: Tensor,
        ray: PhaseRay,
        floor: float | Tensor,
    ) -> PolarConeState:
        if ray.cosine.shape != radius.shape or ray.sine.shape != radius.shape:
            raise ValueError("phase ray shape must be radius shape plus a final pair")
        geometry_radius = (
            radius.float()
            if radius.dtype in (torch.float16, torch.bfloat16)
            else radius
        )
        geometry_cosine = ray.cosine.to(geometry_radius.dtype)
        geometry_sine = ray.sine.to(geometry_radius.dtype)
        chart_floor = torch.as_tensor(
            floor,
            dtype=geometry_radius.dtype,
            device=geometry_radius.device,
        )
        scale = torch.clamp_min(geometry_radius, chart_floor)
        evidence = geometry_radius / scale
        phase = PhaseDisk(geometry_cosine * evidence, geometry_sine * evidence)
        return cls(scale, phase, chart_floor)

    def to_pairs(self) -> Tensor:
        return self.scale[..., None] * self.phase.to_pairs()

    def radius(self) -> Tensor:
        return self.scale * self.phase.evidence()

    def phase_evidence(self) -> Tensor:
        return torch.clamp_max(self.phase.evidence(), 1.0)

    def unit_phase(self) -> PhaseRay:
        return self.phase.unit_ray(self.floor)

    def rotate(self, rotation: PhaseRay) -> PolarConeState:
        return PolarConeState(
            self.scale,
            self.phase.rotate(rotation),
            self.floor,
        )

    def add(self, other: PolarConeState) -> PolarConeState:
        floor = torch.maximum(self.floor, other.floor)
        return PolarConeState.from_pairs(self.to_pairs() + other.to_pairs(), floor)


class PolarLinear(nn.Module):
    """Complex-linear map whose input and output are polar-cone states."""

    def __init__(
        self,
        input_lanes: int,
        output_lanes: int,
        *,
        bias: bool,
        floor: float,
    ) -> None:
        super().__init__()
        self.input_lanes = input_lanes
        self.output_lanes = output_lanes
        self.floor = floor
        self.weight = nn.Parameter(torch.empty(output_lanes, input_lanes, 2))
        self.bias = nn.Parameter(torch.empty(output_lanes, 2)) if bias else None
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(2.0 * input_lanes))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, state: PolarConeState) -> PolarConeState:
        pairs = state.to_pairs()
        weight_cosine, weight_sine = self.weight.unbind(dim=-1)
        cosine_rows = torch.stack((weight_cosine, -weight_sine), dim=-1).flatten(-2)
        sine_rows = torch.stack((weight_sine, weight_cosine), dim=-1).flatten(-2)
        block_weight = torch.stack((cosine_rows, sine_rows), dim=1).flatten(0, 1)
        block_bias = self.bias.flatten() if self.bias is not None else None
        output_pairs = cast(
            Tensor,
            F.linear(
                pairs.flatten(-2),
                block_weight,
                block_bias,
            ).unflatten(-1, (self.output_lanes, 2)),
        )
        return PolarConeState.from_pairs(
            output_pairs,
            self.floor,
        )


class PhaseAngle(NamedTuple):
    """A literal polar phase coordinate in radians."""

    radians: Tensor

    @classmethod
    def identity_like(cls, tensor: Tensor) -> PhaseAngle:
        return cls(torch.zeros_like(tensor))

    def compose(self, other: PhaseAngle) -> PhaseAngle:
        return PhaseAngle(self.radians + other.radians)

    def inverse(self) -> PhaseAngle:
        return PhaseAngle(-self.radians)

    def relative_to(self, reference: PhaseAngle) -> PhaseAngle:
        return PhaseAngle(self.radians - reference.radians)


class PolarAngleState(NamedTuple):
    """Literal radius/phase state; component conversion is a kernel boundary."""

    radius: Tensor
    phase: PhaseAngle
    floor: float

    @classmethod
    def from_pairs(cls, pairs: Tensor, floor: float) -> PolarAngleState:
        if pairs.shape[-1] != 2:
            raise ValueError("polar pairs need a final dimension of two")
        geometry = (
            pairs.float() if pairs.dtype in (torch.float16, torch.bfloat16) else pairs
        )
        cosine_component, sine_component = geometry.unbind(dim=-1)
        radius = cast(Tensor, torch.linalg.vector_norm(geometry, dim=-1))
        active = radius > floor
        safe_cosine = torch.where(
            active, cosine_component, torch.ones_like(cosine_component)
        )
        safe_sine = torch.where(
            active, sine_component, torch.zeros_like(sine_component)
        )
        phase = torch.where(
            active,
            torch.atan2(safe_sine, safe_cosine),
            torch.zeros_like(radius),
        )
        return cls(radius, PhaseAngle(phase), floor)

    def to_pairs(self) -> Tensor:
        return self.radius[..., None] * torch.stack(
            (self.phase.radians.cos(), self.phase.radians.sin()),
            dim=-1,
        )

    def rotate(self, rotation: PhaseAngle) -> PolarAngleState:
        return PolarAngleState(self.radius, self.phase.compose(rotation), self.floor)

    def add(self, other: PolarAngleState) -> PolarAngleState:
        return PolarAngleState.from_pairs(
            self.to_pairs() + other.to_pairs(),
            max(self.floor, other.floor),
        )


class PolarAngleLinear(nn.Module):
    """Complex-linear block map over literal scalar-phase states."""

    def __init__(
        self,
        input_lanes: int,
        output_lanes: int,
        *,
        bias: bool,
        floor: float,
    ) -> None:
        super().__init__()
        self.output_lanes = output_lanes
        self.floor = floor
        self.weight = nn.Parameter(torch.empty(output_lanes, input_lanes, 2))
        self.bias = nn.Parameter(torch.empty(output_lanes, 2)) if bias else None
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(2.0 * input_lanes))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, state: PolarAngleState) -> PolarAngleState:
        weight_cosine, weight_sine = self.weight.unbind(dim=-1)
        cosine_rows = torch.stack((weight_cosine, -weight_sine), dim=-1).flatten(-2)
        sine_rows = torch.stack((weight_sine, weight_cosine), dim=-1).flatten(-2)
        block_weight = torch.stack((cosine_rows, sine_rows), dim=1).flatten(0, 1)
        block_bias = self.bias.flatten() if self.bias is not None else None
        output_pairs = cast(
            Tensor,
            F.linear(
                state.to_pairs().flatten(-2),
                block_weight,
                block_bias,
            ).unflatten(-1, (self.output_lanes, 2)),
        )
        return PolarAngleState.from_pairs(output_pairs, self.floor)


class PhaseCoordinates(nn.Module):
    """Nested sequence clocks plus a separately typed provenance clock."""

    period: Tensor
    document_coordinate: Tensor

    def __init__(self, pair_count: int, document_count: int) -> None:
        super().__init__()
        clocks = torch.tensor((16.0, 64.0, 256.0, 1024.0))
        assignment = torch.arange(pair_count) % clocks.numel()
        self.register_buffer("period", clocks[assignment])
        if document_count < 2:
            document_coordinate = torch.zeros(document_count)
        else:
            document_coordinate = torch.linspace(0.0, 0.5 * math.pi, document_count)
        self.register_buffer("document_coordinate", document_coordinate)

    def forward(self, position: Tensor, document: Tensor) -> Tensor:
        sequence_angle = math.tau * position[..., None] / self.period
        provenance_angle = self.document_coordinate[document]
        return sequence_angle + provenance_angle[:, None, None]


class PhaseRayCoordinates(nn.Module):
    """Finite coordinate clocks precomputed as S¹ rays.

    Construction pays the trigonometric cost once.  ``forward`` performs only
    modular indexing and phase-ray multiplication.
    """

    sequence_cosine: Tensor
    sequence_sine: Tensor
    document_cosine: Tensor
    document_sine: Tensor

    def __init__(self, lane_count: int, document_count: int) -> None:
        super().__init__()
        clocks = torch.tensor((16, 64, 256, 1024), dtype=torch.long)
        period = clocks[torch.arange(lane_count) % clocks.numel()]
        cycle_position = torch.arange(1024, dtype=torch.float32)
        sequence_angle = math.tau * cycle_position[:, None] / period[None, :]
        sequence_ray = phase_ray(sequence_angle)
        self.register_buffer("sequence_cosine", sequence_ray.cosine)
        self.register_buffer("sequence_sine", sequence_ray.sine)
        if document_count < 2:
            document_angle = torch.zeros(document_count)
        else:
            document_angle = torch.linspace(0.0, 0.5 * math.pi, document_count)
        document_ray = phase_ray(document_angle)
        self.register_buffer("document_cosine", document_ray.cosine)
        self.register_buffer("document_sine", document_ray.sine)

    def forward(self, position: Tensor, document: Tensor) -> PhaseRay:
        cycle = self.sequence_cosine.shape[0]
        index = position.remainder(cycle)
        sequence = PhaseRay(self.sequence_cosine[index], self.sequence_sine[index])
        provenance = PhaseRay(
            self.document_cosine[document][:, None, None],
            self.document_sine[document][:, None, None],
        )
        return sequence.compose(provenance)


class PhaseAngleCoordinates(nn.Module):
    """Sequence/provenance clocks emitted directly as scalar phase angles."""

    period: Tensor
    document_angle: Tensor

    def __init__(self, lane_count: int, document_count: int) -> None:
        super().__init__()
        clocks = torch.tensor((16.0, 64.0, 256.0, 1024.0))
        self.register_buffer(
            "period", clocks[torch.arange(lane_count) % clocks.numel()]
        )
        if document_count < 2:
            document_angle = torch.zeros(document_count)
        else:
            document_angle = torch.linspace(0.0, 0.5 * math.pi, document_count)
        self.register_buffer("document_angle", document_angle)

    def forward(self, position: Tensor, document: Tensor) -> PhaseAngle:
        clock_position = position[..., None].remainder(self.period)
        sequence = math.tau * clock_position / self.period
        provenance = self.document_angle[document][:, None, None]
        return PhaseAngle(sequence + provenance)


class CausalAttention(nn.Module):
    def __init__(self, config: Config, phase: bool, document_count: int) -> None:
        super().__init__()
        if config.model_width % config.heads:
            raise ValueError("model width must be divisible by head count")
        self.heads = config.heads
        self.head_width = config.model_width // config.heads
        if phase and self.head_width % 2:
            raise ValueError("phase attention needs an even head width")
        self.phase = phase
        self.qkv = nn.Linear(config.model_width, 3 * config.model_width, bias=False)
        self.output = nn.Linear(config.model_width, config.model_width, bias=False)
        self.coordinates = (
            PhaseCoordinates(self.head_width // 2, document_count) if phase else None
        )

    def forward(self, x: Tensor, position: Tensor, document: Tensor) -> Tensor:
        batch, length, width = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.heads, self.head_width)
        query, key, value = qkv.unbind(dim=2)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        if self.coordinates is not None:
            angle = self.coordinates(position, document)[:, None, :, :]
            query = rotate_pairs(query, angle)
            key = rotate_pairs(key, angle)
        attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        return self.output(attended.transpose(1, 2).reshape(batch, length, width))


class PhaseMLP(nn.Module):
    """A radius-conditioned phase turn followed by learned radial transport."""

    def __init__(self, width: int, hidden_width: int) -> None:
        super().__init__()
        if hidden_width % 2:
            raise ValueError("phase hidden width must be even")
        self.carrier = nn.Linear(width, hidden_width, bias=False)
        self.modulator = nn.Linear(width, hidden_width, bias=True)
        self.radial_mix = nn.Linear(hidden_width // 2, hidden_width // 2, bias=True)
        self.output = nn.Linear(hidden_width, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        carrier = self.carrier(x)
        carrier_pairs = pair_view(carrier)
        radius_squared = carrier_pairs.square().sum(dim=-1)
        modulator = pair_view(self.modulator(x))
        signed_turn = modulator[..., 0] * torch.rsqrt(
            1.0 + modulator.square().sum(dim=-1)
        )
        radial_signal = self.radial_mix(torch.log1p(radius_squared))
        angle = 0.5 * math.pi * torch.tanh(signed_turn + radial_signal)
        turned = rotate_pairs(carrier, angle)
        radial_gate = torch.sigmoid(modulator[..., 1] + radial_signal)
        transported = pair_view(turned) * (2.0 * radial_gate[..., None])
        return self.output(transported.flatten(-2))


class RealMLP(nn.Module):
    def __init__(self, width: int, hidden_width: int) -> None:
        super().__init__()
        self.input = nn.Linear(width, hidden_width)
        self.output = nn.Linear(hidden_width, width)

    def forward(self, x: Tensor) -> Tensor:
        return self.output(F.gelu(self.input(x), approximate="tanh"))


def reshape_polar(state: PolarConeState, shape: tuple[int, ...]) -> PolarConeState:
    return PolarConeState(
        state.scale.reshape(shape),
        PhaseDisk(
            state.phase.cosine_evidence.reshape(shape),
            state.phase.sine_evidence.reshape(shape),
        ),
        state.floor,
    )


def chunk_polar(state: PolarConeState, chunks: int) -> tuple[PolarConeState, ...]:
    scales = state.scale.chunk(chunks, dim=-1)
    cosines = state.phase.cosine_evidence.chunk(chunks, dim=-1)
    sines = state.phase.sine_evidence.chunk(chunks, dim=-1)
    return tuple(
        PolarConeState(scale, PhaseDisk(cosine, sine), state.floor)
        for scale, cosine, sine in zip(scales, cosines, sines, strict=True)
    )


class PolarRMSNorm(nn.Module):
    """One learned gain per polar lane; phase cannot be sheared by normalization."""

    def __init__(self, lanes: int, floor: float, epsilon: float = 1.0e-6) -> None:
        super().__init__()
        self.gain = nn.Parameter(torch.ones(lanes))
        self.floor = floor
        self.epsilon = epsilon

    def forward(self, state: PolarConeState) -> PolarConeState:
        mean_real_component_square = 0.5 * state.radius().square().mean(
            dim=-1, keepdim=True
        )
        inverse_rms = torch.rsqrt(mean_real_component_square + self.epsilon)
        pairs = state.to_pairs() * (self.gain * inverse_rms)[..., None]
        return PolarConeState.from_pairs(pairs, self.floor)


class PolarTokenEmbedding(nn.Module):
    """Learned byte radii and phase rays with no scalar-angle parameter."""

    def __init__(self, vocabulary: int, lanes: int, floor: float) -> None:
        super().__init__()
        self.floor = floor
        self.radius_root = nn.Parameter(torch.empty(vocabulary, lanes))
        self.phase_components = nn.Parameter(torch.empty(vocabulary, lanes, 2))
        nn.init.constant_(self.radius_root, math.sqrt(0.02))
        nn.init.normal_(self.phase_components, mean=0.0, std=1.0)

    def codebook(self) -> PolarConeState:
        ray = PhaseRay.from_components(
            self.phase_components[..., 0],
            self.phase_components[..., 1],
            floor=self.floor,
        )
        radius = self.radius_root.square() + self.floor
        return PolarConeState.from_radius_and_ray(radius, ray, self.floor)

    def forward(self, tokens: Tensor) -> PolarConeState:
        codebook = self.codebook()
        return PolarConeState(
            codebook.scale[tokens],
            PhaseDisk(
                codebook.phase.cosine_evidence[tokens],
                codebook.phase.sine_evidence[tokens],
            ),
            codebook.floor,
        )


class PolarRadialPhaseActivation(nn.Module):
    """Periodic radius/phase coupling with an arithmetic-only phase action."""

    def __init__(self, lanes: int, floor: float) -> None:
        super().__init__()
        self.floor = floor
        self.radial_bias = nn.Parameter(torch.zeros(lanes))
        self.radial_from_radius = nn.Parameter(torch.empty(lanes))
        self.radial_from_cosine = nn.Parameter(torch.empty(lanes))
        self.radial_from_sine = nn.Parameter(torch.empty(lanes))
        self.turn_bias = nn.Parameter(torch.zeros(lanes))
        self.turn_from_radius = nn.Parameter(torch.empty(lanes))
        self.turn_from_cosine = nn.Parameter(torch.empty(lanes))
        self.turn_from_sine = nn.Parameter(torch.empty(lanes))
        for parameter in (
            self.radial_from_radius,
            self.radial_from_cosine,
            self.radial_from_sine,
            self.turn_from_radius,
            self.turn_from_cosine,
            self.turn_from_sine,
        ):
            nn.init.normal_(parameter, mean=0.0, std=0.02)

    @staticmethod
    def bounded(signal: Tensor) -> Tensor:
        return signal * torch.rsqrt(1.0 + signal.square())

    def forward(self, state: PolarConeState) -> PolarConeState:
        radius_signal = torch.log1p(state.radius())
        cosine_evidence = state.phase.cosine_evidence
        sine_evidence = state.phase.sine_evidence
        radial_signal = (
            self.radial_bias
            + self.radial_from_radius * radius_signal
            + self.radial_from_cosine * cosine_evidence
            + self.radial_from_sine * sine_evidence
        )
        radial_gain = 1.0 + 0.5 * self.bounded(radial_signal)
        output_radius = state.radius() * radial_gain

        turn_signal = (
            self.turn_bias
            + self.turn_from_radius * radius_signal
            + self.turn_from_cosine * cosine_evidence
            + self.turn_from_sine * sine_evidence
        )
        half_turn = self.bounded(turn_signal) * state.phase_evidence()
        denominator = 1.0 + half_turn.square()
        rotation = PhaseRay(
            (1.0 - half_turn.square()) / denominator,
            2.0 * half_turn / denominator,
        )
        rotated = state.rotate(rotation)
        return PolarConeState.from_radius_and_ray(
            output_radius,
            rotated.unit_phase(),
            self.floor,
        )


class PolarMLP(nn.Module):
    def __init__(self, lanes: int, hidden_lanes: int, floor: float) -> None:
        super().__init__()
        self.input = PolarLinear(lanes, hidden_lanes, bias=True, floor=floor)
        self.activation = PolarRadialPhaseActivation(hidden_lanes, floor)
        self.output = PolarLinear(hidden_lanes, lanes, bias=False, floor=floor)

    def forward(self, state: PolarConeState) -> PolarConeState:
        return self.output(self.activation(self.input(state)))


class PolarCausalAttention(nn.Module):
    """Hermitian causal attention over persistent polar-cone states."""

    def __init__(self, config: Config, document_count: int) -> None:
        super().__init__()
        if config.model_width % 2:
            raise ValueError("polar-native model width must be even")
        lanes = config.model_width // 2
        if lanes % config.heads:
            raise ValueError("polar lane count must be divisible by head count")
        self.lanes = lanes
        self.heads = config.heads
        self.head_lanes = lanes // config.heads
        self.floor = config.polar_floor
        self.qkv = PolarLinear(lanes, 3 * lanes, bias=False, floor=self.floor)
        self.output = PolarLinear(lanes, lanes, bias=False, floor=self.floor)
        self.coordinates = PhaseRayCoordinates(self.head_lanes, document_count)

    def forward(
        self,
        state: PolarConeState,
        position: Tensor,
        document: Tensor,
    ) -> PolarConeState:
        batch, length, _ = state.scale.shape
        query, key, value = chunk_polar(self.qkv(state), 3)
        head_shape = (batch, length, self.heads, self.head_lanes)
        query = reshape_polar(query, head_shape)
        key = reshape_polar(key, head_shape)
        value = reshape_polar(value, head_shape)
        coordinate = self.coordinates(position, document)
        head_coordinate = PhaseRay(
            coordinate.cosine[:, :, None, :],
            coordinate.sine[:, :, None, :],
        )
        query = query.rotate(head_coordinate)
        key = key.rotate(head_coordinate)

        query_pairs = query.to_pairs().flatten(-2).transpose(1, 2)
        key_pairs = key.to_pairs().flatten(-2).transpose(1, 2)
        value_pairs = value.to_pairs().flatten(-2).transpose(1, 2)
        attended_pairs = F.scaled_dot_product_attention(
            query_pairs,
            key_pairs,
            value_pairs,
            is_causal=True,
        )
        attended_pairs = cast(
            Tensor,
            attended_pairs.transpose(1, 2)
            .unflatten(-1, (self.head_lanes, 2))
            .flatten(2, 3),
        )
        return self.output(PolarConeState.from_pairs(attended_pairs, self.floor))


class PolarBlock(nn.Module):
    def __init__(self, config: Config, document_count: int) -> None:
        super().__init__()
        lanes = config.model_width // 2
        hidden_lanes = config.hidden_width // 2
        self.attention_norm = PolarRMSNorm(lanes, config.polar_floor)
        self.attention = PolarCausalAttention(config, document_count)
        self.mlp_norm = PolarRMSNorm(lanes, config.polar_floor)
        self.mlp = PolarMLP(lanes, hidden_lanes, config.polar_floor)

    def forward(
        self,
        state: PolarConeState,
        position: Tensor,
        document: Tensor,
    ) -> PolarConeState:
        state = state.add(
            self.attention(self.attention_norm(state), position, document)
        )
        return state.add(self.mlp(self.mlp_norm(state)))


class PolarNativeByteLanguageModel(nn.Module):
    """Byte LM whose recurrent state is always a ``PolarConeState``."""

    def __init__(self, config: Config, document_count: int) -> None:
        super().__init__()
        if config.model_width % 2 or config.hidden_width % 2:
            raise ValueError("polar-native widths must be even")
        self.lanes = config.model_width // 2
        self.floor = config.polar_floor
        self.token_embedding = PolarTokenEmbedding(256, self.lanes, self.floor)
        self.input_coordinates = PhaseRayCoordinates(self.lanes, document_count)
        self.blocks = nn.ModuleList(
            PolarBlock(config, document_count) for _ in range(config.layers)
        )
        self.final_norm = PolarRMSNorm(self.lanes, self.floor)

    def forward(self, tokens: Tensor, position: Tensor, document: Tensor) -> Tensor:
        state = self.token_embedding(tokens)
        state = state.rotate(self.input_coordinates(position, document))
        for block in self.blocks:
            state = block(state, position, document)
        state = self.final_norm(state)
        hidden_pairs = state.to_pairs().flatten(-2)
        codebook_pairs = self.token_embedding.codebook().to_pairs().flatten(-2)
        return F.linear(hidden_pairs, codebook_pairs) / math.sqrt(2.0 * self.lanes)


def reshape_polar_angle(
    state: PolarAngleState,
    shape: tuple[int, ...],
) -> PolarAngleState:
    return PolarAngleState(
        state.radius.reshape(shape),
        PhaseAngle(state.phase.radians.reshape(shape)),
        state.floor,
    )


def chunk_polar_angle(
    state: PolarAngleState,
    chunks: int,
) -> tuple[PolarAngleState, ...]:
    radii = state.radius.chunk(chunks, dim=-1)
    phases = state.phase.radians.chunk(chunks, dim=-1)
    return tuple(
        PolarAngleState(radius, PhaseAngle(phase), state.floor)
        for radius, phase in zip(radii, phases, strict=True)
    )


class PolarAngleRMSNorm(nn.Module):
    def __init__(self, lanes: int, floor: float, epsilon: float = 1.0e-6) -> None:
        super().__init__()
        self.gain = nn.Parameter(torch.ones(lanes))
        self.floor = floor
        self.epsilon = epsilon

    def forward(self, state: PolarAngleState) -> PolarAngleState:
        mean_real_component_square = 0.5 * state.radius.square().mean(
            dim=-1, keepdim=True
        )
        signed_scale = self.gain * torch.rsqrt(
            mean_real_component_square + self.epsilon
        )
        half_turn = torch.where(
            signed_scale < 0.0,
            torch.full_like(signed_scale, math.pi),
            torch.zeros_like(signed_scale),
        )
        return PolarAngleState(
            state.radius * signed_scale.abs(),
            PhaseAngle(state.phase.radians + half_turn),
            self.floor,
        )


class PolarAngleTokenEmbedding(nn.Module):
    def __init__(self, vocabulary: int, lanes: int, floor: float) -> None:
        super().__init__()
        self.floor = floor
        self.radius_root = nn.Parameter(torch.empty(vocabulary, lanes))
        self.phase = nn.Parameter(torch.empty(vocabulary, lanes))
        nn.init.constant_(self.radius_root, math.sqrt(0.02))
        nn.init.uniform_(self.phase, -math.pi, math.pi)

    def codebook(self) -> PolarAngleState:
        return PolarAngleState(
            self.radius_root.square() + self.floor,
            PhaseAngle(self.phase),
            self.floor,
        )

    def forward(self, tokens: Tensor) -> PolarAngleState:
        codebook = self.codebook()
        return PolarAngleState(
            codebook.radius[tokens],
            PhaseAngle(codebook.phase.radians[tokens]),
            self.floor,
        )


class PolarAngleActivation(nn.Module):
    """Direct nonlinear radius/phase interaction in scalar polar coordinates."""

    def __init__(self, lanes: int, floor: float) -> None:
        super().__init__()
        self.floor = floor
        self.radial_bias = nn.Parameter(torch.zeros(lanes))
        self.radial_from_radius = nn.Parameter(torch.empty(lanes))
        self.radial_from_cosine = nn.Parameter(torch.empty(lanes))
        self.radial_from_sine = nn.Parameter(torch.empty(lanes))
        self.turn_bias = nn.Parameter(torch.zeros(lanes))
        self.turn_from_radius = nn.Parameter(torch.empty(lanes))
        self.turn_from_cosine = nn.Parameter(torch.empty(lanes))
        self.turn_from_sine = nn.Parameter(torch.empty(lanes))
        for parameter in (
            self.radial_from_radius,
            self.radial_from_cosine,
            self.radial_from_sine,
            self.turn_from_radius,
            self.turn_from_cosine,
            self.turn_from_sine,
        ):
            nn.init.normal_(parameter, mean=0.0, std=0.02)

    @staticmethod
    def bounded(signal: Tensor) -> Tensor:
        return signal * torch.rsqrt(1.0 + signal.square())

    def forward(self, state: PolarAngleState) -> PolarAngleState:
        radius_signal = torch.log1p(state.radius)
        phase_cosine = state.phase.radians.cos()
        phase_sine = state.phase.radians.sin()
        radial_signal = (
            self.radial_bias
            + self.radial_from_radius * radius_signal
            + self.radial_from_cosine * phase_cosine
            + self.radial_from_sine * phase_sine
        )
        radial_gain = 1.0 + 0.5 * self.bounded(radial_signal)
        phase_reliability = state.radius / (state.radius + self.floor)
        turn_signal = (
            self.turn_bias
            + self.turn_from_radius * radius_signal
            + self.turn_from_cosine * phase_cosine
            + self.turn_from_sine * phase_sine
        )
        turn = 0.5 * math.pi * self.bounded(turn_signal) * phase_reliability
        return PolarAngleState(
            state.radius * radial_gain,
            PhaseAngle(state.phase.radians + turn),
            self.floor,
        )


class PolarAngleMLP(nn.Module):
    def __init__(self, lanes: int, hidden_lanes: int, floor: float) -> None:
        super().__init__()
        self.input = PolarAngleLinear(lanes, hidden_lanes, bias=True, floor=floor)
        self.activation = PolarAngleActivation(hidden_lanes, floor)
        self.output = PolarAngleLinear(hidden_lanes, lanes, bias=False, floor=floor)

    def forward(self, state: PolarAngleState) -> PolarAngleState:
        return self.output(self.activation(self.input(state)))


class PolarAngleCausalAttention(nn.Module):
    def __init__(self, config: Config, document_count: int) -> None:
        super().__init__()
        if config.model_width % 2:
            raise ValueError("polar-angle model width must be even")
        lanes = config.model_width // 2
        if lanes % config.heads:
            raise ValueError("polar lane count must be divisible by head count")
        self.lanes = lanes
        self.heads = config.heads
        self.head_lanes = lanes // config.heads
        self.floor = config.polar_floor
        self.qkv = PolarAngleLinear(lanes, 3 * lanes, bias=False, floor=self.floor)
        self.output = PolarAngleLinear(lanes, lanes, bias=False, floor=self.floor)
        self.coordinates = PhaseAngleCoordinates(self.head_lanes, document_count)

    def forward(
        self,
        state: PolarAngleState,
        position: Tensor,
        document: Tensor,
    ) -> PolarAngleState:
        batch, length, _ = state.radius.shape
        query, key, value = chunk_polar_angle(self.qkv(state), 3)
        head_shape = (batch, length, self.heads, self.head_lanes)
        query = reshape_polar_angle(query, head_shape)
        key = reshape_polar_angle(key, head_shape)
        value = reshape_polar_angle(value, head_shape)
        coordinate = self.coordinates(position, document)
        head_coordinate = PhaseAngle(coordinate.radians[:, :, None, :])
        query = query.rotate(head_coordinate)
        key = key.rotate(head_coordinate)

        query_pairs = query.to_pairs().flatten(-2).transpose(1, 2)
        key_pairs = key.to_pairs().flatten(-2).transpose(1, 2)
        value_pairs = value.to_pairs().flatten(-2).transpose(1, 2)
        attended_pairs = F.scaled_dot_product_attention(
            query_pairs,
            key_pairs,
            value_pairs,
            is_causal=True,
        )
        attended_pairs = cast(
            Tensor,
            attended_pairs.transpose(1, 2)
            .unflatten(-1, (self.head_lanes, 2))
            .flatten(2, 3),
        )
        return self.output(PolarAngleState.from_pairs(attended_pairs, self.floor))


class PolarAngleBlock(nn.Module):
    def __init__(self, config: Config, document_count: int) -> None:
        super().__init__()
        lanes = config.model_width // 2
        hidden_lanes = config.hidden_width // 2
        self.attention_norm = PolarAngleRMSNorm(lanes, config.polar_floor)
        self.attention = PolarAngleCausalAttention(config, document_count)
        self.mlp_norm = PolarAngleRMSNorm(lanes, config.polar_floor)
        self.mlp = PolarAngleMLP(lanes, hidden_lanes, config.polar_floor)

    def forward(
        self,
        state: PolarAngleState,
        position: Tensor,
        document: Tensor,
    ) -> PolarAngleState:
        state = state.add(
            self.attention(self.attention_norm(state), position, document)
        )
        return state.add(self.mlp(self.mlp_norm(state)))


class PolarAngleByteLanguageModel(nn.Module):
    def __init__(self, config: Config, document_count: int) -> None:
        super().__init__()
        if config.model_width % 2 or config.hidden_width % 2:
            raise ValueError("polar-angle widths must be even")
        self.lanes = config.model_width // 2
        self.floor = config.polar_floor
        self.token_embedding = PolarAngleTokenEmbedding(256, self.lanes, self.floor)
        self.input_coordinates = PhaseAngleCoordinates(self.lanes, document_count)
        self.blocks = nn.ModuleList(
            PolarAngleBlock(config, document_count) for _ in range(config.layers)
        )
        self.final_norm = PolarAngleRMSNorm(self.lanes, self.floor)

    def forward(self, tokens: Tensor, position: Tensor, document: Tensor) -> Tensor:
        state = self.token_embedding(tokens)
        state = state.rotate(self.input_coordinates(position, document))
        for block in self.blocks:
            state = block(state, position, document)
        state = self.final_norm(state)
        hidden_pairs = state.to_pairs().flatten(-2)
        codebook_pairs = self.token_embedding.codebook().to_pairs().flatten(-2)
        return F.linear(hidden_pairs, codebook_pairs) / math.sqrt(2.0 * self.lanes)


class Block(nn.Module):
    def __init__(self, config: Config, document_count: int) -> None:
        super().__init__()
        uses_coordinates = config.arm in ("phase", "coord_real")
        self.attention_norm = nn.RMSNorm(config.model_width)
        self.attention = CausalAttention(config, uses_coordinates, document_count)
        self.mlp_norm = nn.RMSNorm(config.model_width)
        self.mlp = (
            PhaseMLP(config.model_width, config.hidden_width)
            if config.arm == "phase"
            else RealMLP(config.model_width, config.hidden_width)
        )

    def forward(self, x: Tensor, position: Tensor, document: Tensor) -> Tensor:
        x = x + self.attention(self.attention_norm(x), position, document)
        return x + self.mlp(self.mlp_norm(x))


class ByteLanguageModel(nn.Module):
    def __init__(self, config: Config, document_count: int) -> None:
        super().__init__()
        self.uses_coordinates = config.arm in ("phase", "coord_real")
        self.token_embedding = nn.Embedding(256, config.model_width)
        self.position_embedding = (
            None
            if self.uses_coordinates
            else nn.Embedding(config.sequence_length, config.model_width)
        )
        self.input_coordinates = (
            PhaseCoordinates(config.model_width // 2, document_count)
            if self.uses_coordinates
            else None
        )
        self.blocks = nn.ModuleList(
            Block(config, document_count) for _ in range(config.layers)
        )
        self.final_norm = nn.RMSNorm(config.model_width)
        self.output = nn.Linear(config.model_width, 256, bias=False)
        self.output.weight = self.token_embedding.weight
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear):
                bias = cast(Tensor | None, module.bias)
                if bias is not None:
                    nn.init.zeros_(bias)

    def forward(self, tokens: Tensor, position: Tensor, document: Tensor) -> Tensor:
        x = self.token_embedding(tokens)
        if self.input_coordinates is not None:
            x = rotate_pairs(x, self.input_coordinates(position, document))
        else:
            relative = torch.arange(tokens.shape[1], device=tokens.device)
            assert self.position_embedding is not None
            x = x + self.position_embedding(relative)[None, :, :]
        for block in self.blocks:
            x = block(x, position, document)
        return self.output(self.final_norm(x))


def make_language_model(config: Config, document_count: int) -> nn.Module:
    """Build a control with phase-identical initialization for shared tensors."""
    if config.arm == "polar_angle":
        return PolarAngleByteLanguageModel(config, document_count)
    if config.arm == "polar_native":
        return PolarNativeByteLanguageModel(config, document_count)
    if config.arm not in ("coord_real", "plain_real"):
        return ByteLanguageModel(config, document_count)

    phase_reference_config = replace(
        config,
        arm="phase",
        mlp_ratio=2,
        mlp_width=None,
    )
    phase_reference = ByteLanguageModel(phase_reference_config, document_count)
    phase_post_initialization_rng = torch.get_rng_state()

    torch.manual_seed(config.seed + 10_000_019)
    model = ByteLanguageModel(config, document_count)
    reference_parameters = dict(phase_reference.named_parameters())
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".mlp." in name:
                continue
            reference = reference_parameters.get(name)
            if reference is None and name == "position_embedding.weight":
                continue
            if reference is None or reference.shape != parameter.shape:
                raise ValueError(f"shared parameter mismatch for {name}")
            parameter.copy_(reference)
    torch.set_rng_state(phase_post_initialization_rng)
    return model


def learning_rate(config: Config, step: int) -> float:
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / max(1, config.warmup_steps)
    progress = min(
        1.0, (step - config.warmup_steps) / max(1, config.steps - config.warmup_steps)
    )
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.min_learning_rate + cosine * (
        config.learning_rate - config.min_learning_rate
    )


def autocast_dtype(name: str) -> torch.dtype:
    choices = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    return choices[name]


@torch.no_grad()
def evaluate(
    model: nn.Module,
    sampler: DocumentSampler,
    config: Config,
    device: torch.device,
) -> float:
    model.eval()
    state = sampler.generator.get_state()
    sampler.generator.manual_seed(sampler.seed)
    total = torch.zeros((), device=device)
    for _ in range(config.eval_batches):
        x, y, position, document = sampler.sample(config.batch_size)
        with torch.autocast(
            device.type,
            dtype=autocast_dtype(config.dtype),
            enabled=config.dtype != "float32",
        ):
            logits = model(x, position, document)
            total += F.cross_entropy(logits.flatten(0, 1), y.flatten()).float()
    sampler.generator.set_state(state)
    model.train()
    return (total / config.eval_batches / math.log(2.0)).item()


def save_checkpoint(
    path: Path,
    raw_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: Config,
    train_sampler: DocumentSampler,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "config": asdict(config),
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "python_rng": random.getstate(),
            "sampler_rng": train_sampler.generator.get_state(),
        },
        temporary,
    )
    os.replace(temporary, path)


def run(
    config: Config,
    corpus_path: Path,
    spans_path: Path,
    output: Path,
    resume: Path | None,
    target_steps: int | None = None,
    evaluate_resume: bool = False,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "this experiment requires CUDA; a CPU fallback would answer a different question"
        )
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)

    corpus = corpus_path.read_bytes()
    spans = parse_spans(spans_path)
    partitions = partition_corpus(
        spans,
        config.sequence_length,
        config.iid_validation_fraction,
        config.iid_validation_segments_per_document,
    )
    train = DocumentSampler(
        corpus,
        partitions.train,
        "train",
        config.sequence_length,
        device,
        config.seed + 1,
    )
    iid_validation = DocumentSampler(
        corpus,
        partitions.iid_validation,
        "IID validation",
        config.sequence_length,
        device,
        config.seed + 2,
    )
    ood_validation = DocumentSampler(
        corpus,
        partitions.ood_validation,
        "OOD validation",
        config.sequence_length,
        device,
        config.seed + 3,
    )
    test = DocumentSampler(
        corpus, partitions.test, "test", config.sequence_length, device, config.seed + 4
    )
    document_count = len(spans)

    raw_model = make_language_model(config, document_count).to(device)
    optimizer = torch.optim.AdamW(
        raw_model.parameters(),
        lr=config.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=config.weight_decay,
        fused=True,
    )
    first_step = 0
    if resume is not None:
        checkpoint = torch.load(resume, map_location="cpu", weights_only=False)
        checkpoint_config = dict(checkpoint["config"])
        checkpoint_config.setdefault("mlp_width", None)
        if checkpoint_config != asdict(config):
            raise ValueError("resume config differs from checkpoint config")
        raw_model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        first_step = int(checkpoint["step"])
        torch.set_rng_state(checkpoint["torch_rng"])
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        random.setstate(checkpoint["python_rng"])
        train.generator.set_state(checkpoint["sampler_rng"])

    terminal_step = config.steps if target_steps is None else target_steps
    if target_steps is not None and resume is None:
        raise ValueError("--target-steps is only valid when continuing a checkpoint")
    if terminal_step < first_step:
        raise ValueError(
            f"terminal step {terminal_step} precedes checkpoint step {first_step}"
        )

    model: nn.Module = raw_model
    experiment_started = time.perf_counter()
    compile_seconds = 0.0
    timing_warmup_seconds = 0.0
    if config.compile_model:
        model = cast(
            nn.Module,
            torch.compile(
                raw_model, fullgraph=True, dynamic=False, mode="reduce-overhead"
            ),
        )

    # Warm allocation, kernels, and (when enabled) lazy compilation without an
    # optimizer update.  Rewind data RNG so paired arms see identical windows.
    sampler_state = train.generator.get_state()
    warmup_started = time.perf_counter()
    for _ in range(config.timing_warmup_updates):
        warmup_x, warmup_y, warmup_position, warmup_document = train.sample(
            config.batch_size
        )
        with torch.autocast(
            "cuda",
            dtype=autocast_dtype(config.dtype),
            enabled=config.dtype != "float32",
        ):
            warmup_logits = model(warmup_x, warmup_position, warmup_document)
            warmup_loss = F.cross_entropy(
                warmup_logits.flatten(0, 1), warmup_y.flatten()
            )
        warmup_loss.backward()
        optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    timing_warmup_seconds = time.perf_counter() - warmup_started
    if config.compile_model:
        compile_seconds = timing_warmup_seconds
    train.generator.set_state(sampler_state)
    torch.cuda.reset_peak_memory_stats()

    output.parent.mkdir(parents=True, exist_ok=True)
    parameter_count = sum(parameter.numel() for parameter in raw_model.parameters())
    literal_started = time.perf_counter()
    training_seconds = 0.0
    metadata = {
        "event": "start",
        "config": asdict(config),
        "parameters": parameter_count,
        "targets_per_update": config.targets_per_update,
        "terminal_step": terminal_step,
        "schedule_horizon": config.steps,
        "post_schedule_learning_rate": config.min_learning_rate,
        "compile_seconds": compile_seconds,
        "timing_warmup_seconds": timing_warmup_seconds,
        "train_documents": [
            span.document_id for span in spans if span.split == "train"
        ],
        "iid_validation_segments": len(partitions.iid_validation),
        "iid_validation_bytes": sum(
            segment.end - segment.start for segment in partitions.iid_validation
        ),
        "ood_validation_documents": [
            span.document_id for span in spans if span.split == "val"
        ],
        "test_documents": [span.document_id for span in spans if span.split == "test"],
        "device": torch.cuda.get_device_name(),
    }
    with output.open("a", encoding="utf-8") as log:
        log.write(json.dumps(metadata, sort_keys=True) + "\n")
        log.flush()
        if evaluate_resume:
            if resume is None:
                raise ValueError("--evaluate-resume requires --resume")
            checkpoint_record = {
                "event": "checkpoint_evaluation",
                "step": first_step,
                "validation_bpb": evaluate(model, iid_validation, config, device),
                "ood_validation_bpb": evaluate(model, ood_validation, config, device),
            }
            log.write(json.dumps(checkpoint_record, sort_keys=True) + "\n")
            log.flush()
            print(json.dumps(checkpoint_record, sort_keys=True), flush=True)
        for step in range(first_step, terminal_step):
            rate = learning_rate(config, step)
            for group in optimizer.param_groups:
                group["lr"] = rate
            x, y, position, document = train.sample(config.batch_size)
            torch.cuda.synchronize()
            update_started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                "cuda",
                dtype=autocast_dtype(config.dtype),
                enabled=config.dtype != "float32",
            ):
                logits = model(x, position, document)
                loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                raw_model.parameters(), config.grad_clip
            )
            optimizer.step()
            torch.cuda.synchronize()
            training_seconds += time.perf_counter() - update_started

            completed = step + 1
            should_evaluate = config.eval_interval > 0 and (
                completed == 1
                or completed % config.eval_interval == 0
                or completed == terminal_step
            )
            if should_evaluate:
                validation_bpb = evaluate(model, iid_validation, config, device)
                ood_validation_bpb = evaluate(model, ood_validation, config, device)
                record = {
                    "event": "measurement",
                    "step": completed,
                    "train_bpb": loss.float().item() / math.log(2.0),
                    "validation_bpb": validation_bpb,
                    "ood_validation_bpb": ood_validation_bpb,
                    "gradient_norm": float(gradient_norm),
                    "learning_rate": rate,
                    "training_seconds": training_seconds,
                    "literal_seconds": time.perf_counter() - literal_started,
                    "experiment_seconds": time.perf_counter() - experiment_started,
                    "targets_seen": completed * config.targets_per_update,
                    "updates_this_process": completed - first_step,
                    "targets_per_training_second": (
                        (completed - first_step)
                        * config.targets_per_update
                        / training_seconds
                    ),
                    "peak_memory_bytes": torch.cuda.max_memory_allocated(),
                }
                if completed == terminal_step and config.score_test:
                    record["test_bpb"] = evaluate(model, test, config, device)
                log.write(json.dumps(record, sort_keys=True) + "\n")
                log.flush()
                print(json.dumps(record, sort_keys=True), flush=True)
            if config.checkpoint_interval > 0 and (
                completed % config.checkpoint_interval == 0
                or completed == terminal_step
            ):
                checkpoint = output.with_name(f"{output.stem}.step-{completed:05d}.pt")
                save_checkpoint(
                    checkpoint, raw_model, optimizer, completed, config, train
                )


def self_test() -> None:
    torch.manual_seed(7)
    x = torch.randn(3, 5, 12)
    angle = torch.randn(3, 5, 6)
    rotated = rotate_pairs(x, angle)
    before = pair_view(x).square().sum(dim=-1)
    after = pair_view(rotated).square().sum(dim=-1)
    torch.testing.assert_close(before, after, rtol=2e-6, atol=2e-6)
    zero = torch.zeros_like(x)
    torch.testing.assert_close(rotate_pairs(zero, angle), zero)
    config = Config(
        steps=1, batch_size=2, sequence_length=8, layers=2, model_width=32, heads=4
    )
    model = ByteLanguageModel(config, document_count=5)
    tokens = torch.randint(256, (2, 8))
    positions = torch.arange(8).expand(2, -1)
    documents = torch.tensor((0, 1))
    logits = model(tokens, positions, documents)
    assert logits.shape == (2, 8, 256)
    assert all(not parameter.is_complex() for parameter in model.parameters())
    phase_config = Config(layers=2, model_width=32, heads=4, mlp_ratio=2)
    coordinate_real_config = Config(
        arm="coord_real",
        layers=2,
        model_width=32,
        heads=4,
        mlp_width=112,
    )
    plain_real_config = replace(coordinate_real_config, arm="plain_real")
    torch.manual_seed(11)
    phase_model = make_language_model(phase_config, document_count=5)
    torch.manual_seed(11)
    coordinate_real_model = make_language_model(
        coordinate_real_config, document_count=5
    )
    torch.manual_seed(11)
    plain_real_model = make_language_model(plain_real_config, document_count=5)
    assert isinstance(phase_model, ByteLanguageModel)
    assert isinstance(coordinate_real_model, ByteLanguageModel)
    assert isinstance(plain_real_model, ByteLanguageModel)
    assert isinstance(coordinate_real_model.blocks[0].mlp, RealMLP)
    assert coordinate_real_model.input_coordinates is not None
    assert plain_real_model.input_coordinates is None
    assert plain_real_model.position_embedding is not None
    assert isinstance(plain_real_model.blocks[0].mlp, RealMLP)
    assert (
        abs(
            sum(parameter.numel() for parameter in phase_model.parameters())
            - sum(parameter.numel() for parameter in coordinate_real_model.parameters())
        )
        <= 512
    )
    phase_parameters = dict(phase_model.named_parameters())
    coordinate_real_parameters = dict(coordinate_real_model.named_parameters())
    for name, parameter in phase_parameters.items():
        if ".mlp." not in name:
            torch.testing.assert_close(
                parameter, coordinate_real_parameters[name], rtol=0, atol=0
            )
            if name in dict(plain_real_model.named_parameters()):
                torch.testing.assert_close(
                    parameter,
                    dict(plain_real_model.named_parameters())[name],
                    rtol=0,
                    atol=0,
                )
    synthetic_spans = [
        Span("train", 0, 10_000, "train-a"),
        Span("train", 10_000, 22_000, "train-b"),
        Span("val", 22_000, 24_000, "ood"),
        Span("test", 24_000, 26_000, "test"),
    ]
    partitions = partition_corpus(synthetic_spans, 8, 0.05, 4)
    assert len(partitions.iid_validation) == 8
    assert {segment.document_index for segment in partitions.iid_validation} == {0, 1}
    for training in partitions.train:
        for validation in partitions.iid_validation:
            if training.document_index == validation.document_index:
                assert (
                    training.end + 8 <= validation.start
                    or validation.end + 8 <= training.start
                )
    print("self-test passed")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm",
        choices=(
            "real",
            "phase",
            "coord_real",
            "plain_real",
            "polar_native",
            "polar_angle",
        ),
        default="polar_angle",
    )
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--model-width", type=int, default=256)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--mlp-ratio", type=int, default=4)
    parser.add_argument("--mlp-width", type=int)
    parser.add_argument("--seed", type=int, default=20260804)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=64)
    parser.add_argument("--checkpoint-interval", type=int, default=1_000)
    parser.add_argument(
        "--score-test",
        action="store_true",
        help="score the sealed test writing at the terminal step",
    )
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument(
        "--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16"
    )
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--spans", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--target-steps",
        type=int,
        help="continue a checkpoint beyond its original schedule horizon at the terminal LR",
    )
    parser.add_argument(
        "--evaluate-resume",
        action="store_true",
        help="evaluate restored weights before performing another optimizer update",
    )
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    if args.self_test:
        self_test()
        return
    root = Path(__file__).resolve().parents[3]
    config = Config(
        arm=args.arm,
        seed=args.seed,
        steps=args.steps,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        layers=args.layers,
        model_width=args.model_width,
        heads=args.heads,
        mlp_ratio=args.mlp_ratio,
        mlp_width=args.mlp_width,
        eval_interval=args.eval_interval,
        eval_batches=args.eval_batches,
        checkpoint_interval=args.checkpoint_interval,
        score_test=args.score_test,
        compile_model=not args.no_compile,
        dtype=args.dtype,
    )
    corpus = (
        args.corpus
        or root / "data" / "phase_prose_corpus_v2_20260804T235352NYC_23e139d6c69c.txt"
    )
    spans = (
        args.spans
        or root / "data" / "phase_prose_spans_v2_20260804T235352NYC_27e4e4c6bc5d.tsv"
    )
    output = args.output or root / "logs" / "evil_polar_native_lm.jsonl"
    run(
        config,
        corpus,
        spans,
        output,
        args.resume,
        args.target_steps,
        args.evaluate_resume,
    )


if __name__ == "__main__":
    main()
