#!/usr/bin/env python3
"""Amplitude-free phase/scalar transformer and its experiment runner.

``phase_scalar_hybrid.v0`` carries one logical residual with two distinct laws:
literal S1 angles for the phase component and ordinary Euclidean addition for
the scalar component.  No radius or persistent amplitude is attached to a
phase coordinate.  Input tokens enter only through four concatenated phase
banks; the scalar component is exactly zero at the embedding boundary.

Author: Carter Schonwald
Architecture: ``phase_scalar_hybrid.v0``
Schema version: 1
Initial implementation: Git commit ``5d82be7``

The module was first migrated intact so packaging changes remain separable
from later algebra/model/corpus extractions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import NamedTuple, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

ARCHITECTURE_KEY = "phase_scalar_hybrid.v0"
ARCHITECTURE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Config:
    seed: int = 20260804
    steps: int = 10_000
    batch_size: int = 256
    sequence_length: int = 64
    layers: int = 8
    model_width: int = 256
    heads: int = 8
    mlp_ratio: int = 2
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
    packing_candidate_factor: int = 4
    packing_hemisphere_margin: float = 0.01
    coordinate_arc_width: float = 0.5 * math.pi
    phase_attention_max_step: float = 0.125 * math.pi
    phase_mlp_max_step: float = 0.125 * math.pi

    @property
    def targets_per_update(self) -> int:
        return self.batch_size * self.sequence_length


@dataclass(frozen=True)
class InputBankLayout:
    token_identity: int
    sequence: int
    provenance: int
    flags: int

    @property
    def phase_dimensions(self) -> int:
        return self.token_identity + self.sequence + self.provenance + self.flags

    @property
    def token_slice(self) -> slice:
        return slice(0, self.token_identity)

    @property
    def sequence_slice(self) -> slice:
        start = self.token_identity
        return slice(start, start + self.sequence)

    @property
    def provenance_slice(self) -> slice:
        start = self.token_identity + self.sequence
        return slice(start, start + self.provenance)

    @property
    def flag_slice(self) -> slice:
        start = self.token_identity + self.sequence + self.provenance
        return slice(start, start + self.flags)


@dataclass(frozen=True)
class ResidualLayout:
    phase_dimensions: int
    scalar_dimensions: int
    banks: InputBankLayout


def derive_layout(config: Config) -> ResidualLayout:
    """Choose a head-compatible allocation nearest two phase lanes per scalar."""
    if config.model_width % config.heads:
        raise ValueError("model width must be divisible by head count")
    head_width = config.model_width // config.heads
    phase_per_head = (2 * head_width + 1) // 3
    scalar_per_head = head_width - phase_per_head
    if phase_per_head < 1 or scalar_per_head < 1:
        raise ValueError("each head needs both phase and scalar coordinates")
    phase_dimensions = config.heads * phase_per_head
    scalar_dimensions = config.heads * scalar_per_head

    auxiliary_multiple = max(1, math.ceil((phase_dimensions / 12) / config.heads))
    sequence = config.heads * auxiliary_multiple
    provenance = config.heads * auxiliary_multiple
    flags = config.heads
    token_identity = phase_dimensions - sequence - provenance - flags
    if token_identity < config.heads:
        raise ValueError("model is too narrow for four nonempty phase banks")
    banks = InputBankLayout(token_identity, sequence, provenance, flags)
    return ResidualLayout(phase_dimensions, scalar_dimensions, banks)


class Phase(NamedTuple):
    radians: Tensor


class Scalar(NamedTuple):
    values: Tensor


class PhaseIncrement(NamedTuple):
    radians: Tensor


class ScalarIncrement(NamedTuple):
    values: Tensor


class PhaseObservation(NamedTuple):
    sine: Tensor
    cosine: Tensor

    def features(self) -> Tensor:
        return torch.cat((self.sine, self.cosine), dim=-1)


class TokenIdentityPhase(NamedTuple):
    phase: Phase


class SequencePhase(NamedTuple):
    phase: Phase


class ProvenancePhase(NamedTuple):
    phase: Phase


class FlagPhase(NamedTuple):
    phase: Phase


class InputPhaseBanks(NamedTuple):
    token_identity: TokenIdentityPhase
    sequence: SequencePhase
    provenance: ProvenancePhase
    flags: FlagPhase

    def concatenate(self) -> Phase:
        return Phase(
            torch.cat(
                (
                    self.token_identity.phase.radians,
                    self.sequence.phase.radians,
                    self.provenance.phase.radians,
                    self.flags.phase.radians,
                ),
                dim=-1,
            )
        )


class HybridResidual(NamedTuple):
    phase: Phase
    scalar: Scalar


class HybridIncrement(NamedTuple):
    phase: PhaseIncrement
    scalar: ScalarIncrement


class Coherence(NamedTuple):
    values: Tensor


class PhaseAttentionResult(NamedTuple):
    increment: PhaseIncrement
    coherence: Coherence
    attention_entropy: Tensor


class DecoderLogits(NamedTuple):
    total: Tensor
    phase: Tensor
    scalar: Tensor


def observe_phase(phase: Phase) -> PhaseObservation:
    radians = phase.radians.float()
    return PhaseObservation(torch.sin(radians), torch.cos(radians))


def retract_phase(phase: Phase) -> Phase:
    radians = phase.radians.float()
    return Phase(torch.remainder(radians + math.pi, math.tau) - math.pi)


def apply_hybrid_increment(
    state: HybridResidual,
    increment: HybridIncrement,
) -> HybridResidual:
    phase = retract_phase(Phase(state.phase.radians + increment.phase.radians.float()))
    scalar = Scalar(state.scalar.values + increment.scalar.values)
    return HybridResidual(phase, scalar)


def phase_lift(angles: Tensor) -> Tensor:
    dimensions = angles.shape[-1]
    return torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1) / math.sqrt(
        dimensions
    )


def chordal_distance_matrix(angles: Tensor) -> Tensor:
    lifted = phase_lift(angles.float())
    squared = (2.0 - 2.0 * (lifted @ lifted.T)).clamp_min(0.0)
    return torch.sqrt(squared)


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


class PhaseInputEmbedding(nn.Module):
    """Four typed phase banks; scalar state is constructed elsewhere as zero."""

    token_codebook: Tensor
    document_codebook: Tensor
    sequence_periods: Tensor
    provenance_periods: Tensor

    def __init__(
        self, config: Config, layout: ResidualLayout, document_count: int
    ) -> None:
        super().__init__()
        banks = layout.banks
        token_codebook = gauge_hemisphere_maximin_codebook(
            256,
            banks.token_identity,
            config.seed + 101,
            config.packing_candidate_factor,
            config.packing_hemisphere_margin,
        )
        self.register_buffer("token_codebook", token_codebook)
        self.token_codebook_hash = tensor_content_hash(token_codebook)
        self.token_minimum_chordal_distance = minimum_off_diagonal_distance(
            token_codebook
        )
        self.hemisphere_margin = config.packing_hemisphere_margin
        self.arc_width = config.coordinate_arc_width
        self.layout = layout

        self.provenance_document_dimensions = max(1, banks.provenance // 2)
        self.provenance_position_dimensions = (
            banks.provenance - self.provenance_document_dimensions
        )
        document_codebook = centered_arc_maximin_codebook(
            document_count,
            self.provenance_document_dimensions,
            config.seed + 211,
            max(4, config.packing_candidate_factor),
            config.coordinate_arc_width,
        )
        self.register_buffer("document_codebook", document_codebook)

        sequence_clocks = torch.tensor((16.0, 64.0, 256.0, 1024.0))
        sequence_periods = sequence_clocks[
            torch.arange(banks.sequence) % sequence_clocks.numel()
        ]
        self.register_buffer("sequence_periods", sequence_periods)

        provenance_clocks = torch.tensor((127.0, 1021.0, 8191.0, 65521.0))
        provenance_periods = provenance_clocks[
            torch.arange(self.provenance_position_dimensions)
            % provenance_clocks.numel()
        ]
        self.register_buffer("provenance_periods", provenance_periods)

    def token_bank(self, tokens: Tensor) -> TokenIdentityPhase:
        return TokenIdentityPhase(Phase(self.token_codebook[tokens]))

    def sequence_bank(self, tokens: Tensor) -> SequencePhase:
        relative = torch.arange(
            tokens.shape[1], device=tokens.device, dtype=torch.float32
        )
        angles = centered_modular_arc(relative, self.sequence_periods, self.arc_width)
        expanded = angles[None, :, :].expand(tokens.shape[0], -1, -1)
        return SequencePhase(Phase(expanded))

    def provenance_bank(self, position: Tensor, document: Tensor) -> ProvenancePhase:
        document_angles = self.document_codebook[document][:, None, :].expand(
            -1, position.shape[1], -1
        )
        if self.provenance_position_dimensions:
            position_angles = centered_modular_arc(
                position.float(), self.provenance_periods, self.arc_width
            )
            angles = torch.cat((document_angles, position_angles), dim=-1)
        else:
            angles = document_angles
        return ProvenancePhase(Phase(angles))

    def flag_bank(self, tokens: Tensor) -> FlagPhase:
        ascii_letter = ((tokens >= 65) & (tokens <= 90)) | (
            (tokens >= 97) & (tokens <= 122)
        )
        digit = (tokens >= 48) & (tokens <= 57)
        whitespace = (tokens == 32) | (tokens == 9) | (tokens == 10) | (tokens == 13)
        line_break = (tokens == 10) | (tokens == 13)
        base = torch.stack((ascii_letter, digit, whitespace, line_break), dim=-1)
        assignment = (
            torch.arange(self.layout.banks.flags, device=tokens.device) % base.shape[-1]
        )
        selected = base[..., assignment]
        half_flag_arc = 0.25 * self.arc_width
        angles = torch.where(selected, half_flag_arc, -half_flag_arc).float()
        return FlagPhase(Phase(angles))

    def banks(
        self, tokens: Tensor, position: Tensor, document: Tensor
    ) -> InputPhaseBanks:
        return InputPhaseBanks(
            self.token_bank(tokens),
            self.sequence_bank(tokens),
            self.provenance_bank(position, document),
            self.flag_bank(tokens),
        )

    def forward(
        self, tokens: Tensor, position: Tensor, document: Tensor
    ) -> HybridResidual:
        phase = self.banks(tokens, position, document).concatenate()
        scalar_shape = (*tokens.shape, self.layout.scalar_dimensions)
        scalar = Scalar(
            torch.zeros(scalar_shape, device=tokens.device, dtype=torch.float32)
        )
        return HybridResidual(phase, scalar)


class PhaseAttention(nn.Module):
    """Independent cosine attention with a branchless Kuramoto tangent value law."""

    def __init__(self, phase_dimensions: int, heads: int, max_step: float) -> None:
        super().__init__()
        if phase_dimensions % heads:
            raise ValueError("phase dimensions must divide evenly across heads")
        self.phase_dimensions = phase_dimensions
        self.heads = heads
        self.head_dimensions = phase_dimensions // heads
        self.max_step = max_step
        self.qkv_turn = nn.Linear(2 * phase_dimensions, 3 * phase_dimensions, bias=True)
        self.output = nn.Linear(phase_dimensions, phase_dimensions, bias=False)

    def forward(
        self, phase: Phase, observation: PhaseObservation
    ) -> PhaseAttentionResult:
        batch, length, _ = phase.radians.shape
        q_turn, k_turn, v_turn = self.qkv_turn(observation.features()).chunk(3, dim=-1)
        q_phase = retract_phase(
            Phase(phase.radians + self.max_step * torch.tanh(q_turn).float())
        )
        k_phase = retract_phase(
            Phase(phase.radians + self.max_step * torch.tanh(k_turn).float())
        )
        v_phase = retract_phase(
            Phase(phase.radians + self.max_step * torch.tanh(v_turn).float())
        )

        def heads(values: Tensor) -> Tensor:
            return values.view(
                batch, length, self.heads, self.head_dimensions
            ).transpose(1, 2)

        query = heads(q_phase.radians)
        key = heads(k_phase.radians)
        value = heads(v_phase.radians)
        score = (
            torch.matmul(torch.cos(query), torch.cos(key).transpose(-2, -1))
            + torch.matmul(torch.sin(query), torch.sin(key).transpose(-2, -1))
        ) / math.sqrt(self.head_dimensions)
        causal = torch.ones(
            length, length, device=score.device, dtype=torch.bool
        ).tril()
        weights = torch.softmax(
            score.float().masked_fill(~causal, float("-inf")), dim=-1
        )

        attended_sine = torch.matmul(weights, torch.sin(value))
        attended_cosine = torch.matmul(weights, torch.cos(value))
        target = heads(phase.radians.float())
        target_sine = torch.sin(target)
        target_cosine = torch.cos(target)
        tangent = target_cosine * attended_sine - target_sine * attended_cosine
        coherence_by_coordinate = (
            target_cosine * attended_cosine + target_sine * attended_sine
        )
        coherence = Coherence(coherence_by_coordinate.mean(dim=-1).transpose(1, 2))

        joined = tangent.transpose(1, 2).reshape(batch, length, self.phase_dimensions)
        increment = self.max_step * torch.tanh(self.output(joined).float())
        entropy = -(weights * torch.log(weights.clamp_min(1.0e-9))).sum(dim=-1).mean()
        return PhaseAttentionResult(PhaseIncrement(increment), coherence, entropy)


class ScalarAttention(nn.Module):
    """Ordinary causal SDPA on a scalar stream bootstrapped by phase observations."""

    def __init__(
        self, phase_dimensions: int, scalar_dimensions: int, heads: int
    ) -> None:
        super().__init__()
        if scalar_dimensions % heads:
            raise ValueError("scalar dimensions must divide evenly across heads")
        self.scalar_dimensions = scalar_dimensions
        self.heads = heads
        self.head_dimensions = scalar_dimensions // heads
        self.phase_context = nn.Linear(
            2 * phase_dimensions, scalar_dimensions, bias=True
        )
        self.qkv = nn.Linear(2 * scalar_dimensions, 3 * scalar_dimensions, bias=False)
        self.output = nn.Linear(scalar_dimensions, scalar_dimensions, bias=False)

    def forward(self, scalar: Scalar, observation: PhaseObservation) -> ScalarIncrement:
        batch, length, _ = scalar.values.shape
        phase_context = torch.tanh(self.phase_context(observation.features()))
        qkv_input = torch.cat((scalar.values, phase_context), dim=-1)
        qkv = self.qkv(qkv_input).view(
            batch, length, 3, self.heads, self.head_dimensions
        )
        query, key, value = qkv.unbind(dim=2)
        attended = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            is_causal=True,
        )
        joined = attended.transpose(1, 2).reshape(batch, length, self.scalar_dimensions)
        return ScalarIncrement(self.output(joined))


class PhaseToScalarMLP(nn.Module):
    def __init__(
        self,
        phase_dimensions: int,
        scalar_dimensions: int,
        heads: int,
        hidden_dimensions: int,
    ) -> None:
        super().__init__()
        input_dimensions = 2 * phase_dimensions + heads
        self.gate_value = nn.Linear(input_dimensions, 2 * hidden_dimensions, bias=True)
        self.output = nn.Linear(hidden_dimensions, scalar_dimensions, bias=False)

    def forward(
        self,
        observation: PhaseObservation,
        coherence: Coherence,
    ) -> ScalarIncrement:
        features = torch.cat((observation.features(), coherence.values), dim=-1)
        gate, value = self.gate_value(features).chunk(2, dim=-1)
        return ScalarIncrement(self.output(F.silu(gate) * value))


class PeriodicTangentMLP(nn.Module):
    """General periodic phase nonlinearity which emits only a tangent increment."""

    def __init__(
        self,
        phase_dimensions: int,
        scalar_dimensions: int,
        heads: int,
        hidden_dimensions: int,
        max_step: float,
    ) -> None:
        super().__init__()
        input_dimensions = 2 * phase_dimensions + scalar_dimensions + heads
        self.gate_value = nn.Linear(input_dimensions, 2 * hidden_dimensions, bias=True)
        self.output = nn.Linear(hidden_dimensions, phase_dimensions, bias=False)
        self.max_step = max_step

    def forward(
        self,
        scalar: Scalar,
        observation: PhaseObservation,
        coherence: Coherence,
    ) -> PhaseIncrement:
        features = torch.cat(
            (scalar.values, observation.features(), coherence.values), dim=-1
        )
        gate, value = self.gate_value(features).chunk(2, dim=-1)
        raw_increment = self.output(F.silu(gate) * value)
        return PhaseIncrement(self.max_step * torch.tanh(raw_increment).float())


class ScalarSwiGLU(nn.Module):
    def __init__(self, scalar_dimensions: int, hidden_dimensions: int) -> None:
        super().__init__()
        self.gate_value = nn.Linear(scalar_dimensions, 2 * hidden_dimensions, bias=True)
        self.output = nn.Linear(hidden_dimensions, scalar_dimensions, bias=False)

    def forward(self, scalar: Scalar) -> ScalarIncrement:
        gate, value = self.gate_value(scalar.values).chunk(2, dim=-1)
        return ScalarIncrement(self.output(F.silu(gate) * value))


class PhaseScalarBlock(nn.Module):
    def __init__(self, config: Config, layout: ResidualLayout) -> None:
        super().__init__()
        phase_dimensions = layout.phase_dimensions
        scalar_dimensions = layout.scalar_dimensions
        phase_hidden = max(
            phase_dimensions,
            config.mlp_ratio * phase_dimensions,
        )
        scalar_hidden = max(
            scalar_dimensions,
            config.mlp_ratio * scalar_dimensions,
        )
        self.scalar_attention_norm = nn.RMSNorm(scalar_dimensions)
        self.scalar_mlp_norm = nn.RMSNorm(scalar_dimensions)
        self.phase_attention = PhaseAttention(
            phase_dimensions, config.heads, config.phase_attention_max_step
        )
        self.scalar_attention = ScalarAttention(
            phase_dimensions, scalar_dimensions, config.heads
        )
        self.phase_to_scalar = PhaseToScalarMLP(
            phase_dimensions,
            scalar_dimensions,
            config.heads,
            scalar_hidden,
        )
        self.periodic_tangent_mlp = PeriodicTangentMLP(
            phase_dimensions,
            scalar_dimensions,
            config.heads,
            phase_hidden,
            config.phase_mlp_max_step,
        )
        self.scalar_mlp = ScalarSwiGLU(scalar_dimensions, scalar_hidden)

    def forward(self, state: HybridResidual) -> tuple[HybridResidual, Tensor]:
        observation = observe_phase(state.phase)
        normalized_scalar = Scalar(self.scalar_attention_norm(state.scalar.values))
        phase_attention = self.phase_attention(state.phase, observation)
        scalar_attention = self.scalar_attention(normalized_scalar, observation)
        scalar_cross = self.phase_to_scalar(observation, phase_attention.coherence)
        attention_increment = HybridIncrement(
            phase_attention.increment,
            ScalarIncrement(scalar_attention.values + scalar_cross.values),
        )
        state = apply_hybrid_increment(state, attention_increment)

        observation = observe_phase(state.phase)
        normalized_scalar = Scalar(self.scalar_mlp_norm(state.scalar.values))
        phase_mlp = self.periodic_tangent_mlp(
            normalized_scalar, observation, phase_attention.coherence
        )
        scalar_mlp = self.scalar_mlp(normalized_scalar)
        state = apply_hybrid_increment(state, HybridIncrement(phase_mlp, scalar_mlp))
        return state, phase_attention.attention_entropy


class MixedPhaseScalarDecoder(nn.Module):
    """Separable phase-prototype and scalar logits with an honest mixed output."""

    phase_prototypes: nn.Parameter
    phase_logit_scale: nn.Parameter

    def __init__(
        self,
        layout: ResidualLayout,
        token_codebook: Tensor,
    ) -> None:
        super().__init__()
        prototypes = torch.zeros(256, layout.phase_dimensions, dtype=torch.float32)
        prototypes[:, layout.banks.token_slice] = token_codebook
        self.phase_prototypes = nn.Parameter(prototypes)
        self.phase_logit_scale = nn.Parameter(torch.tensor(0.01, dtype=torch.float32))
        self.scalar_output = nn.Linear(layout.scalar_dimensions, 256, bias=False)
        self.phase_dimensions = layout.phase_dimensions

    def forward(self, state: HybridResidual) -> DecoderLogits:
        observation = observe_phase(state.phase)
        prototype_cosine = torch.cos(self.phase_prototypes.float())
        prototype_sine = torch.sin(self.phase_prototypes.float())
        phase_logits = (
            self.phase_logit_scale
            * (
                torch.matmul(observation.cosine, prototype_cosine.T)
                + torch.matmul(observation.sine, prototype_sine.T)
            )
            / math.sqrt(self.phase_dimensions)
        )
        scalar_logits = self.scalar_output(state.scalar.values)
        return DecoderLogits(phase_logits + scalar_logits, phase_logits, scalar_logits)

    @torch.no_grad()
    def retract_parameters_(self) -> None:
        self.phase_prototypes.copy_(retract_phase(Phase(self.phase_prototypes)).radians)


class PhaseScalarHybridByteLanguageModel(nn.Module):
    def __init__(self, config: Config, document_count: int) -> None:
        super().__init__()
        self.config = config
        self.layout = derive_layout(config)
        self.input_embedding = PhaseInputEmbedding(config, self.layout, document_count)
        self.blocks = nn.ModuleList(
            PhaseScalarBlock(config, self.layout) for _ in range(config.layers)
        )
        self.final_scalar_norm = nn.RMSNorm(self.layout.scalar_dimensions)
        self.decoder = MixedPhaseScalarDecoder(
            self.layout, self.input_embedding.token_codebook
        )
        self.apply(self._initialize_euclidean)

    @staticmethod
    def _initialize_euclidean(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            bias = cast(nn.Parameter | None, module.bias)
            if bias is not None:
                nn.init.zeros_(bias)

    def embed(
        self, tokens: Tensor, position: Tensor, document: Tensor
    ) -> HybridResidual:
        return self.input_embedding(tokens, position, document)

    def forward(
        self, tokens: Tensor, position: Tensor, document: Tensor
    ) -> DecoderLogits:
        state = self.embed(tokens, position, document)
        for block in self.blocks:
            state, _ = block(state)
        state = HybridResidual(
            state.phase,
            Scalar(self.final_scalar_norm(state.scalar.values)),
        )
        return self.decoder(state)

    @torch.no_grad()
    def retract_phase_parameters_(self) -> None:
        self.decoder.retract_parameters_()


class ParameterGeometry(str, Enum):
    EUCLIDEAN_WEIGHT = "euclidean_weight"
    SCALAR_BIAS = "scalar_bias"
    NORMALIZATION_GAIN = "normalization_gain"
    PHASE_ANGLE = "phase_angle"
    SCALAR_GAIN = "scalar_gain"


class ClassifiedParameter(NamedTuple):
    name: str
    parameter: nn.Parameter
    geometry: ParameterGeometry


def classify_parameters(model: nn.Module) -> list[ClassifiedParameter]:
    """Exhaustive semantic classification; unknown direct parameters are errors."""
    named_parameter = {
        id(parameter): name for name, parameter in model.named_parameters()
    }
    classified: list[ClassifiedParameter] = []
    seen: set[int] = set()
    modules = cast(Iterator[tuple[str, nn.Module]], model.named_modules())
    for module_name, module in modules:
        direct_parameters = module.named_parameters(recurse=False)
        for local_name, parameter in direct_parameters:
            identity = id(parameter)
            if identity in seen:
                continue
            seen.add(identity)
            full_name = named_parameter[identity]
            if isinstance(module, nn.Linear):
                geometry = (
                    ParameterGeometry.SCALAR_BIAS
                    if local_name == "bias"
                    else ParameterGeometry.EUCLIDEAN_WEIGHT
                )
            elif isinstance(module, nn.RMSNorm):
                geometry = ParameterGeometry.NORMALIZATION_GAIN
            elif isinstance(module, MixedPhaseScalarDecoder):
                if local_name == "phase_prototypes":
                    geometry = ParameterGeometry.PHASE_ANGLE
                elif local_name == "phase_logit_scale":
                    geometry = ParameterGeometry.SCALAR_GAIN
                else:
                    raise ValueError(f"unclassified decoder parameter {full_name}")
            else:
                location = f"{module_name}.{local_name}" if module_name else local_name
                raise TypeError(f"unclassified direct parameter {location}")
            classified.append(ClassifiedParameter(full_name, parameter, geometry))
    if seen != {id(parameter) for parameter in model.parameters()}:
        raise ValueError("parameter classification did not cover the model")
    return classified


def optimizer_parameter_groups(
    model: nn.Module,
    weight_decay: float,
) -> list[dict[str, object]]:
    classified = classify_parameters(model)
    groups: list[dict[str, object]] = []
    for geometry in ParameterGeometry:
        members = [item.parameter for item in classified if item.geometry is geometry]
        if not members:
            continue
        decay = weight_decay if geometry is ParameterGeometry.EUCLIDEAN_WEIGHT else 0.0
        groups.append(
            {
                "params": members,
                "weight_decay": decay,
                "geometry": geometry.value,
            }
        )
    return groups


def parameter_group_record(
    model: nn.Module, weight_decay: float
) -> list[dict[str, object]]:
    classified = classify_parameters(model)
    record: list[dict[str, object]] = []
    for geometry in ParameterGeometry:
        members = [item for item in classified if item.geometry is geometry]
        if not members:
            continue
        record.append(
            {
                "geometry": geometry.value,
                "parameter_tensors": len(members),
                "parameters": sum(item.parameter.numel() for item in members),
                "weight_decay": (
                    weight_decay
                    if geometry is ParameterGeometry.EUCLIDEAN_WEIGHT
                    else 0.0
                ),
            }
        )
    return record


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
    """Carve the same guarded, in-writing IID holdouts as the prior evil runner."""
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
    """Vectorized source-aware sampler retaining exact document byte offsets."""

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
        for index, document_bytes in enumerate(documents):
            padded[index, : document_bytes.numel()] = document_bytes
        self.documents = padded.to(device)
        self.lengths = torch.tensor(
            [document.numel() for document in documents], device=device
        )
        self.global_document = torch.tensor(
            [segment.document_index for segment in segments], device=device
        )
        self.document_offset = torch.tensor(
            [segment.document_offset for segment in segments], device=device
        )
        available = self.lengths - sequence_length - 1
        self.segment_probability = available / available.sum()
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


def learning_rate(config: Config, step: int) -> float:
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / max(1, config.warmup_steps)
    progress = min(
        1.0,
        (step - config.warmup_steps) / max(1, config.steps - config.warmup_steps),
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
    generator_state = sampler.generator.get_state()
    sampler.generator.manual_seed(sampler.seed)
    total = torch.zeros((), device=device)
    for _ in range(config.eval_batches):
        x, y, position, document = sampler.sample(config.batch_size)
        with torch.autocast(
            device.type,
            dtype=autocast_dtype(config.dtype),
            enabled=config.dtype != "float32",
        ):
            output = model(x, position, document)
            total += F.cross_entropy(output.total.flatten(0, 1), y.flatten()).float()
    sampler.generator.set_state(generator_state)
    model.train()
    return (total / config.eval_batches / math.log(2.0)).item()


def save_checkpoint(
    path: Path,
    raw_model: PhaseScalarHybridByteLanguageModel,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: Config,
    train_sampler: DocumentSampler,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "architecture_key": ARCHITECTURE_KEY,
            "architecture_schema_version": ARCHITECTURE_SCHEMA_VERSION,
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


def file_sha3_256(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_identity(root: Path) -> tuple[str, str]:
    def invoke(arguments: list[str]) -> bytes:
        result = subprocess.run(
            ["git", *arguments],
            cwd=root,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        return result.stdout if result.returncode == 0 else b""

    commit = invoke(["rev-parse", "HEAD"]).decode("ascii", errors="replace").strip()
    status = invoke(["status", "--porcelain=v1", "-z"])
    diff = invoke(["diff", "--binary", "HEAD"])
    dirty_fingerprint = hashlib.sha3_256(status + b"\0" + diff).hexdigest()
    return commit or "unavailable", dirty_fingerprint


def estimated_forward_flops_per_target(
    model: PhaseScalarHybridByteLanguageModel,
    sequence_length: int,
) -> int:
    linear_parameters = sum(
        module.weight.numel()
        for module in model.modules()
        if isinstance(module, nn.Linear)
    )
    phase = model.layout.phase_dimensions
    scalar = model.layout.scalar_dimensions
    per_layer_attention = 8 * sequence_length * phase + 4 * sequence_length * scalar
    return int(2 * linear_parameters + model.config.layers * per_layer_attention)


def run(
    config: Config,
    corpus_path: Path,
    spans_path: Path,
    output_path: Path,
    resume_path: Path | None,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("this wall-clock experiment requires CUDA")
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

    raw_model = PhaseScalarHybridByteLanguageModel(config, len(spans)).to(device)
    optimizer = torch.optim.AdamW(
        optimizer_parameter_groups(raw_model, config.weight_decay),
        lr=config.learning_rate,
        betas=(0.9, 0.95),
        fused=True,
    )
    first_step = 0
    if resume_path is not None:
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        if checkpoint.get("architecture_key") != ARCHITECTURE_KEY:
            raise ValueError("checkpoint belongs to a different architecture")
        if checkpoint.get("architecture_schema_version") != ARCHITECTURE_SCHEMA_VERSION:
            raise ValueError("checkpoint architecture schema differs")
        if checkpoint["config"] != asdict(config):
            raise ValueError("resume config differs from checkpoint config")
        raw_model.load_state_dict(checkpoint["model"])
        raw_model.retract_phase_parameters_()
        optimizer.load_state_dict(checkpoint["optimizer"])
        first_step = int(checkpoint["step"])
        torch.set_rng_state(checkpoint["torch_rng"])
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        random.setstate(checkpoint["python_rng"])
        train.generator.set_state(checkpoint["sampler_rng"])

    model: nn.Module = raw_model
    if config.compile_model:
        model = cast(
            nn.Module,
            torch.compile(
                raw_model, fullgraph=True, dynamic=False, mode="reduce-overhead"
            ),
        )

    sampler_state = train.generator.get_state()
    warmup_started = time.perf_counter()
    for _ in range(config.timing_warmup_updates):
        x, y, position, document = train.sample(config.batch_size)
        with torch.autocast(
            "cuda",
            dtype=autocast_dtype(config.dtype),
            enabled=config.dtype != "float32",
        ):
            warmup_output = model(x, position, document)
            warmup_loss = F.cross_entropy(
                warmup_output.total.flatten(0, 1), y.flatten()
            )
        warmup_loss.backward()
        optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    timing_warmup_seconds = time.perf_counter() - warmup_started
    train.generator.set_state(sampler_state)
    torch.cuda.reset_peak_memory_stats()

    root = Path(__file__).resolve().parents[2]
    git_commit, dirty_fingerprint = git_identity(root)
    source_path = Path(__file__).resolve()
    parameter_count = sum(parameter.numel() for parameter in raw_model.parameters())
    metadata = {
        "event": "start",
        "architecture_key": ARCHITECTURE_KEY,
        "architecture_schema_version": ARCHITECTURE_SCHEMA_VERSION,
        "config": asdict(config),
        "phase_dimensions": raw_model.layout.phase_dimensions,
        "scalar_dimensions": raw_model.layout.scalar_dimensions,
        "input_bank_layout": asdict(raw_model.layout.banks),
        "packing_content_hash": raw_model.input_embedding.token_codebook_hash,
        "packing_minimum_chordal_distance": (
            raw_model.input_embedding.token_minimum_chordal_distance
        ),
        "attention_mechanisms": ["cosine_kuramoto", "scalar_causal_sdpa"],
        "nonlinearities": ["periodic_tangent_swiglu", "scalar_swiglu"],
        "decoder": "phase_prototype_plus_scalar_linear",
        "parameter_groups_and_regularizers": parameter_group_record(
            raw_model, config.weight_decay
        ),
        "parameters": parameter_count,
        "estimated_forward_flops_per_target": estimated_forward_flops_per_target(
            raw_model, config.sequence_length
        ),
        "estimated_flops_note": "linear 2 FLOP/MAC plus explicit attention terms; trig omitted",
        "git_commit": git_commit,
        "dirty_worktree_fingerprint": dirty_fingerprint,
        "source_content_hash": file_sha3_256(source_path),
        "corpus_content_hash": file_sha3_256(corpus_path),
        "split_content_hash": file_sha3_256(spans_path),
        "optimizer_and_schedule": {
            "optimizer": "AdamW",
            "betas": [0.9, 0.95],
            "schedule": "warmup_then_cosine",
        },
        "seed": config.seed,
        "targets_per_update": config.targets_per_update,
        "timing_warmup_seconds": timing_warmup_seconds,
        "train_documents": [
            span.document_id for span in spans if span.split == "train"
        ],
        "iid_validation_segments": len(partitions.iid_validation),
        "ood_validation_documents": [
            span.document_id for span in spans if span.split == "val"
        ],
        "test_documents": [span.document_id for span in spans if span.split == "test"],
        "device": torch.cuda.get_device_name(),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    experiment_started = time.perf_counter()
    training_seconds = 0.0
    with output_path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(metadata, sort_keys=True) + "\n")
        log.flush()
        for step in range(first_step, config.steps):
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
                decoded = model(x, position, document)
                loss = F.cross_entropy(decoded.total.flatten(0, 1), y.flatten())
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                raw_model.parameters(), config.grad_clip
            )
            optimizer.step()
            raw_model.retract_phase_parameters_()
            torch.cuda.synchronize()
            training_seconds += time.perf_counter() - update_started

            completed = step + 1
            should_evaluate = config.eval_interval > 0 and (
                completed == 1
                or completed % config.eval_interval == 0
                or completed == config.steps
            )
            if should_evaluate:
                # Compiled outputs may alias CUDAGraph storage.  Materialize all
                # training diagnostics before validation performs another graph
                # replay and overwrites that storage.
                train_bpb = loss.float().item() / math.log(2.0)
                phase_logit_rms = decoded.phase.float().square().mean().sqrt().item()
                scalar_logit_rms = decoded.scalar.float().square().mean().sqrt().item()
                record = {
                    "event": "measurement",
                    "step": completed,
                    "train_bpb": train_bpb,
                    "validation_bpb": evaluate(model, iid_validation, config, device),
                    "ood_validation_bpb": evaluate(
                        model, ood_validation, config, device
                    ),
                    "phase_logit_rms": phase_logit_rms,
                    "scalar_logit_rms": scalar_logit_rms,
                    "gradient_norm": float(gradient_norm),
                    "learning_rate": rate,
                    "training_seconds": training_seconds,
                    "experiment_seconds": time.perf_counter() - experiment_started,
                    "targets_seen": completed * config.targets_per_update,
                    "targets_per_training_second": (
                        (completed - first_step)
                        * config.targets_per_update
                        / training_seconds
                    ),
                    "peak_memory_bytes": torch.cuda.max_memory_allocated(),
                }
                if completed == config.steps and config.score_test:
                    record["test_bpb"] = evaluate(model, test, config, device)
                log.write(json.dumps(record, sort_keys=True) + "\n")
                log.flush()
                print(json.dumps(record, sort_keys=True), flush=True)
            if config.checkpoint_interval > 0 and (
                completed % config.checkpoint_interval == 0 or completed == config.steps
            ):
                checkpoint_path = output_path.with_name(
                    f"{output_path.stem}.step-{completed:05d}.pt"
                )
                save_checkpoint(
                    checkpoint_path, raw_model, optimizer, completed, config, train
                )


def self_test() -> None:
    torch.manual_seed(7)
    config = Config(
        steps=1,
        batch_size=2,
        sequence_length=8,
        layers=2,
        model_width=48,
        heads=4,
        packing_candidate_factor=2,
        compile_model=False,
        dtype="float32",
    )
    model = PhaseScalarHybridByteLanguageModel(config, document_count=5)
    layout = model.layout
    assert layout.phase_dimensions == 32
    assert layout.scalar_dimensions == 16
    codebook = model.input_embedding.token_codebook
    alignment = torch.cos(codebook).mean(dim=-1)
    assert bool(torch.all(alignment >= config.packing_hemisphere_margin - 1.0e-6))
    assert model.input_embedding.token_minimum_chordal_distance > 0.0

    tokens = torch.randint(256, (2, 8))
    positions = torch.arange(8).expand(2, -1)
    documents = torch.tensor((0, 1))
    embedded = model.embed(tokens, positions, documents)
    assert embedded.phase.radians.shape == (2, 8, 32)
    assert embedded.scalar.values.shape == (2, 8, 16)
    torch.testing.assert_close(
        embedded.scalar.values,
        torch.zeros_like(embedded.scalar.values),
        rtol=0,
        atol=0,
    )
    banks = model.input_embedding.banks(tokens, positions, documents)
    assert banks.concatenate().radians.shape[-1] == layout.phase_dimensions

    decoded = model(tokens, positions, documents)
    assert decoded.total.shape == (2, 8, 256)
    loss = F.cross_entropy(decoded.total.flatten(0, 1), torch.randint(256, (16,)))
    loss.backward()
    assert torch.isfinite(loss)
    invalid_gradients = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
        and (parameter.grad is None or not bool(torch.isfinite(parameter.grad).all()))
    ]
    assert not invalid_gradients, f"missing or nonfinite gradients: {invalid_gradients}"

    classified = classify_parameters(model)
    geometry = {item.name: item.geometry for item in classified}
    assert geometry["decoder.phase_prototypes"] is ParameterGeometry.PHASE_ANGLE
    assert geometry["decoder.phase_logit_scale"] is ParameterGeometry.SCALAR_GAIN
    groups = optimizer_parameter_groups(model, config.weight_decay)
    for group in groups:
        expected = (
            config.weight_decay
            if group["geometry"] == ParameterGeometry.EUCLIDEAN_WEIGHT.value
            else 0.0
        )
        assert group["weight_decay"] == expected

    with torch.no_grad():
        model.decoder.phase_prototypes.add_(11.0 * math.tau)
    model.retract_phase_parameters_()
    prototypes = model.decoder.phase_prototypes.detach()
    assert float(prototypes.min()) >= -math.pi
    assert float(prototypes.max()) < math.pi
    shifted = Phase(torch.randn(4, 7) + 17.0 * math.tau)
    retracted = retract_phase(shifted)
    torch.testing.assert_close(
        torch.cos(shifted.radians),
        torch.cos(retracted.radians),
        rtol=2.0e-5,
        atol=2.0e-5,
    )

    compile_model = PhaseScalarHybridByteLanguageModel(config, document_count=5)
    compiled = torch.compile(
        compile_model, backend="eager", fullgraph=True, dynamic=False
    )
    compiled_output = compiled(tokens, positions, documents)
    assert compiled_output.total.shape == (2, 8, 256)
    print(
        json.dumps(
            {
                "event": "self_test_passed",
                "parameters": sum(
                    parameter.numel() for parameter in model.parameters()
                ),
                "phase_dimensions": layout.phase_dimensions,
                "scalar_dimensions": layout.scalar_dimensions,
                "packing_minimum_chordal_distance": (
                    model.input_embedding.token_minimum_chordal_distance
                ),
                "compile_backend": "eager_fullgraph",
            },
            sort_keys=True,
        )
    )


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--model-width", type=int, default=256)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--mlp-ratio", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260804)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=64)
    parser.add_argument("--checkpoint-interval", type=int, default=1_000)
    parser.add_argument("--packing-candidate-factor", type=int, default=4)
    parser.add_argument("--packing-hemisphere-margin", type=float, default=0.01)
    parser.add_argument("--coordinate-arc-width", type=float, default=0.5 * math.pi)
    parser.add_argument("--score-test", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument(
        "--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16"
    )
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--spans", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    if args.self_test:
        self_test()
        return
    root = Path(__file__).resolve().parents[2]
    config = Config(
        seed=args.seed,
        steps=args.steps,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        layers=args.layers,
        model_width=args.model_width,
        heads=args.heads,
        mlp_ratio=args.mlp_ratio,
        eval_interval=args.eval_interval,
        eval_batches=args.eval_batches,
        checkpoint_interval=args.checkpoint_interval,
        score_test=args.score_test,
        compile_model=not args.no_compile,
        dtype=args.dtype,
        packing_candidate_factor=args.packing_candidate_factor,
        packing_hemisphere_margin=args.packing_hemisphere_margin,
        coordinate_arc_width=args.coordinate_arc_width,
    )
    corpus = args.corpus or (
        root / "data" / "phase_prose_corpus_v2_20260804T235352NYC_23e139d6c69c.txt"
    )
    spans = args.spans or (
        root / "data" / "phase_prose_spans_v2_20260804T235352NYC_27e4e4c6bc5d.tsv"
    )
    output = args.output or root / "logs" / "evil_phase_scalar_hybrid_v0.jsonl"
    run(config, corpus, spans, output, args.resume)


if __name__ == "__main__":
    main()
