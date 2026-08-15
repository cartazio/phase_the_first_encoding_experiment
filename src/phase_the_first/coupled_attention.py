"""Coupled phase/scalar attention with typed two-by-two output mixing.

Each head owns two routing computations over the same token state:

* phase routing compares unit phases, uses a value phase to orient a real
  payload, and projects the routed payload into the receiver's phase frame;
* real routing uses ordinary dot-product attention.

The routed phase and real aggregates then pass through four distinct real
output maps: phase-to-phase, real-to-phase, phase-to-real, and real-to-real.
Phase-targeting maps emit tangent angles, so the persistent phase residual
remains amplitude-free.

Author: Carter Schonwald
Architecture: ``coupled_phase_scalar_attention.v0``
"""

from __future__ import annotations

import math
from enum import Enum
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .geometry import (
    HybridIncrement,
    HybridResidual,
    PhaseIncrement,
    Scalar,
    ScalarIncrement,
    observe_phase,
)


class AttentionPathTreatment(str, Enum):
    """Select a controlled subset of learned attention output paths."""

    NONE = "none"
    CROSS_ONLY = "cross_only"
    DIAGONAL_ONLY = "diagonal_only"
    PHASE_TO_PHASE = "phase_to_phase"
    PHASE_TO_SCALAR = "phase_to_scalar"
    PHASE_TO_SCALAR_ONLY = "phase_to_scalar_only"
    SCALAR_TO_PHASE = "scalar_to_phase"
    SCALAR_TO_SCALAR = "scalar_to_scalar"
    SCALAR_TO_SCALAR_ONLY = "scalar_to_scalar_only"


class LocalPhaseCoordinates(NamedTuple):
    """Signed coordinates of an oriented real payload in a phase frame."""

    parallel: Tensor
    transverse: Tensor


class CoupledAttentionTelemetry(NamedTuple):
    phase_attention_entropy: Tensor
    real_attention_entropy: Tensor
    interference_ledger: Tensor


class CoupledAttentionResult(NamedTuple):
    increment: HybridIncrement
    telemetry: CoupledAttentionTelemetry


def _coordinates_in_phase_frame(
    real: Tensor,
    imaginary: Tensor,
    frame_cosine: Tensor,
    frame_sine: Tensor,
) -> LocalPhaseCoordinates:
    parallel = frame_cosine * real + frame_sine * imaginary
    transverse = frame_cosine * imaginary - frame_sine * real
    return LocalPhaseCoordinates(parallel, transverse)


def project_oriented_real(
    payload: Tensor,
    orientation_cosine: Tensor,
    orientation_sine: Tensor,
    frame_cosine: Tensor,
    frame_sine: Tensor,
) -> LocalPhaseCoordinates:
    """Orient a real payload, then project it into a second phase frame.

    The tensors may contain arbitrary leading dimensions as long as PyTorch can
    broadcast them.  If ``orientation`` and ``frame`` are rotated together, the
    returned signed coordinates are unchanged.
    """

    oriented_real = payload * orientation_cosine
    oriented_imaginary = payload * orientation_sine
    return _coordinates_in_phase_frame(
        oriented_real,
        oriented_imaginary,
        frame_cosine,
        frame_sine,
    )


class CoupledPhaseScalarAttention(nn.Module):
    """Two native routers followed by a typed two-by-two output projection.

    A head is one pair of phase/real relationship detectors.  It is not one of
    the four source-to-target paths: those paths are the learned output maps
    applied after every head has formed its native aggregate.
    """

    def __init__(
        self,
        phase_dimensions: int,
        scalar_dimensions: int,
        heads: int,
        *,
        causal: bool = True,
        max_phase_step: float = 0.125 * math.pi,
        path_treatment: AttentionPathTreatment = AttentionPathTreatment.NONE,
    ) -> None:
        super().__init__()
        if phase_dimensions < 1 or scalar_dimensions < 1:
            raise ValueError("phase and scalar dimensions must both be positive")
        if heads < 1:
            raise ValueError("head count must be positive")
        if phase_dimensions % heads:
            raise ValueError("phase dimensions must divide evenly across heads")
        if scalar_dimensions % heads:
            raise ValueError("scalar dimensions must divide evenly across heads")

        self.phase_dimensions = phase_dimensions
        self.scalar_dimensions = scalar_dimensions
        self.heads = heads
        self.phase_head_dimensions = phase_dimensions // heads
        self.scalar_head_dimensions = scalar_dimensions // heads
        self.causal = causal
        self.max_phase_step = max_phase_step
        self.path_treatment = path_treatment

        joint_dimensions = 2 * phase_dimensions + scalar_dimensions
        self.scalar_input_norm = nn.RMSNorm(scalar_dimensions)
        self.phase_qkv_turn = nn.Linear(
            joint_dimensions, 3 * phase_dimensions, bias=True
        )
        self.oriented_real_value = nn.Linear(
            joint_dimensions, phase_dimensions, bias=False
        )
        self.real_qkv = nn.Linear(joint_dimensions, 3 * scalar_dimensions, bias=True)

        phase_source_dimensions = 2 * phase_dimensions
        self.phase_from_phase = nn.Linear(
            phase_source_dimensions, phase_dimensions, bias=False
        )
        self.phase_from_real = nn.Linear(
            scalar_dimensions, phase_dimensions, bias=False
        )
        self.scalar_from_phase = nn.Linear(
            phase_source_dimensions, scalar_dimensions, bias=False
        )
        self.scalar_from_real = nn.Linear(
            scalar_dimensions, scalar_dimensions, bias=False
        )

    @staticmethod
    def _attention_weights(scores: Tensor, causal: bool) -> Tensor:
        if causal:
            query_length = scores.shape[-2]
            key_length = scores.shape[-1]
            mask = torch.ones(
                query_length,
                key_length,
                dtype=torch.bool,
                device=scores.device,
            ).tril()
            scores = scores.masked_fill(~mask, float("-inf"))
        return torch.softmax(scores.float(), dim=-1)

    @staticmethod
    def _entropy(weights: Tensor) -> Tensor:
        return -(weights * torch.log(weights.clamp_min(1.0e-9))).sum(dim=-1).mean()

    def _interference_ledger(
        self,
        scores: Tensor,
        weights: Tensor,
        oriented_payload: Tensor,
        attended_real: Tensor,
        attended_imaginary: Tensor,
    ) -> Tensor:
        """Retain what normalized complex aggregation would otherwise erase."""
        payload_mass = torch.matmul(weights, oriented_payload.abs()).mean(dim=-1)
        squared_resultant = (
            attended_real.float().square() + attended_imaginary.float().square()
        )
        magnitude_floor = 1.0e-6
        resultant = (
            torch.sqrt(squared_resultant + magnitude_floor**2) - magnitude_floor
        ).mean(dim=-1)
        canceled_mass = (payload_mass - resultant).clamp_min(0.0)
        coherence = resultant / payload_mass.clamp_min(1.0e-6)
        entropy = -(
            weights * torch.log(weights.clamp_min(1.0e-9))
        ).sum(dim=-1)

        key_count = scores.shape[-1]
        if self.causal:
            query_count = scores.shape[-2]
            mask = torch.ones(
                query_count,
                key_count,
                dtype=torch.bool,
                device=scores.device,
            ).tril()
            masked_scores = scores.masked_fill(~mask, float("-inf"))
            valid_keys = mask.sum(dim=-1).to(scores.dtype)
        else:
            masked_scores = scores
            valid_keys = torch.full(
                (scores.shape[-2],),
                key_count,
                dtype=scores.dtype,
                device=scores.device,
            )
        log_mean_exp_score = torch.logsumexp(masked_scores.float(), dim=-1)
        log_mean_exp_score = log_mean_exp_score - torch.log(valid_keys.float())
        return torch.stack(
            (
                payload_mass,
                resultant,
                canceled_mass,
                coherence,
                entropy,
                log_mean_exp_score,
            ),
            dim=-1,
        ).transpose(1, 2)

    def _phase_heads(self, values: Tensor) -> Tensor:
        batch, length, _ = values.shape
        return values.view(
            batch, length, self.heads, self.phase_head_dimensions
        ).transpose(1, 2)

    def _real_heads(self, values: Tensor) -> Tensor:
        batch, length, _ = values.shape
        return values.view(
            batch, length, self.heads, self.scalar_head_dimensions
        ).transpose(1, 2)

    def forward(self, state: HybridResidual) -> CoupledAttentionResult:
        observation = observe_phase(state.phase)
        normalized_scalar = Scalar(self.scalar_input_norm(state.scalar.values))
        joint = torch.cat(
            (
                observation.sine,
                observation.cosine,
                normalized_scalar.values,
            ),
            dim=-1,
        )

        q_turn, k_turn, v_turn = self.phase_qkv_turn(joint).chunk(3, dim=-1)
        base_angles = state.phase.radians.float()
        query_angles = base_angles + math.pi * torch.tanh(q_turn.float())
        key_angles = base_angles + math.pi * torch.tanh(k_turn.float())
        value_angles = base_angles + math.pi * torch.tanh(v_turn.float())

        query_cosine = self._phase_heads(torch.cos(query_angles))
        query_sine = self._phase_heads(torch.sin(query_angles))
        key_cosine = self._phase_heads(torch.cos(key_angles))
        key_sine = self._phase_heads(torch.sin(key_angles))
        value_cosine = self._phase_heads(torch.cos(value_angles))
        value_sine = self._phase_heads(torch.sin(value_angles))
        oriented_real_value = self._phase_heads(self.oriented_real_value(joint))

        phase_scores = (
            torch.matmul(query_cosine, key_cosine.transpose(-2, -1))
            + torch.matmul(query_sine, key_sine.transpose(-2, -1))
        ) / math.sqrt(self.phase_head_dimensions)
        phase_weights = self._attention_weights(phase_scores, self.causal)
        phase_attended_real = torch.matmul(
            phase_weights, oriented_real_value * value_cosine
        )
        phase_attended_imaginary = torch.matmul(
            phase_weights, oriented_real_value * value_sine
        )
        local = _coordinates_in_phase_frame(
            phase_attended_real,
            phase_attended_imaginary,
            query_cosine,
            query_sine,
        )

        batch, _, length, _ = local.parallel.shape

        def join_phase_heads(values: Tensor) -> Tensor:
            return values.transpose(1, 2).reshape(batch, length, self.phase_dimensions)

        phase_source = torch.cat(
            (
                join_phase_heads(local.parallel),
                join_phase_heads(local.transverse),
            ),
            dim=-1,
        )

        real_query, real_key, real_value = self.real_qkv(joint).chunk(3, dim=-1)
        real_query_heads = self._real_heads(real_query)
        real_key_heads = self._real_heads(real_key)
        real_value_heads = self._real_heads(real_value)
        real_scores = torch.matmul(
            real_query_heads, real_key_heads.transpose(-2, -1)
        ) / math.sqrt(self.scalar_head_dimensions)
        real_weights = self._attention_weights(real_scores, self.causal)
        attended_real = torch.matmul(real_weights, real_value_heads)
        real_source = attended_real.transpose(1, 2).reshape(
            batch, length, self.scalar_dimensions
        )

        if self.path_treatment in (
            AttentionPathTreatment.PHASE_TO_SCALAR_ONLY,
            AttentionPathTreatment.SCALAR_TO_SCALAR_ONLY,
        ):
            phase_increment = torch.zeros_like(base_angles)
        elif self.path_treatment in (
            AttentionPathTreatment.PHASE_TO_PHASE,
            AttentionPathTreatment.CROSS_ONLY,
        ):
            phase_increment = self.phase_from_real(real_source)
        elif self.path_treatment in (
            AttentionPathTreatment.SCALAR_TO_PHASE,
            AttentionPathTreatment.DIAGONAL_ONLY,
        ):
            phase_increment = self.phase_from_phase(phase_source)
        else:
            phase_increment = self.phase_from_phase(phase_source)
            phase_increment = phase_increment + self.phase_from_real(real_source)
        phase_increment = self.max_phase_step * torch.tanh(phase_increment.float())
        if self.path_treatment is AttentionPathTreatment.PHASE_TO_SCALAR_ONLY:
            scalar_increment = self.scalar_from_phase(phase_source)
        elif self.path_treatment is AttentionPathTreatment.PHASE_TO_SCALAR:
            scalar_increment = self.scalar_from_real(real_source)
        elif self.path_treatment in (
            AttentionPathTreatment.SCALAR_TO_SCALAR,
            AttentionPathTreatment.CROSS_ONLY,
        ):
            scalar_increment = self.scalar_from_phase(phase_source)
        elif self.path_treatment in (
            AttentionPathTreatment.SCALAR_TO_SCALAR_ONLY,
            AttentionPathTreatment.DIAGONAL_ONLY,
        ):
            scalar_increment = self.scalar_from_real(real_source)
        else:
            scalar_increment = self.scalar_from_phase(phase_source)
            scalar_increment = scalar_increment + self.scalar_from_real(real_source)

        increment = HybridIncrement(
            PhaseIncrement(phase_increment.float()),
            ScalarIncrement(scalar_increment),
        )
        telemetry = CoupledAttentionTelemetry(
            self._entropy(phase_weights),
            self._entropy(real_weights),
            self._interference_ledger(
                phase_scores,
                phase_weights,
                oriented_real_value,
                phase_attended_real,
                phase_attended_imaginary,
            ),
        )
        return CoupledAttentionResult(increment, telemetry)
