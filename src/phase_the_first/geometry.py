"""Typed phase/scalar geometry and its algebraic operations.

Author: Carter Schonwald
Provenance: extracted without semantic changes from ``phase_scalar_hybrid.py``
at Git commit ``88ac608``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple, Protocol

import torch
from torch import Tensor


# Structural only to keep the stable geometry layer independent of runner Config.
class _LayoutConfig(Protocol):
    @property
    def model_width(self) -> int: ...

    @property
    def heads(self) -> int: ...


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


def derive_layout(config: _LayoutConfig) -> ResidualLayout:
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


def apply_integer_character_map(
    phase: Phase,
    integer_modes: Tensor,
    offset: Phase | None = None,
) -> Phase:
    """Apply an intrinsic torus character map ``A theta + offset``.

    Integer entries are required: only integer winding numbers make the result
    independent of which full-turn representative was supplied for an input.
    The final two axes are ``output_character x input_character``.
    """
    if integer_modes.ndim != 2:
        raise ValueError("integer character modes must be a matrix")
    if integer_modes.shape[-1] != phase.radians.shape[-1]:
        raise ValueError("character map input dimension differs from phase state")
    if integer_modes.is_floating_point() or integer_modes.is_complex():
        raise TypeError("character winding numbers must use an integer dtype")
    radians = torch.matmul(
        phase.radians.float(),
        integer_modes.to(device=phase.radians.device, dtype=torch.float32).T,
    )
    if offset is not None:
        radians = radians + offset.radians.float()
    return retract_phase(Phase(radians))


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
