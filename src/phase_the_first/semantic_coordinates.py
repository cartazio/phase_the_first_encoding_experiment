"""Typed sequence facts and first-layer token facts.

Sequence position is observed by every layer. Document structure and class-run
kind initialize mutable phase lanes and are not re-supplied after embedding.

Author: Carter Schonwald
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from .geometry import Phase

CONTEXT_POSITIONS = 257
OPEN_ARC_DENOMINATOR = CONTEXT_POSITIONS + 2
CLASS_RUN_KINDS = 4
CLASS_RUN_PHASE_DENOMINATOR = CLASS_RUN_KINDS + 2


def require_device_predicate(predicate: Tensor, message: str) -> None:
    """Check a scalar predicate without forcing CUDA work back to the host."""
    if predicate.device.type == "cuda":
        # PyTorch exposes the CUDA-native assertion but omits it from its type stub.
        torch._assert_async(  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
            predicate, message
        )
    elif not bool(predicate):
        raise ValueError(message)


@dataclass(frozen=True)
class ContextPositionPhase:
    phase: Phase


@dataclass(frozen=True)
class WordInSentencePhase:
    phase: Phase


@dataclass(frozen=True)
class SentenceInParagraphPhase:
    phase: Phase


@dataclass(frozen=True)
class ClassRunKindPhase:
    """Class-run kind inherited by each byte from its containing grapheme."""

    phase: Phase


@dataclass(frozen=True)
class LayerSequencePosition:
    """Exact window position re-supplied to every transformer block."""

    context: ContextPositionPhase

    def radians(self) -> Tensor:
        """Return the single phase lane without rectangularizing it."""
        radians = self.context.phase.radians
        if radians.shape[-1] != 1:
            raise ValueError("sequence position must contain exactly one phase lane")
        require_device_predicate(
            torch.isfinite(radians).all(), "sequence position phase must be finite"
        )
        return radians


@dataclass(frozen=True)
class TokenInputFacts:
    """Document and byte facts consumed only by initial token embedding."""

    word_in_sentence: WordInSentencePhase
    sentence_in_paragraph: SentenceInParagraphPhase
    class_run_kind: ClassRunKindPhase

    def phase_lanes(self) -> Phase:
        """Return the three direct phase lanes used at initialization."""
        phase_tensors = (
            self.word_in_sentence.phase.radians,
            self.sentence_in_paragraph.phase.radians,
            self.class_run_kind.phase.radians,
        )
        token_axes = phase_tensors[0].shape[:-1]
        device = phase_tensors[0].device
        for value in phase_tensors:
            if value.shape != (*token_axes, 1):
                raise ValueError("every token input fact must have one aligned lane")
            if value.device != device:
                raise ValueError("token input facts must share one device")
            require_device_predicate(
                torch.isfinite(value).all(), "token input fact phases must be finite"
            )
        return Phase(torch.cat(phase_tensors, dim=-1))


def _require_integer(value: Tensor, name: str) -> None:
    if value.dtype == torch.bool or value.is_floating_point() or value.is_complex():
        raise TypeError(f"{name} must use a non-boolean integer dtype")


def _open_first_quadrant_phase(q: Tensor, available: Tensor | None = None) -> Phase:
    value = q.float()
    active = torch.ones_like(value, dtype=torch.bool)
    if available is not None:
        if available.shape != value.shape:
            raise ValueError("coordinate availability mask must match coordinate shape")
        active = available.bool()
    if bool((((value <= 0.0) | (value >= 1.0)) & active).any()):
        raise ValueError("active coordinate values must lie strictly inside (0, 1)")
    radians = torch.where(active, 0.5 * math.pi * value, torch.zeros_like(value))
    return Phase(radians.unsqueeze(-1))


def class_run_kind_phase(
    kind: Tensor, available: Tensor | None = None
) -> ClassRunKindPhase:
    """Encode a contextual four-way class-run kind on an open phase arc."""
    _require_integer(kind, "class-run kind")
    active = torch.ones_like(kind, dtype=torch.bool)
    if available is not None:
        if available.shape != kind.shape:
            raise ValueError("class-run availability must match kind shape")
        active = available.bool()
    if bool((((kind < 0) | (kind >= CLASS_RUN_KINDS)) & active).any()):
        raise ValueError("active class-run kind lies outside 0..3")
    safe_kind = torch.where(active, kind, torch.zeros_like(kind))
    q = (safe_kind.float() + 1.0) / CLASS_RUN_PHASE_DENOMINATOR
    return ClassRunKindPhase(_open_first_quadrant_phase(q, active))


def _require_context_position(position: Tensor) -> None:
    _require_integer(position, "context position")
    if bool(((position < 0) | (position >= CONTEXT_POSITIONS)).any()):
        raise ValueError("context position is outside 0..256")


def context_position_phase(position: Tensor) -> ContextPositionPhase:
    """Encode exact context position `t` on the open interval as `(t+1)/259`."""
    _require_context_position(position)
    q = (position.float() + 1.0) / OPEN_ARC_DENOMINATOR
    return ContextPositionPhase(_open_first_quadrant_phase(q))


def _hierarchy_phase(
    index: Tensor, item_count: Tensor, available: Tensor | None = None
) -> Phase:
    _require_integer(index, "hierarchy index")
    _require_integer(item_count, "hierarchy item count")
    if index.shape != item_count.shape:
        raise ValueError("hierarchy indices and counts must have aligned shapes")
    active = torch.ones_like(index, dtype=torch.bool)
    if available is not None:
        if available.shape != index.shape:
            raise ValueError("hierarchy availability must match hierarchy shape")
        active = available.bool()
    if bool(((item_count <= 0) & active).any()):
        raise ValueError("active hierarchy item counts must be positive")
    if bool((((index < 0) | (index >= item_count)) & active).any()):
        raise ValueError("active hierarchy index must identify a containing item")
    safe_count = torch.where(active, item_count, torch.ones_like(item_count))
    safe_index = torch.where(active, index, torch.zeros_like(index))
    q = (safe_index.float() + 1.0) / (safe_count.float() + 2.0)
    return _open_first_quadrant_phase(q, active)


def word_in_sentence_phase(
    index: Tensor, item_count: Tensor, available: Tensor | None = None
) -> WordInSentencePhase:
    return WordInSentencePhase(_hierarchy_phase(index, item_count, available))


def sentence_in_paragraph_phase(
    index: Tensor, item_count: Tensor, available: Tensor | None = None
) -> SentenceInParagraphPhase:
    return SentenceInParagraphPhase(_hierarchy_phase(index, item_count, available))
