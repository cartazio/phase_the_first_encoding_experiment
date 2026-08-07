"""Typed sequence facts and first-layer token facts.

Sequence position is observed by every layer. Document structure and byte class
initialize mutable phase lanes and are not re-supplied after embedding.

Author: Carter Schonwald
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass
from enum import IntEnum

import torch
from torch import Tensor, nn

from .geometry import Phase

CONTEXT_POSITIONS = 257
OPEN_ARC_DENOMINATOR = CONTEXT_POSITIONS + 2
SEMANTIC_CLASS_DENOMINATOR = 9


def require_device_predicate(predicate: Tensor, message: str) -> None:
    """Check a scalar predicate without forcing CUDA work back to the host."""
    if predicate.device.type == "cuda":
        # PyTorch exposes the CUDA-native assertion but omits it from its type stub.
        torch._assert_async(  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
            predicate, message
        )
    elif not bool(predicate):
        raise ValueError(message)


class ByteSemanticClass(IntEnum):
    """Seven semantic states plus the undefined/unavailable zero sentinel."""

    UNDEFINED_OR_UNAVAILABLE = 0
    LETTER = 1
    NUMBER = 2
    FUNCTIONAL_WHITESPACE = 3
    PUNCTUATION = 4
    SYMBOL = 5
    CONTROL = 6
    OTHER = 7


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
class ByteClassPhase:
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
    byte_class: ByteClassPhase

    def phase_lanes(self) -> Phase:
        """Return the three direct phase lanes used at initialization."""
        phase_tensors = (
            self.word_in_sentence.phase.radians,
            self.sentence_in_paragraph.phase.radians,
            self.byte_class.phase.radians,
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


def _classify_cp1252_byte(value: int) -> ByteSemanticClass:
    try:
        character = bytes((value,)).decode("cp1252")
    except UnicodeDecodeError:
        return ByteSemanticClass.UNDEFINED_OR_UNAVAILABLE
    if character.isspace():
        return ByteSemanticClass.FUNCTIONAL_WHITESPACE
    if character.isalpha():
        return ByteSemanticClass.LETTER
    if character.isnumeric():
        return ByteSemanticClass.NUMBER
    category_family = unicodedata.category(character)[0]
    if category_family == "P":
        return ByteSemanticClass.PUNCTUATION
    if category_family == "S":
        return ByteSemanticClass.SYMBOL
    if category_family == "C":
        return ByteSemanticClass.CONTROL
    return ByteSemanticClass.OTHER


def cp1252_semantic_class_table() -> Tensor:
    """Return the exhaustive byte-to-class table as integer class indices."""
    return torch.tensor(
        [_classify_cp1252_byte(value) for value in range(256)],
        dtype=torch.int64,
    )


class CP1252SemanticClassifier(nn.Module):
    """Map bytes to one fixed open-first-quadrant semantic phase."""

    class_table: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "class_table", cp1252_semantic_class_table(), persistent=True
        )

    def forward(self, tokens: Tensor) -> ByteClassPhase:
        _require_integer(tokens, "byte tokens")
        if bool(((tokens < 0) | (tokens > 255)).any()):
            raise ValueError("byte tokens must lie in 0..255")
        classes = self.class_table[tokens.to(torch.int64)]
        radians = 0.5 * math.pi * classes.float() / SEMANTIC_CLASS_DENOMINATOR
        return ByteClassPhase(Phase(radians.unsqueeze(-1)))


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
