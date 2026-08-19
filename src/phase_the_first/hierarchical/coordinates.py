# pyright: strict

"""Typed sequence-arrival and source-provenance coordinate definitions.

Author: Carter Schonwald
Provenance: extracted without numerical changes from ``hierarchical/suite.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

# Establish deterministic CUDA policy before importing Torch.
# isort: off
from .bootstrap import establish_deterministic_cuda_environment

_ = establish_deterministic_cuda_environment()
# isort: on

import torch
from torch import Tensor

PROSE_SEQUENCE_RELATION_MODULI: tuple[int, ...] = (67, 71, 73, 79)
PARAGRAPH_CRT_MODULI: tuple[int, int] = (97, 101)
PARAGRAPH_CAPACITY = 97 * 101
LINE_LOCAL_MODULUS = 127
BYTE_LOCAL_MODULUS = 127
PROSE_PROVENANCE_RELATION_MODULI: tuple[int, ...] = (
    *PARAGRAPH_CRT_MODULI,
    LINE_LOCAL_MODULUS,
    BYTE_LOCAL_MODULUS,
)
PROSE_ATTENTION_RELATION_MODULI: tuple[int, ...] = (
    *PROSE_SEQUENCE_RELATION_MODULI,
    *PROSE_PROVENANCE_RELATION_MODULI,
)
PROSE_ATTENTION_RELATION_FACTORS: tuple[str, ...] = (
    "sequence_mod_67",
    "sequence_mod_71",
    "sequence_mod_73",
    "sequence_mod_79",
    "paragraph_mod_97",
    "paragraph_mod_101",
    "line_within_paragraph_mod_127",
    "byte_within_line_mod_127",
)
PROSE_CONTEXT_FLAG_NAMES: tuple[str, ...] = (
    "document_start",
    "line_start",
    "paragraph_start",
    "word_start",
    "after_sentence_terminal",
    "indentation",
    "utf8_continuation",
    "ascii_uppercase",
)


@dataclass(frozen=True, slots=True)
class SourceProvenance:
    """Parent-local source hierarchy; document identity stays categorical."""

    values: Tensor

    def __post_init__(self) -> None:
        if self.values.ndim < 1 or self.values.shape[-1] != 3:
            raise ValueError("source provenance requires (..., 3) hierarchy values")
        if bool(self.values.lt(0).any()):
            raise ValueError("source provenance ordinals must be nonnegative")

    @property
    def paragraph(self) -> Tensor:
        return self.values[..., 0]

    @property
    def line_within_paragraph(self) -> Tensor:
        return self.values[..., 1]

    @property
    def byte_within_line(self) -> Tensor:
        return self.values[..., 2]


def hierarchical_path_exact_masks(
    predicted: SourceProvenance, target: SourceProvenance
) -> tuple[Tensor, Tensor, Tensor]:
    """Exactness for paragraph, paragraph/line, and full provenance paths."""
    if predicted.values.shape != target.values.shape:
        raise ValueError("predicted/target provenance shape mismatch")
    paragraph_exact = predicted.paragraph.eq(target.paragraph)
    line_exact = paragraph_exact & predicted.line_within_paragraph.eq(
        target.line_within_paragraph
    )
    byte_exact = line_exact & predicted.byte_within_line.eq(target.byte_within_line)
    return paragraph_exact, line_exact, byte_exact


def hierarchical_innovation_masks(
    source: SourceProvenance,
    candidate: SourceProvenance,
    horizon: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Deviation from the same-parent, no-boundary H-step continuation."""
    if horizon <= 0:
        raise ValueError("innovation horizon must be positive")
    if source.values.shape != candidate.values.shape:
        raise ValueError("source/candidate provenance shape mismatch")
    paragraph_innovation = candidate.paragraph.ne(source.paragraph)
    line_innovation = paragraph_innovation | candidate.line_within_paragraph.ne(
        source.line_within_paragraph
    )
    byte_innovation = line_innovation | candidate.byte_within_line.ne(
        source.byte_within_line + horizon
    )
    return paragraph_innovation, line_innovation, byte_innovation


@dataclass(frozen=True, slots=True)
class SequenceArrival:
    """Runtime sequence position, explicitly not source provenance."""

    ordinal: Tensor
    relation_coordinates: Tensor

    def __post_init__(self) -> None:
        if self.relation_coordinates.shape[:-1] != self.ordinal.shape:
            raise ValueError("sequence ordinal/relation-coordinate shape mismatch")
        if self.relation_coordinates.shape[-1] != len(PROSE_SEQUENCE_RELATION_MODULI):
            raise ValueError("sequence arrival has the wrong relation arity")
        if bool(self.ordinal.lt(0).any()):
            raise ValueError("sequence arrival ordinals must be nonnegative")


@dataclass(frozen=True, slots=True)
class AttentionCoordinates:
    """Typed product; separation without withholding honest coordinate state."""

    sequence: SequenceArrival
    provenance: SourceProvenance

    def __post_init__(self) -> None:
        # The annotations reject swapped coordinates statically; retain a
        # runtime boundary for callers arriving through ``Any``/deserialization.
        if not isinstance(cast(object, self.sequence), SequenceArrival):
            raise TypeError("attention sequence must be SequenceArrival")
        if not isinstance(cast(object, self.provenance), SourceProvenance):
            raise TypeError("attention provenance must be SourceProvenance")
        if self.sequence.ordinal.shape != self.provenance.values.shape[:-1]:
            raise ValueError("sequence/provenance attention shape mismatch")
        if self.sequence.ordinal.ndim != 2:
            raise ValueError("attention coordinates require batched token sequences")

    def coordinate_tensor(self) -> Tensor:
        provenance_coordinates = torch.stack(
            (
                self.provenance.paragraph.remainder(PARAGRAPH_CRT_MODULI[0]),
                self.provenance.paragraph.remainder(PARAGRAPH_CRT_MODULI[1]),
                self.provenance.line_within_paragraph.remainder(LINE_LOCAL_MODULUS),
                self.provenance.byte_within_line.remainder(BYTE_LOCAL_MODULUS),
            ),
            dim=-1,
        )
        return torch.cat(
            (self.sequence.relation_coordinates, provenance_coordinates), dim=-1
        )

    def pairwise_parent_masks(self) -> tuple[Tensor, Tensor]:
        paragraph = self.provenance.paragraph
        line = self.provenance.line_within_paragraph
        same_paragraph = paragraph[:, :, None].eq(paragraph[:, None, :])
        same_line = same_paragraph & line[:, :, None].eq(line[:, None, :])
        return same_paragraph, same_line


@dataclass(frozen=True)
class TokenEncodingInput:
    byte_ids: Tensor
    coordinates: Tensor
    flags: Tensor
    provenance: SourceProvenance | None = None
    sequence_arrival: SequenceArrival | None = None

    def __post_init__(self) -> None:
        if self.coordinates.shape[:-1] != self.byte_ids.shape:
            raise ValueError(
                "token/coordinate shape mismatch: "
                f"{self.byte_ids.shape} != {self.coordinates.shape[:-1]}"
            )
        expected_flag_shape = (*self.byte_ids.shape, len(PROSE_CONTEXT_FLAG_NAMES))
        if self.flags.shape != expected_flag_shape:
            raise ValueError(
                f"token/flag shape mismatch: {self.flags.shape} != "
                f"{expected_flag_shape}"
            )
        if (
            self.provenance is not None
            and self.provenance.values.shape[:-1] != self.byte_ids.shape
        ):
            raise ValueError("token/provenance shape mismatch")
        if (
            self.sequence_arrival is not None
            and self.sequence_arrival.ordinal.shape != self.byte_ids.shape
        ):
            raise ValueError("token/sequence-arrival shape mismatch")


def prose_context_flags(tokens: Tensor) -> Tensor:
    """Derive honest token-local structure flags without target lookahead."""
    if tokens.ndim != 1:
        raise ValueError("prose flag extraction requires one document byte stream")
    previous = torch.cat((torch.zeros_like(tokens[:1]), tokens[:-1]))
    previous_previous = torch.cat((torch.zeros_like(tokens[:2]), tokens[:-2]))
    position = torch.arange(tokens.numel(), device=tokens.device)
    document_start = position.eq(0)
    line_start = document_start | previous.eq(10)
    paragraph_start = document_start | (line_start & previous_previous.eq(10))
    ascii_lower = tokens.ge(ord("a")) & tokens.le(ord("z"))
    ascii_upper = tokens.ge(ord("A")) & tokens.le(ord("Z"))
    ascii_digit = tokens.ge(ord("0")) & tokens.le(ord("9"))
    word_character = ascii_lower | ascii_upper | ascii_digit | tokens.eq(ord("_"))
    previous_lower = previous.ge(ord("a")) & previous.le(ord("z"))
    previous_upper = previous.ge(ord("A")) & previous.le(ord("Z"))
    previous_digit = previous.ge(ord("0")) & previous.le(ord("9"))
    previous_word = (
        previous_lower | previous_upper | previous_digit | previous.eq(ord("_"))
    )
    word_start = word_character & ~previous_word
    after_sentence_terminal = (
        previous.eq(ord(".")) | previous.eq(ord("!")) | previous.eq(ord("?"))
    )
    indentation = line_start & (tokens.eq(ord(" ")) | tokens.eq(ord("\t")))
    utf8_continuation = tokens.bitwise_and(0xC0).eq(0x80)
    return torch.stack(
        (
            document_start,
            line_start,
            paragraph_start,
            word_start,
            after_sentence_terminal,
            indentation,
            utf8_continuation,
            ascii_upper,
        ),
        dim=-1,
    ).to(torch.int32)


def source_provenance_from_flags(flags: Tensor) -> SourceProvenance:
    """Build parent-local hierarchy ordinals from honest source-local flags."""
    expected_shape = (flags.shape[0], len(PROSE_CONTEXT_FLAG_NAMES))
    if flags.ndim != 2 or flags.shape != expected_shape:
        raise ValueError(
            f"provenance flags have shape {flags.shape}, expected {expected_shape}"
        )
    line_start = flags[:, 1].bool()
    paragraph_start = flags[:, 2].bool()
    if not bool(line_start[0]) or not bool(paragraph_start[0]):
        raise ValueError("the first source byte must start a line and paragraph")
    paragraph = paragraph_start.long().cumsum(dim=0) - 1
    global_line = line_start.long().cumsum(dim=0) - 1
    zero = torch.zeros_like(global_line)
    paragraph_line_origin = torch.cummax(
        torch.where(paragraph_start, global_line, zero), dim=0
    )[0]
    line_local = global_line - paragraph_line_origin
    position = torch.arange(flags.shape[0], device=flags.device)
    last_line_start = torch.cummax(
        torch.where(line_start, position, torch.zeros_like(position)), dim=0
    )[0]
    byte_local = position - last_line_start
    if int(paragraph.max()) >= PARAGRAPH_CAPACITY:
        raise ValueError("document exceeds paragraph CRT capacity")
    if int(line_local.max()) >= LINE_LOCAL_MODULUS:
        raise ValueError("paragraph exceeds local line capacity")
    if int(byte_local.max()) >= BYTE_LOCAL_MODULUS:
        raise ValueError("line exceeds local byte capacity")
    return SourceProvenance(
        torch.stack((paragraph, line_local, byte_local), dim=-1).to(torch.int32)
    )
