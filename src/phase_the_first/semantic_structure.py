"""Byte-exact semantic word, sentence, and paragraph structure.

The parser stores one row per maximal semantic word run, not one row per byte.
Following whitespace belongs to the structure it opens. Final whitespace is
document-tail formatting and has no word/sentence hierarchy coordinate.

Author: Carter Schonwald
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import numpy.typing as npt

from .semantic_coordinates import ByteSemanticClass, cp1252_semantic_class_table


class SemanticRunKind(IntEnum):
    """Kinds whose maximal byte runs are semantic word units."""

    ALPHANUMERIC = 0
    WHITESPACE = 1
    SYMBOLIC = 2
    OTHER = 3


Int64Array = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]
UInt8Array = npt.NDArray[np.uint8]


@dataclass(frozen=True)
class SemanticCoordinateValues:
    """Hierarchy coordinates looked up for byte offsets in one document."""

    word_index: Int64Array
    words_in_sentence: Int64Array
    sentence_index: Int64Array
    sentences_in_paragraph: Int64Array
    available: BoolArray


@dataclass(frozen=True)
class SemanticRunTable:
    """Compressed semantic hierarchy for one byte document."""

    document_bytes: int
    starts: Int64Array
    ends: Int64Array
    kinds: UInt8Array
    word_index: Int64Array
    words_in_sentence: Int64Array
    sentence_index: Int64Array
    sentences_in_paragraph: Int64Array
    tail_formatting_start: int | None

    def __post_init__(self) -> None:
        row_count = self.starts.size
        columns = (
            self.ends,
            self.kinds,
            self.word_index,
            self.words_in_sentence,
            self.sentence_index,
            self.sentences_in_paragraph,
        )
        if any(column.ndim != 1 or column.size != row_count for column in columns):
            raise ValueError("semantic run columns must be aligned vectors")
        if self.starts.ndim != 1:
            raise ValueError("semantic run starts must be a vector")
        if row_count:
            if self.starts[0] != 0:
                raise ValueError("the first semantic run must start at byte zero")
            if bool(np.any(self.starts[1:] != self.ends[:-1])):
                raise ValueError("semantic word runs must be contiguous")
            if bool(np.any(self.starts >= self.ends)):
                raise ValueError("semantic word runs must be nonempty")
        structured_bytes = 0 if row_count == 0 else int(self.ends[-1])
        if self.tail_formatting_start is None:
            if structured_bytes != self.document_bytes:
                raise ValueError("semantic runs do not cover the document")
        elif not (structured_bytes == self.tail_formatting_start < self.document_bytes):
            raise ValueError("document-tail formatting must follow all semantic runs")

    def coordinates_at(self, offsets: Int64Array) -> SemanticCoordinateValues:
        """Look up hierarchy values; tail formatting returns unavailable zeros."""
        if offsets.ndim != 1:
            raise ValueError("document byte offsets must be a vector")
        if bool(np.any(offsets < 0)) or bool(np.any(offsets >= self.document_bytes)):
            raise ValueError("document byte offset lies outside the document")
        rows = np.searchsorted(self.ends, offsets, side="right")
        available = rows < self.ends.size
        safe_rows = np.where(available, rows, 0)

        def selected(column: Int64Array) -> Int64Array:
            if column.size == 0:
                return np.zeros(offsets.shape, dtype=np.int64)
            return np.where(available, column[safe_rows], 0).astype(
                np.int64, copy=False
            )

        return SemanticCoordinateValues(
            word_index=selected(self.word_index),
            words_in_sentence=selected(self.words_in_sentence),
            sentence_index=selected(self.sentence_index),
            sentences_in_paragraph=selected(self.sentences_in_paragraph),
            available=available.astype(np.bool_, copy=False),
        )


_BLANK_LINE = re.compile(rb"(?:\r?\n)[ \t]*(?:\r?\n)")
_SENTENCE_TERMINALS = np.array((ord("."), ord("!"), ord("?")), dtype=np.uint8)


def _run_kind_table() -> UInt8Array:
    byte_classes = cp1252_semantic_class_table().numpy()
    result = np.full(256, SemanticRunKind.OTHER, dtype=np.uint8)
    alphanumeric = (byte_classes == ByteSemanticClass.LETTER) | (
        byte_classes == ByteSemanticClass.NUMBER
    )
    result[alphanumeric] = SemanticRunKind.ALPHANUMERIC
    result[byte_classes == ByteSemanticClass.FUNCTIONAL_WHITESPACE] = (
        SemanticRunKind.WHITESPACE
    )
    symbolic = (byte_classes == ByteSemanticClass.PUNCTUATION) | (
        byte_classes == ByteSemanticClass.SYMBOL
    )
    result[symbolic] = SemanticRunKind.SYMBOLIC
    return result


_RUN_KIND_TABLE = _run_kind_table()


def _contains_blank_line(document: bytes, start: int, end: int) -> bool:
    return _BLANK_LINE.search(document, start, end) is not None


def parse_semantic_runs(document: bytes) -> SemanticRunTable:
    """Parse one CP1252-interpreted byte document into semantic word runs.

    A symbolic run closes a sentence only when it contains ``.?!`` and the
    following run is whitespace with later non-whitespace content. The entire
    symbolic run remains in the closing sentence; the whitespace run opens the
    next one. A blank-line whitespace run also opens a new paragraph.
    """
    document_size = len(document)
    if document_size == 0:
        empty_int = np.empty(0, dtype=np.int64)
        return SemanticRunTable(
            document_bytes=0,
            starts=empty_int,
            ends=empty_int.copy(),
            kinds=np.empty(0, dtype=np.uint8),
            word_index=empty_int.copy(),
            words_in_sentence=empty_int.copy(),
            sentence_index=empty_int.copy(),
            sentences_in_paragraph=empty_int.copy(),
            tail_formatting_start=None,
        )

    byte_values = np.frombuffer(document, dtype=np.uint8)
    byte_kinds = _RUN_KIND_TABLE[byte_values]
    starts = np.concatenate(
        (
            np.array((0,), dtype=np.int64),
            np.flatnonzero(byte_kinds[1:] != byte_kinds[:-1]).astype(np.int64) + 1,
        )
    )
    ends = np.concatenate((starts[1:], np.array((document_size,), dtype=np.int64)))
    kinds = byte_kinds[starts]

    tail_formatting_start: int | None = None
    if kinds[-1] == SemanticRunKind.WHITESPACE:
        tail_formatting_start = int(starts[-1])
        starts = starts[:-1]
        ends = ends[:-1]
        kinds = kinds[:-1]
    run_count = starts.size
    if run_count == 0:
        empty_int = np.empty(0, dtype=np.int64)
        return SemanticRunTable(
            document_bytes=document_size,
            starts=empty_int,
            ends=empty_int.copy(),
            kinds=np.empty(0, dtype=np.uint8),
            word_index=empty_int.copy(),
            words_in_sentence=empty_int.copy(),
            sentence_index=empty_int.copy(),
            sentences_in_paragraph=empty_int.copy(),
            tail_formatting_start=0,
        )

    sentence_start = np.zeros(run_count, dtype=np.bool_)
    paragraph_start = np.zeros(run_count, dtype=np.bool_)
    sentence_start[0] = True
    paragraph_start[0] = True
    for run in np.flatnonzero(kinds == SemanticRunKind.WHITESPACE):
        run_index = int(run)
        opens_paragraph = _contains_blank_line(
            document, int(starts[run_index]), int(ends[run_index])
        )
        prior_is_terminal = False
        if run_index > 0 and kinds[run_index - 1] == SemanticRunKind.SYMBOLIC:
            prior = byte_values[starts[run_index - 1] : ends[run_index - 1]]
            prior_is_terminal = bool(np.isin(prior, _SENTENCE_TERMINALS).any())
        paragraph_start[run_index] |= opens_paragraph
        sentence_start[run_index] |= opens_paragraph or prior_is_terminal

    sentence_id = np.cumsum(sentence_start, dtype=np.int64) - 1
    paragraph_id = np.cumsum(paragraph_start, dtype=np.int64) - 1
    sentence_origin = np.flatnonzero(sentence_start)
    paragraph_sentence_origin = sentence_id[np.flatnonzero(paragraph_start)]

    word_index = np.arange(run_count, dtype=np.int64) - sentence_origin[sentence_id]
    words_per_sentence = np.bincount(sentence_id).astype(np.int64, copy=False)
    words_in_sentence = words_per_sentence[sentence_id]
    sentence_index = sentence_id - paragraph_sentence_origin[paragraph_id]
    paragraph_for_sentence = paragraph_id[sentence_origin]
    sentences_per_paragraph = np.bincount(paragraph_for_sentence).astype(
        np.int64, copy=False
    )
    sentences_in_paragraph = sentences_per_paragraph[paragraph_id]

    return SemanticRunTable(
        document_bytes=document_size,
        starts=starts,
        ends=ends,
        kinds=kinds.astype(np.uint8, copy=False),
        word_index=word_index,
        words_in_sentence=words_in_sentence,
        sentence_index=sentence_index,
        sentences_in_paragraph=sentences_in_paragraph,
        tail_formatting_start=tail_formatting_start,
    )
