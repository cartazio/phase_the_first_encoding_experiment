"""Grapheme-aware class runs over byte-exact UTF-8 model input.

UTF-8 bytes remain the stored and emitted representation. Unicode decoding is
used only to locate extended grapheme clusters and classify each indivisible
cluster. Adjacent clusters of the same semantic kind form one maximal run.

Author: Carter Schonwald
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import numpy.typing as npt
import regex


class ClassRunKind(IntEnum):
    """The four semantic kinds used by class-run model designs."""

    ALPHANUMERIC = 0
    WHITESPACE = 1
    SYMBOLIC = 2
    OTHER = 3


Int64Array = npt.NDArray[np.int64]
UInt8Array = npt.NDArray[np.uint8]

_EXTENDED_GRAPHEME = regex.compile(r"\X")


@dataclass(frozen=True)
class Utf8ClassRuns:
    """Grapheme and maximal-run spans in original UTF-8 byte offsets."""

    document_bytes: int
    grapheme_starts: Int64Array
    grapheme_ends: Int64Array
    grapheme_kinds: UInt8Array
    run_starts: Int64Array
    run_ends: Int64Array
    run_kinds: UInt8Array

    def __post_init__(self) -> None:
        _validate_partition(
            "grapheme",
            self.document_bytes,
            self.grapheme_starts,
            self.grapheme_ends,
            self.grapheme_kinds,
        )
        _validate_partition(
            "class run",
            self.document_bytes,
            self.run_starts,
            self.run_ends,
            self.run_kinds,
        )
        if self.run_kinds.size > 1 and bool(
            np.any(self.run_kinds[1:] == self.run_kinds[:-1])
        ):
            raise ValueError("adjacent class runs must have different kinds")


def _validate_partition(
    name: str,
    document_bytes: int,
    starts: Int64Array,
    ends: Int64Array,
    kinds: UInt8Array,
) -> None:
    if document_bytes < 0:
        raise ValueError("document byte count must be nonnegative")
    if starts.ndim != 1 or ends.ndim != 1 or kinds.ndim != 1:
        raise ValueError(f"{name} columns must be vectors")
    if starts.size != ends.size or starts.size != kinds.size:
        raise ValueError(f"{name} columns must have equal lengths")
    if starts.size == 0:
        if document_bytes != 0:
            raise ValueError(f"nonempty document has no {name} spans")
        return
    if starts[0] != 0 or ends[-1] != document_bytes:
        raise ValueError(f"{name} spans must cover the complete document")
    if bool(np.any(starts >= ends)):
        raise ValueError(f"{name} spans must be nonempty")
    if bool(np.any(starts[1:] != ends[:-1])):
        raise ValueError(f"{name} spans must be contiguous")
    if bool(np.any(kinds > ClassRunKind.OTHER)):
        raise ValueError(f"{name} kind lies outside the declared four-state definition")


def classify_grapheme(grapheme: str) -> ClassRunKind:
    """Classify one nonempty extended grapheme cluster by Unicode contents."""
    if not grapheme:
        raise ValueError("cannot classify an empty grapheme")
    if grapheme.isspace():
        return ClassRunKind.WHITESPACE
    if any(character.isalpha() or character.isnumeric() for character in grapheme):
        return ClassRunKind.ALPHANUMERIC
    category_families = {unicodedata.category(character)[0] for character in grapheme}
    if "P" in category_families or "S" in category_families:
        return ClassRunKind.SYMBOLIC
    return ClassRunKind.OTHER


def classify_utf8_class_runs(document: bytes) -> Utf8ClassRuns:
    """Decode UTF-8 only to recover grapheme-aware byte spans and classes."""
    text = document.decode("utf-8", errors="strict")
    if not text:
        empty_int = np.empty(0, dtype=np.int64)
        return Utf8ClassRuns(
            document_bytes=0,
            grapheme_starts=empty_int,
            grapheme_ends=empty_int.copy(),
            grapheme_kinds=np.empty(0, dtype=np.uint8),
            run_starts=empty_int.copy(),
            run_ends=empty_int.copy(),
            run_kinds=np.empty(0, dtype=np.uint8),
        )

    starts: list[int] = []
    ends: list[int] = []
    kinds: list[ClassRunKind] = []
    byte_offset = 0
    for match in _EXTENDED_GRAPHEME.finditer(text):
        grapheme = match.group()
        starts.append(byte_offset)
        byte_offset += len(grapheme.encode("utf-8"))
        ends.append(byte_offset)
        kinds.append(classify_grapheme(grapheme))
    if byte_offset != len(document):
        raise AssertionError("grapheme spans did not reconstruct the UTF-8 document")

    grapheme_starts = np.asarray(starts, dtype=np.int64)
    grapheme_ends = np.asarray(ends, dtype=np.int64)
    grapheme_kinds = np.asarray(kinds, dtype=np.uint8)
    run_first_graphemes = np.concatenate(
        (
            np.array((0,), dtype=np.int64),
            np.flatnonzero(grapheme_kinds[1:] != grapheme_kinds[:-1]).astype(np.int64)
            + 1,
        )
    )
    run_starts = grapheme_starts[run_first_graphemes]
    run_ends = np.concatenate(
        (
            grapheme_starts[run_first_graphemes[1:]],
            np.array((len(document),), dtype=np.int64),
        )
    )
    run_kinds = grapheme_kinds[run_first_graphemes]
    return Utf8ClassRuns(
        document_bytes=len(document),
        grapheme_starts=grapheme_starts,
        grapheme_ends=grapheme_ends,
        grapheme_kinds=grapheme_kinds,
        run_starts=run_starts,
        run_ends=run_ends,
        run_kinds=run_kinds,
    )
