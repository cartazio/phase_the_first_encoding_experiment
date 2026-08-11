"""Total byte-preserving packetization with Unicode grapheme boundaries.

The source alphabet remains bytes.  UTF-8 decoding with ``surrogateescape`` is
used only to discover Unicode extended grapheme clusters and lexical classes;
re-encoding every discovered cluster reproduces the input byte string exactly,
including malformed UTF-8.

Ordinary packets never split an extended grapheme cluster.  Since Unicode
clusters have no finite maximum byte length, a cluster larger than the declared
capacity is represented by typed overflow fragments.  This is a representation
and decoding law.  It does not silently choose a generative boundary objective.
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass
from enum import StrEnum
from collections.abc import Iterator

import regex

_GRAPHEME = regex.compile(r"\X")
_NON_ASCII_RUN = regex.compile(r"[^\x00-\x7f]+")
_NEWLINE_CODEPOINTS = frozenset("\r\n\v\f\x1c\x1d\x1e\x85\u2028\u2029")


class LexicalClass(StrEnum):
    LETTER = "letter"
    NUMBER = "number"
    WHITESPACE = "whitespace"
    NEWLINE = "newline"
    PUNCTUATION = "punctuation"
    SYMBOL = "symbol"
    CONTROL = "control"
    MARK = "mark"
    INVALID_UTF8 = "invalid_utf8"
    OTHER = "other"


def classify_grapheme(text: str) -> LexicalClass:
    """Assign one deterministic lexical class to one nonempty grapheme."""

    if not text:
        raise ValueError("a grapheme must be nonempty")
    if any(0xDC80 <= ord(character) <= 0xDCFF for character in text):
        return LexicalClass.INVALID_UTF8
    if any(character in _NEWLINE_CODEPOINTS for character in text):
        return LexicalClass.NEWLINE
    if text.isspace():
        return LexicalClass.WHITESPACE

    base: str | None = None
    for character in text:
        category = unicodedata.category(character)
        if category[0] != "M" and category != "Cf":
            base = character
            break
    if base is None:
        return LexicalClass.MARK
    family = unicodedata.category(base)[0]
    return {
        "L": LexicalClass.LETTER,
        "N": LexicalClass.NUMBER,
        "P": LexicalClass.PUNCTUATION,
        "S": LexicalClass.SYMBOL,
        "C": LexicalClass.CONTROL,
        "M": LexicalClass.MARK,
        "Z": LexicalClass.WHITESPACE,
    }.get(family, LexicalClass.OTHER)


@dataclass(frozen=True)
class Grapheme:
    text: str
    payload: bytes
    lexical_class: LexicalClass

    def __post_init__(self) -> None:
        if not self.text or not self.payload:
            raise ValueError("graphemes must carry nonempty text and bytes")
        if self.text.encode("utf-8", errors="surrogateescape") != self.payload:
            raise ValueError("grapheme text and payload do not round-trip")


def _grapheme(text: str) -> Grapheme:
    payload = text.encode("utf-8", errors="surrogateescape")
    return Grapheme(text, payload, classify_grapheme(text))


def _complex_intervals(text: str) -> Iterator[tuple[int, int]]:
    """Yield merged non-ASCII islands with two ASCII context characters.

    The context makes every possible boundary interaction local to the regex
    call, including an ASCII base followed by combining marks and CRLF at an
    island edge.  Long pure-ASCII gaps can then use the exact fast path.
    """

    pending_start: int | None = None
    pending_end = 0
    for match in _NON_ASCII_RUN.finditer(text):
        start = max(0, match.start() - 2)
        end = min(len(text), match.end() + 2)
        if pending_start is None:
            pending_start, pending_end = start, end
        elif start <= pending_end:
            pending_end = max(pending_end, end)
        else:
            yield pending_start, pending_end
            pending_start, pending_end = start, end
    if pending_start is not None:
        yield pending_start, pending_end


def _iter_ascii_graphemes(text: str, start: int, end: int) -> Iterator[Grapheme]:
    index = start
    while index < end:
        character = text[index]
        if ord(character) >= 128:
            raise AssertionError("ASCII fast path received a non-ASCII character")
        if character == "\r" and index + 1 < end and text[index + 1] == "\n":
            yield _grapheme("\r\n")
            index += 2
        else:
            yield _grapheme(character)
            index += 1


def iter_graphemes(data: bytes) -> Iterator[Grapheme]:
    """Yield exact extended grapheme clusters from an arbitrary byte string."""

    text = data.decode("utf-8", errors="surrogateescape")
    cursor = 0
    for start, end in _complex_intervals(text):
        yield from _iter_ascii_graphemes(text, cursor, start)
        for match in _GRAPHEME.finditer(text, start, end):
            yield _grapheme(match.group())
        cursor = end
    yield from _iter_ascii_graphemes(text, cursor, len(text))


@dataclass(frozen=True)
class GraphemeRun:
    lexical_class: LexicalClass
    graphemes: tuple[Grapheme, ...]

    def __post_init__(self) -> None:
        if not self.graphemes:
            raise ValueError("grapheme runs must be nonempty")
        if any(item.lexical_class != self.lexical_class for item in self.graphemes):
            raise ValueError("every grapheme in a run must share its lexical class")

    @property
    def payload(self) -> bytes:
        return b"".join(item.payload for item in self.graphemes)


def iter_grapheme_runs(data: bytes) -> Iterator[GraphemeRun]:
    current_class: LexicalClass | None = None
    current: list[Grapheme] = []
    for item in iter_graphemes(data):
        if current_class is None or item.lexical_class == current_class:
            current_class = item.lexical_class
            current.append(item)
            continue
        yield GraphemeRun(current_class, tuple(current))
        current_class = item.lexical_class
        current = [item]
    if current_class is not None:
        yield GraphemeRun(current_class, tuple(current))


@dataclass(frozen=True)
class PacketSegment:
    lexical_class: LexicalClass
    payload: bytes
    begins_run: bool
    ends_run: bool
    starts_on_grapheme_boundary: bool
    ends_on_grapheme_boundary: bool

    def __post_init__(self) -> None:
        if not self.payload:
            raise ValueError("packet segments must carry bytes")

    @property
    def is_overflow_fragment(self) -> bool:
        return not (
            self.starts_on_grapheme_boundary and self.ends_on_grapheme_boundary
        )


@dataclass(frozen=True)
class ProductPacket:
    segments: tuple[PacketSegment, ...]
    byte_capacity: int
    maximum_runs: int

    def __post_init__(self) -> None:
        if self.byte_capacity < 1 or self.maximum_runs < 1:
            raise ValueError("packet capacities must be positive")
        if not self.segments or len(self.segments) > self.maximum_runs:
            raise ValueError("packet segment count is outside its declared support")
        if len(self.payload) > self.byte_capacity:
            raise ValueError("packet payload exceeds its declared byte capacity")

    @property
    def payload(self) -> bytes:
        return b"".join(segment.payload for segment in self.segments)

    @property
    def contains_overflow_fragment(self) -> bool:
        return any(segment.is_overflow_fragment for segment in self.segments)


@dataclass
class _SegmentBuilder:
    lexical_class: LexicalClass
    payload: bytearray
    begins_run: bool
    ends_run: bool = False

    def freeze(
        self,
        *,
        starts_on_grapheme_boundary: bool = True,
        ends_on_grapheme_boundary: bool = True,
    ) -> PacketSegment:
        return PacketSegment(
            lexical_class=self.lexical_class,
            payload=bytes(self.payload),
            begins_run=self.begins_run,
            ends_run=self.ends_run,
            starts_on_grapheme_boundary=starts_on_grapheme_boundary,
            ends_on_grapheme_boundary=ends_on_grapheme_boundary,
        )


def pack_grapheme_runs(
    data: bytes,
    *,
    byte_capacity: int,
    maximum_runs: int = 1,
) -> Iterator[ProductPacket]:
    """Pack raw bytes while preserving grapheme and lexical-run structure.

    ``maximum_runs=1`` is the same-class packet law.  Larger values form the
    product-token treatment: adjacent lexical runs may share one transformer
    token, represented by a typed segment directory and one raw byte payload.
    """

    if byte_capacity < 1 or maximum_runs < 1:
        raise ValueError("packet capacities must be positive")
    builders: list[_SegmentBuilder] = []
    token_bytes = 0

    def freeze_current() -> ProductPacket:
        return ProductPacket(
            tuple(builder.freeze() for builder in builders),
            byte_capacity,
            maximum_runs,
        )

    for run in iter_grapheme_runs(data):
        active: _SegmentBuilder | None = None
        run_has_prior_bytes = False
        for grapheme_index, item in enumerate(run.graphemes):
            is_last_grapheme = grapheme_index + 1 == len(run.graphemes)
            length = len(item.payload)
            if length > byte_capacity:
                if builders:
                    current_run_was_buffered = active is not None
                    yield freeze_current()
                    builders = []
                    token_bytes = 0
                    active = None
                    run_has_prior_bytes = (
                        run_has_prior_bytes or current_run_was_buffered
                    )
                fragments = math.ceil(length / byte_capacity)
                for fragment_index in range(fragments):
                    start = fragment_index * byte_capacity
                    payload = item.payload[start : start + byte_capacity]
                    final_fragment = fragment_index + 1 == fragments
                    segment = PacketSegment(
                        lexical_class=run.lexical_class,
                        payload=payload,
                        begins_run=not run_has_prior_bytes and fragment_index == 0,
                        ends_run=is_last_grapheme and final_fragment,
                        starts_on_grapheme_boundary=fragment_index == 0,
                        ends_on_grapheme_boundary=final_fragment,
                    )
                    yield ProductPacket((segment,), byte_capacity, maximum_runs)
                run_has_prior_bytes = True
                active = None
                continue

            if active is None:
                if builders and (
                    len(builders) >= maximum_runs
                    or token_bytes + length > byte_capacity
                ):
                    yield freeze_current()
                    builders = []
                    token_bytes = 0
                active = _SegmentBuilder(
                    run.lexical_class,
                    bytearray(),
                    begins_run=not run_has_prior_bytes,
                )
                builders.append(active)

            if token_bytes + length > byte_capacity:
                yield freeze_current()
                builders = []
                token_bytes = 0
                run_has_prior_bytes = True
                active = _SegmentBuilder(
                    run.lexical_class, bytearray(), begins_run=False
                )
                builders.append(active)

            active.payload.extend(item.payload)
            token_bytes += length
            if is_last_grapheme:
                active.ends_run = True
            if token_bytes == byte_capacity:
                yield freeze_current()
                builders = []
                token_bytes = 0
                if not is_last_grapheme:
                    run_has_prior_bytes = True
                active = None
        # A completed run may share the remaining packet with the next run.

    if builders:
        yield freeze_current()


def decode_packets(packets: Iterator[ProductPacket]) -> bytes:
    return b"".join(packet.payload for packet in packets)
