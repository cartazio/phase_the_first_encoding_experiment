"""Executable ownership checks for semantic byte runs.

Author: Carter Schonwald
"""

from __future__ import annotations

import json

import numpy as np

from phase_the_first.semantic_structure import (
    SemanticRunKind,
    parse_semantic_runs,
)


def _words(document: bytes) -> tuple[list[bytes], list[int], list[int]]:
    parsed = parse_semantic_runs(document)
    return (
        [document[start:end] for start, end in zip(parsed.starts, parsed.ends)],
        parsed.word_index.tolist(),
        parsed.sentence_index.tolist(),
    )


def main() -> None:
    mixed = b'End.")  Next'
    parsed_mixed = parse_semantic_runs(mixed)
    words, word_indices, sentence_indices = _words(mixed)
    if words != [b"End", b'.")', b"  ", b"Next"]:
        raise AssertionError(f"mixed punctuation word runs changed: {words!r}")
    if word_indices != [0, 1, 0, 1]:
        raise AssertionError(f"forward whitespace ownership changed: {word_indices}")
    if sentence_indices != [0, 0, 1, 1]:
        raise AssertionError(
            f"mixed punctuation sentence split changed: {sentence_indices}"
        )
    if parsed_mixed.kinds.tolist() != [
        SemanticRunKind.ALPHANUMERIC,
        SemanticRunKind.SYMBOLIC,
        SemanticRunKind.WHITESPACE,
        SemanticRunKind.ALPHANUMERIC,
    ]:
        raise AssertionError("semantic run kinds changed")

    trailing = b"End.   "
    parsed_trailing = parse_semantic_runs(trailing)
    if parsed_trailing.tail_formatting_start != 4:
        raise AssertionError("EOF whitespace is not document-tail formatting")
    tail = parsed_trailing.coordinates_at(np.array((4, 5, 6), dtype=np.int64))
    if bool(tail.available.any()):
        raise AssertionError("document-tail formatting acquired ghost hierarchy")
    if parsed_trailing.sentence_index.tolist() != [0, 0]:
        raise AssertionError("EOF whitespace created a ghost sentence")

    paragraph = b"A.\r\n \t\r\nB"
    parsed_paragraph = parse_semantic_runs(paragraph)
    paragraph_words = [
        paragraph[start:end]
        for start, end in zip(parsed_paragraph.starts, parsed_paragraph.ends)
    ]
    if paragraph_words != [b"A", b".", b"\r\n \t\r\n", b"B"]:
        raise AssertionError("blank-line word ownership changed")
    if parsed_paragraph.sentence_index.tolist() != [0, 0, 0, 0]:
        raise AssertionError("new paragraph did not reset its sentence ordinal")
    if parsed_paragraph.sentences_in_paragraph.tolist() != [1, 1, 1, 1]:
        raise AssertionError("paragraph sentence counts changed")

    leading = b" \nHello."
    leading_words, leading_word_indices, leading_sentence_indices = _words(leading)
    if leading_words != [b" \n", b"Hello", b"."]:
        raise AssertionError("leading whitespace word ownership changed")
    if leading_word_indices != [0, 1, 2]:
        raise AssertionError("leading whitespace is not the first semantic word")
    if leading_sentence_indices != [0, 0, 0]:
        raise AssertionError("leading whitespace created an invalid sentence ordinal")

    only_whitespace = parse_semantic_runs(b" \n\t")
    if only_whitespace.starts.size != 0 or only_whitespace.tail_formatting_start != 0:
        raise AssertionError("whitespace-only document acquired semantic hierarchy")

    print(
        json.dumps(
            {
                "blank_line_opens_paragraph": True,
                "eof_tail_available": False,
                "mixed_punctuation_words": [word.decode("utf-8") for word in words],
                "sentence_indices": sentence_indices,
                "single_leading_whitespace_sentence": leading_sentence_indices,
                "whitespace_ownership": "forward",
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
