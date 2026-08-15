"""Tests for model-owned grapheme class-run tokenization definitions.

Author: Carter Schonwald
"""

from __future__ import annotations

import unittest

import numpy as np

from phase_the_first.tokenization import (
    ClassRunKind,
    classify_grapheme,
    classify_utf8_class_runs,
)


class Utf8ClassRunTests(unittest.TestCase):
    def test_empty_document_has_empty_partitions(self) -> None:
        runs = classify_utf8_class_runs(b"")
        self.assertEqual(runs.document_bytes, 0)
        self.assertEqual(runs.grapheme_starts.size, 0)
        self.assertEqual(runs.run_starts.size, 0)

    def test_invalid_utf8_is_rejected(self) -> None:
        with self.assertRaises(UnicodeDecodeError):
            classify_utf8_class_runs(b"\xff")

    def test_combining_mark_stays_with_its_letter(self) -> None:
        document = "Cafe\u0301!".encode()
        runs = classify_utf8_class_runs(document)
        self.assertEqual(runs.grapheme_starts.size, 5)
        self.assertEqual(
            runs.grapheme_kinds.tolist(),
            [
                ClassRunKind.ALPHANUMERIC,
                ClassRunKind.ALPHANUMERIC,
                ClassRunKind.ALPHANUMERIC,
                ClassRunKind.ALPHANUMERIC,
                ClassRunKind.SYMBOLIC,
            ],
        )
        self.assertEqual(runs.run_starts.tolist(), [0, len("Cafe\u0301".encode())])
        self.assertEqual(
            runs.run_ends.tolist(), [len("Cafe\u0301".encode()), len(document)]
        )

    def test_zwj_emoji_and_flag_are_indivisible_symbolic_graphemes(self) -> None:
        family = "👨‍👩‍👧‍👦"
        flag = "🇺🇸"
        document = f"{family}{flag}".encode()
        runs = classify_utf8_class_runs(document)
        self.assertEqual(runs.grapheme_starts.tolist(), [0, len(family.encode())])
        self.assertEqual(
            runs.grapheme_ends.tolist(), [len(family.encode()), len(document)]
        )
        np.testing.assert_array_equal(
            runs.grapheme_kinds,
            np.array((ClassRunKind.SYMBOLIC, ClassRunKind.SYMBOLIC), dtype=np.uint8),
        )
        self.assertEqual(runs.run_starts.tolist(), [0])
        self.assertEqual(runs.run_ends.tolist(), [len(document)])

    def test_original_byte_slices_reconstruct_exactly(self) -> None:
        document = "Aé 1️⃣.\r\n👩🏽‍💻".encode()
        runs = classify_utf8_class_runs(document)
        rebuilt = b"".join(
            document[start:end]
            for start, end in zip(runs.grapheme_starts, runs.grapheme_ends)
        )
        self.assertEqual(rebuilt, document)
        self.assertEqual(runs.run_starts[0], 0)
        self.assertEqual(runs.run_ends[-1], len(document))

    def test_classification_uses_whole_grapheme(self) -> None:
        self.assertEqual(classify_grapheme("e\u0301"), ClassRunKind.ALPHANUMERIC)
        self.assertEqual(classify_grapheme("1️⃣"), ClassRunKind.ALPHANUMERIC)
        self.assertEqual(classify_grapheme("\r\n"), ClassRunKind.WHITESPACE)
        self.assertEqual(classify_grapheme("—"), ClassRunKind.SYMBOLIC)
        self.assertEqual(classify_grapheme("\u200d"), ClassRunKind.OTHER)


if __name__ == "__main__":
    unittest.main()
