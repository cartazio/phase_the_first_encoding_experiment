"""Tests for UTF-8 model semantics built on grapheme class runs.

Author: Carter Schonwald
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from phase_the_first.semantic_coordinates import class_run_kind_phase
from phase_the_first.semantic_structure import SemanticRunKind, parse_semantic_runs


def test_semantic_runs_preserve_graphemes_and_unicode_sentence_terminals() -> None:
    document = "Cafe\u0301—👩🏽‍💻。 次".encode()
    parsed = parse_semantic_runs(document)
    slices = [document[start:end] for start, end in zip(parsed.starts, parsed.ends)]
    assert slices == [
        "Cafe\u0301".encode(),
        "—👩🏽‍💻。".encode(),
        b" ",
        "次".encode(),
    ]
    assert parsed.kinds.tolist() == [
        SemanticRunKind.ALPHANUMERIC,
        SemanticRunKind.SYMBOLIC,
        SemanticRunKind.WHITESPACE,
        SemanticRunKind.ALPHANUMERIC,
    ]
    assert parsed.sentence_index.tolist() == [0, 0, 1, 1]


def test_every_byte_inherits_its_containing_grapheme_class() -> None:
    document = "é—".encode()
    parsed = parse_semantic_runs(document)
    coordinates = parsed.coordinates_at(np.arange(len(document), dtype=np.int64))
    assert coordinates.run_kind.tolist() == [
        SemanticRunKind.ALPHANUMERIC,
        SemanticRunKind.ALPHANUMERIC,
        SemanticRunKind.SYMBOLIC,
        SemanticRunKind.SYMBOLIC,
        SemanticRunKind.SYMBOLIC,
    ]


def test_class_run_phase_has_four_open_values_and_zero_unavailable() -> None:
    kinds = torch.arange(4, dtype=torch.int64)
    radians = class_run_kind_phase(kinds).phase.radians.squeeze(-1)
    expected = (kinds.float() + 1.0) * math.pi / 12.0
    torch.testing.assert_close(radians, expected, rtol=0.0, atol=0.0)

    unavailable = class_run_kind_phase(
        kinds, torch.zeros_like(kinds, dtype=torch.bool)
    ).phase.radians
    assert bool((unavailable == 0.0).all())


def test_semantic_structure_rejects_invalid_utf8() -> None:
    with pytest.raises(UnicodeDecodeError):
        parse_semantic_runs(b"\xff")
