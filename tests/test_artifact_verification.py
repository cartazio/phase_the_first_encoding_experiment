from __future__ import annotations

import pytest

from phase_the_first.artifact_verification import require_semantic_match


def test_semantic_match_keeps_discrete_structure_exact_and_floats_tolerant() -> None:
    expected = {"count": 3, "metrics": [1.0, 2.0], "status": "complete"}
    actual = {"count": 3, "metrics": [1.0 + 1.0e-9, 2.0], "status": "complete"}

    require_semantic_match(expected, actual, label="result")

    with pytest.raises(ValueError, match="result.count differs"):
        require_semantic_match(expected, {**actual, "count": 4}, label="result")
    with pytest.raises(ValueError, match="keys differ"):
        require_semantic_match(expected, {**actual, "extra": 1}, label="result")
