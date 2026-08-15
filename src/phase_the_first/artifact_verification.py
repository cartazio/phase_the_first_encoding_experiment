"""Reusable structural comparison for recomputed experiment artifacts.

Author: Carter Schonwald
"""

from __future__ import annotations

import math
from typing import cast


def require_semantic_match(
    expected: object,
    actual: object,
    *,
    label: str,
    relative_tolerance: float = 1.0e-6,
    absolute_tolerance: float = 1.0e-8,
) -> None:
    """Compare nested metrics while keeping discrete structure exact."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            raise TypeError(f"{label} type differs")
        expected_mapping = cast(dict[object, object], expected)
        actual_mapping = cast(dict[object, object], actual)
        if set(expected_mapping) != set(actual_mapping):
            raise ValueError(f"{label} keys differ")
        for key, expected_value in expected_mapping.items():
            require_semantic_match(
                expected_value,
                actual_mapping[key],
                label=f"{label}.{key}",
                relative_tolerance=relative_tolerance,
                absolute_tolerance=absolute_tolerance,
            )
        return
    if isinstance(expected, list):
        if not isinstance(actual, list):
            raise TypeError(f"{label} type differs")
        expected_values = cast(list[object], expected)
        actual_values = cast(list[object], actual)
        if len(expected_values) != len(actual_values):
            raise ValueError(f"{label} list shape differs")
        for index, (expected_value, actual_value) in enumerate(
            zip(expected_values, actual_values, strict=True)
        ):
            require_semantic_match(
                expected_value,
                actual_value,
                label=f"{label}[{index}]",
                relative_tolerance=relative_tolerance,
                absolute_tolerance=absolute_tolerance,
            )
        return
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        if actual != expected or type(actual) is not type(expected):
            raise ValueError(f"{label} differs: {actual!r} != {expected!r}")
        return
    if isinstance(expected, int):
        if (
            not isinstance(actual, int)
            or isinstance(actual, bool)
            or actual != expected
        ):
            raise ValueError(f"{label} differs: {actual!r} != {expected!r}")
        return
    if isinstance(expected, float):
        if not isinstance(actual, int | float) or isinstance(actual, bool):
            raise TypeError(f"{label} numeric type differs")
        if not math.isclose(
            float(actual),
            expected,
            rel_tol=relative_tolerance,
            abs_tol=absolute_tolerance,
        ):
            raise ValueError(f"{label} differs: {actual!r} != {expected!r}")
        return
    raise TypeError(f"{label} contains unsupported value {expected!r}")
