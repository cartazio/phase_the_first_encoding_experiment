"""Compatibility re-export.

The emitted-coefficient AdamW control now lives in the installable package so
the matched screens and future phase-state joins share one implementation.
Existing panel scripts and journals keep importing it from this path.
"""

from phase_the_first.observed_space_adam import (
    SineObservedAdamW,
    SineObservedParameter,
    nearest_sine_lift,
)

__all__ = [
    "SineObservedAdamW",
    "SineObservedParameter",
    "nearest_sine_lift",
]
