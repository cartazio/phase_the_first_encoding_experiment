"""Small, exact training-event schedules.

Author: Carter Schonwald
"""

from __future__ import annotations

import math


def periodic_event_steps(final_step: int, interval: int) -> tuple[int, ...]:
    """Return positive interval multiples and always retain the terminal step."""

    if final_step < 1:
        raise ValueError("final step must be positive")
    if interval < 1:
        raise ValueError("interval must be positive")
    steps = set(range(interval, final_step + 1, interval))
    steps.add(final_step)
    return tuple(sorted(steps))


def logarithmic_event_steps(
    final_step: int,
    intermediates_per_doubling: int = 3,
) -> tuple[int, ...]:
    """Return powers of two plus geometric interior points in every octave.

    With three intermediates, each interval ``[2^k, 2^(k+1)]`` is sampled at
    exponent fractions ``0, 1/4, 1/2, 3/4``; the next interval owns its upper
    boundary. Integer rounding naturally collapses impossible distinctions at
    the first few steps. The requested terminal step is always retained.
    """
    if final_step < 1:
        raise ValueError("final step must be positive")
    if not 1 <= intermediates_per_doubling <= 3:
        raise ValueError("intermediates per doubling must be between one and three")

    subdivisions = intermediates_per_doubling + 1
    steps = {1, final_step}
    octave = 0
    while 2**octave <= final_step:
        for subdivision in range(subdivisions):
            exponent = octave + subdivision / subdivisions
            candidate = round(math.exp2(exponent))
            if candidate <= final_step:
                steps.add(candidate)
        octave += 1
    return tuple(sorted(steps))
