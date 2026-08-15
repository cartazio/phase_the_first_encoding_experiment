"""Cycle decompositions of exponential-index coordinate permutations.

For prime ``p`` and primitive root ``g``, coordinate ``x - 1`` maps to
``g**x mod p - 1`` for ``1 <= x < p``. This is the Blum--Micali state
transition on the ``p - 1`` elements of the multiplicative group, relabeled
from zero. It is not an operation on the additive group modulo ``p``.

Author: Carter Schonwald
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def prime_factors(value: int) -> tuple[int, ...]:
    if value < 1:
        raise ValueError("value must be positive")
    factors: list[int] = []
    remainder = value
    divisor = 2
    while divisor * divisor <= remainder:
        if remainder % divisor == 0:
            factors.append(divisor)
            while remainder % divisor == 0:
                remainder //= divisor
        divisor += 1
    if remainder > 1:
        factors.append(remainder)
    return tuple(factors)


def primitive_roots(prime: int) -> tuple[int, ...]:
    """Return every generator of the multiplicative group modulo ``prime``."""
    if prime < 3:
        raise ValueError("prime must be at least three")
    order = prime - 1
    factors = prime_factors(order)
    roots = tuple(
        candidate
        for candidate in range(2, prime)
        if all(pow(candidate, order // factor, prime) != 1 for factor in factors)
    )
    if not roots:
        raise ValueError(f"{prime} has no primitive roots; it may not be prime")
    return roots


def exponential_permutation(prime: int, primitive_root: int) -> tuple[int, ...]:
    permutation = tuple(
        pow(primitive_root, coordinate + 1, prime) - 1
        for coordinate in range(prime - 1)
    )
    require_permutation(permutation)
    return permutation


def require_permutation(permutation: Sequence[int]) -> None:
    if sorted(permutation) != list(range(len(permutation))):
        raise ValueError("values must be a permutation of 0 through n - 1")


def cycle_lengths(permutation: Sequence[int]) -> tuple[int, ...]:
    """Return cycle lengths in descending order."""
    require_permutation(permutation)
    visited = [False] * len(permutation)
    lengths: list[int] = []
    for start in range(len(permutation)):
        if visited[start]:
            continue
        cursor = start
        length = 0
        while not visited[cursor]:
            visited[cursor] = True
            cursor = permutation[cursor]
            length += 1
        lengths.append(length)
    return tuple(sorted(lengths, reverse=True))


def cycle_summary(permutation: Sequence[int]) -> dict[str, int | float | list[int]]:
    lengths = cycle_lengths(permutation)
    order = 1
    for length in lengths:
        order = math.lcm(order, length)
    return {
        "coordinate_count": len(permutation),
        "cycle_count": len(lengths),
        "fixed_coordinate_count": lengths.count(1),
        "largest_cycle_coordinate_count": lengths[0],
        "largest_cycle_fraction": lengths[0] / len(permutation),
        "permutation_order": order,
        "cycle_lengths_descending": list(lengths),
    }
