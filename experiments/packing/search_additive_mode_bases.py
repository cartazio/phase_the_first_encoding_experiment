#!/usr/bin/env python3
"""Search finite pairwise-coprime mode sets for shallow signed-sum coverage.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import itertools
import math
from collections import Counter
from dataclasses import dataclass
from typing import cast


@dataclass(frozen=True)
class Coverage:
    modes: tuple[int, ...]
    covered_targets: int
    contiguous_radius: int
    capped_decomposition_count: int


@dataclass(frozen=True)
class SearchConfig:
    mode_count: int
    maximum_mode: int
    target: int
    depth: int
    top: int


def signed_sum_counts(modes: tuple[int, ...], depth: int) -> Counter[int]:
    frontier: Counter[int] = Counter({0: 1})
    total: Counter[int] = Counter()
    for _ in range(depth):
        following: Counter[int] = Counter()
        for value, count in frontier.items():
            for mode in modes:
                following[value + mode] += count
                following[value - mode] += count
        frontier = following
        total.update(frontier)
    return total


def measure(modes: tuple[int, ...], depth: int, target: int) -> Coverage:
    counts = signed_sum_counts(modes, depth)
    covered = {value for value in range(1, target + 1) if counts[value]}
    radius = 0
    while radius + 1 in covered:
        radius += 1
    diversity = sum(min(counts[value], 1_000) for value in covered)
    return Coverage(modes, len(covered), radius, diversity)


def pairwise_coprime(values: tuple[int, ...]) -> bool:
    return all(
        math.gcd(value, earlier) == 1
        for index, value in enumerate(values)
        for earlier in values[:index]
    )


def arguments() -> SearchConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode-count", type=int, default=5)
    parser.add_argument("--maximum-mode", type=int, default=32)
    parser.add_argument("--target", type=int, default=64)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--top", type=int, default=12)
    parsed = parser.parse_args()
    return SearchConfig(
        cast(int, parsed.mode_count),
        cast(int, parsed.maximum_mode),
        cast(int, parsed.target),
        cast(int, parsed.depth),
        cast(int, parsed.top),
    )


def main() -> None:
    args = arguments()
    if args.mode_count < 2:
        raise ValueError("mode count must include one plus another mode")
    if args.maximum_mode < args.mode_count:
        raise ValueError("maximum mode is too small for the requested set")
    candidates: list[Coverage] = []
    for tail in itertools.combinations(
        range(2, args.maximum_mode + 1), args.mode_count - 1
    ):
        modes = (1, *tail)
        if pairwise_coprime(modes):
            candidates.append(measure(modes, args.depth, args.target))
    candidates.sort(
        key=lambda result: (
            result.contiguous_radius,
            result.covered_targets,
            result.capped_decomposition_count,
            result.modes,
        ),
        reverse=True,
    )
    for result in candidates[: args.top]:
        print(
            f"{result.modes}: contiguous={result.contiguous_radius}, "
            f"covered={result.covered_targets}/{args.target}, "
            f"capped_decompositions={result.capped_decomposition_count}"
        )


if __name__ == "__main__":
    main()
