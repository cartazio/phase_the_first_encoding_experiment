#!/usr/bin/env python3
"""Assemble the deduplicated math/science-fiction training corpus."""

from __future__ import annotations

import argparse
from pathlib import Path

from phase_the_first.corpora.training_corpus import assemble_math_science_fiction


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("harvested_root", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    arguments = parser.parse_args()
    for path in assemble_math_science_fiction(
        arguments.harvested_root, arguments.output_root, seed=arguments.seed
    ):
        print(path)


if __name__ == "__main__":
    main()
