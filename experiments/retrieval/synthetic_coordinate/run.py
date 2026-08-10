#!/usr/bin/env python3
"""Run the synthetic coordinate-retrieval comparison panel.

Author: Carter Schonwald
"""

from phase_the_first.hierarchical.presets import (
    SYNTHETIC_COORDINATE_RETRIEVAL,
    run_preset,
)


def main() -> None:
    run_preset(SYNTHETIC_COORDINATE_RETRIEVAL)


if __name__ == "__main__":
    main()
