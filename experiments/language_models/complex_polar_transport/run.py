#!/usr/bin/env python3
"""Run paired-real and complex-polar block-transport comparisons.

Author: Carter Schonwald
"""

from phase_the_first.hierarchical.presets import COMPLEX_POLAR_TRANSPORT, run_preset


def main() -> None:
    run_preset(COMPLEX_POLAR_TRANSPORT)


if __name__ == "__main__":
    main()
