#!/usr/bin/env python3
"""Run the nested H=8 provenance-phase forecast triad.

Author: Carter Schonwald
"""

from phase_the_first.hierarchical.presets import (
    NESTED_PROVENANCE_PHASE_FORECAST,
    run_preset,
)


def main() -> None:
    run_preset(NESTED_PROVENANCE_PHASE_FORECAST)


if __name__ == "__main__":
    main()
