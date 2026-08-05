#!/usr/bin/env python3
"""Run the full ETF/context phase-factor screen.

Author: Carter Schonwald
"""

from phase_the_first.hierarchical.presets import CONTEXT_PHASE_FACTORS, run_preset


def main() -> None:
    run_preset(CONTEXT_PHASE_FACTORS)


if __name__ == "__main__":
    main()
