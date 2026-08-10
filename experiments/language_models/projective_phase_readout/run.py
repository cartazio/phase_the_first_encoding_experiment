#!/usr/bin/env python3
"""Run the projective phase-moment readout comparison panel.

Author: Carter Schonwald
"""

from phase_the_first.hierarchical.presets import PROJECTIVE_PHASE_READOUT, run_preset


def main() -> None:
    run_preset(PROJECTIVE_PHASE_READOUT)


if __name__ == "__main__":
    main()
