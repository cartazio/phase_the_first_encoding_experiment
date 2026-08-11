#!/usr/bin/env python3
"""Thin executable for strict half-prime C257 language-model training.

Author: Carter Schonwald
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from phase_the_first.projective_fourier_training import main

if __name__ == "__main__":
    main()
