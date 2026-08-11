"""Exact tests use Carter's required single-threaded CPU Torch contract.

Author: Carter Schonwald
"""

import os

# These must exist before test modules import Torch.  Calling
# torch.set_num_threads(1) after import is too late for one Windows sort path.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
