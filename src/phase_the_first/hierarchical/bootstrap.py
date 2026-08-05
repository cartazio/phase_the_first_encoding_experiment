# pyright: strict

"""Environment bootstrap required before any hierarchical Torch import.

Author: Carter Schonwald
"""

from __future__ import annotations

import os

DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG = ":4096:8"


def establish_deterministic_cuda_environment() -> str:
    """Set the deterministic cuBLAS workspace policy without overriding callers."""
    return os.environ.setdefault(
        "CUBLAS_WORKSPACE_CONFIG",
        DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG,
    )
