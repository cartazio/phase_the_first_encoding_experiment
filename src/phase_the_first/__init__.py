"""Phase-native language-model experiments.

Author: Carter Schonwald
"""

from .geometry import ResidualLayout, derive_layout
from .phase_scalar_hybrid import (
    ARCHITECTURE_KEY,
    ARCHITECTURE_SCHEMA_VERSION,
    Config,
    PhaseScalarHybridByteLanguageModel,
)

__all__ = (
    "ARCHITECTURE_KEY",
    "ARCHITECTURE_SCHEMA_VERSION",
    "Config",
    "PhaseScalarHybridByteLanguageModel",
    "ResidualLayout",
    "derive_layout",
)
