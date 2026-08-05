"""Phase-native language-model experiments.

Author: Carter Schonwald
"""

from .phase_scalar_hybrid import (
    ARCHITECTURE_KEY,
    ARCHITECTURE_SCHEMA_VERSION,
    Config,
    PhaseScalarHybridByteLanguageModel,
    ResidualLayout,
    derive_layout,
)

__all__ = (
    "ARCHITECTURE_KEY",
    "ARCHITECTURE_SCHEMA_VERSION",
    "Config",
    "PhaseScalarHybridByteLanguageModel",
    "ResidualLayout",
    "derive_layout",
)
