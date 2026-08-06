"""Phase-native language-model experiments.

Author: Carter Schonwald

The public phase/scalar names are loaded lazily so importing a sibling package
can establish deterministic CUDA environment policy before PyTorch is imported.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .coupled_attention import (
        CoupledAttentionResult,
        CoupledAttentionTelemetry,
        CoupledPhaseScalarAttention,
        LocalPhaseCoordinates,
        project_oriented_real,
    )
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
    "CoupledAttentionResult",
    "CoupledAttentionTelemetry",
    "CoupledPhaseScalarAttention",
    "LocalPhaseCoordinates",
    "PhaseScalarHybridByteLanguageModel",
    "ResidualLayout",
    "derive_layout",
    "project_oriented_real",
)


def __getattr__(name: str) -> object:
    if name in {
        "CoupledAttentionResult",
        "CoupledAttentionTelemetry",
        "CoupledPhaseScalarAttention",
        "LocalPhaseCoordinates",
        "project_oriented_real",
    }:
        from . import coupled_attention

        return getattr(coupled_attention, name)
    if name == "ResidualLayout":
        from .geometry import ResidualLayout

        return ResidualLayout
    if name == "derive_layout":
        from .geometry import derive_layout

        return derive_layout
    if name == "ARCHITECTURE_KEY":
        from .phase_scalar_hybrid import ARCHITECTURE_KEY

        return ARCHITECTURE_KEY
    if name == "ARCHITECTURE_SCHEMA_VERSION":
        from .phase_scalar_hybrid import ARCHITECTURE_SCHEMA_VERSION

        return ARCHITECTURE_SCHEMA_VERSION
    if name == "Config":
        from .phase_scalar_hybrid import Config

        return Config
    if name == "PhaseScalarHybridByteLanguageModel":
        from .phase_scalar_hybrid import PhaseScalarHybridByteLanguageModel

        return PhaseScalarHybridByteLanguageModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted((*globals(), *__all__))
