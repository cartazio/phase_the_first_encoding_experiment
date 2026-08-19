"""Fail-closed identities for admitted local scientific toolchains.

Author: Carter Schonwald
"""

from .official_torch import (
    FIRST_ADMITTED_NIGHTLY,
    INDUCTOR_FIX_COMMIT,
    TORCH_NIGHTLY_INDEX_URL,
    TORCH_VERSION_SPECIFIER,
    configure_official_torch_runtime,
    validate_official_torch_version,
    verify_inductor_noncontiguous_reshape,
)
from .patched_torch import (
    PATCHED_TORCH_ADMISSION_SCHEMA,
    admit_local_patched_torch,
    validate_patched_torch_admission,
)

__all__ = (
    "FIRST_ADMITTED_NIGHTLY",
    "INDUCTOR_FIX_COMMIT",
    "PATCHED_TORCH_ADMISSION_SCHEMA",
    "TORCH_NIGHTLY_INDEX_URL",
    "TORCH_VERSION_SPECIFIER",
    "admit_local_patched_torch",
    "configure_official_torch_runtime",
    "validate_official_torch_version",
    "validate_patched_torch_admission",
    "verify_inductor_noncontiguous_reshape",
)
