"""Version-boundary witnesses for official Torch admission.

Author: Carter Schonwald
"""

from __future__ import annotations

import pytest

from phase_the_first.toolchains.official_torch import validate_official_torch_version


@pytest.mark.parametrize(
    "version",
    (
        "2.15.0.dev20260818+cu118",
        "2.15.0.dev20260818+cu132",
        "2.15.0.dev20260819+cpu",
        "2.15.0rc1",
        "2.15.0",
        "2.15.1",
    ),
)
def test_admits_fixed_and_later_2_15_builds(version: str) -> None:
    assert str(validate_official_torch_version(version)) == version


@pytest.mark.parametrize(
    "version",
    (
        "2.15.0.dev20260817+cu132",
        "2.14.1",
        "2.16.0.dev0",
        "2.16.0.dev20260901",
        "2.16.0",
    ),
)
def test_rejects_older_and_non_2_15_builds(version: str) -> None:
    with pytest.raises(RuntimeError, match="outside required range"):
        validate_official_torch_version(version)
