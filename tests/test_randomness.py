from __future__ import annotations

import pytest

from phase_the_first.randomness import (
    SEED_PROVENANCE,
    fresh_named_seed_roots,
    fresh_seed_root_hex,
    validate_seed_root_hex,
)


def test_fresh_seed_root_is_canonical_256_bit_hex() -> None:
    root = fresh_seed_root_hex()

    assert len(root) == 64
    assert root == root.lower()
    validate_seed_root_hex(root)
    assert "OS CSPRNG" in SEED_PROVENANCE


def test_named_seed_roots_are_distinct_and_preserve_names() -> None:
    roots = fresh_named_seed_roots(("training", "evaluation", "diagnostics"))

    assert tuple(roots) == ("training", "evaluation", "diagnostics")
    assert len(set(roots.values())) == 3
    for root in roots.values():
        validate_seed_root_hex(root)


@pytest.mark.parametrize(
    "root",
    ("", "00", "g" * 64, "A" * 64, "00" * 33),
)
def test_seed_root_validation_rejects_noncanonical_values(root: str) -> None:
    with pytest.raises(ValueError, match="seed root"):
        validate_seed_root_hex(root)
