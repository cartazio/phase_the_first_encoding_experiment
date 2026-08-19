"""Named experiment seed roots elected from operating-system entropy.

This library chooses fresh roots and validates their representation. Callers own
the semantic domain names, deterministic substream derivation, and durable log.

Author: Carter Schonwald
"""

from __future__ import annotations

import secrets

SEED_ROOT_BYTES = 32
SEED_PROVENANCE = "Python secrets.token_hex(32), backed by the OS CSPRNG"


def validate_seed_root_hex(root_seed_hex: str) -> None:
    try:
        encoded = bytes.fromhex(root_seed_hex)
    except ValueError as error:
        raise ValueError("seed root must be hexadecimal") from error
    if len(encoded) != SEED_ROOT_BYTES or len(root_seed_hex) != 2 * SEED_ROOT_BYTES:
        raise ValueError("seed root must contain exactly 256 canonical hex bits")
    if root_seed_hex != root_seed_hex.lower():
        raise ValueError("seed root must use canonical lowercase hexadecimal")


def fresh_seed_root_hex() -> str:
    """Elect one fresh 256-bit root from the operating-system CSPRNG."""
    root = secrets.token_hex(SEED_ROOT_BYTES)
    validate_seed_root_hex(root)
    return root


def fresh_named_seed_roots(names: tuple[str, ...]) -> dict[str, str]:
    """Elect pairwise-distinct roots for caller-declared RNG domains."""
    if not names or any(not name for name in names):
        raise ValueError("seed root names must be nonempty")
    if len(set(names)) != len(names):
        raise ValueError("seed root names must be unique")
    roots: dict[str, str] = {}
    used: set[str] = set()
    for name in names:
        root = fresh_seed_root_hex()
        while root in used:
            root = fresh_seed_root_hex()
        roots[name] = root
        used.add(root)
    return roots
