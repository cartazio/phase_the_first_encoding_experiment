"""Fixed byte-to-phase codebooks independent of any model architecture.

Author: Carter Schonwald
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from .byte_language_model import binary_phase_targets, fixed_bit_targets
from .geometry import Phase, retract_phase

PRIME_BINARY_BIT_ORDERS = (5, 7, 11, 13, 17, 19, 23, 29)
ROOT257_ORDER = 257
ROOT257_SHUFFLED_MARGINAL_SEED = 0xC257


def quarter_turn_set_bit_phases() -> Tensor:
    """The homogeneous quarter-turn representative for all eight set bits."""
    return torch.full((8,), 0.5 * math.pi, dtype=torch.float32)


def prime_binary_set_bit_phases() -> Tensor:
    """A different prime fraction of one turn for each binary-bit slot."""
    orders = torch.tensor(PRIME_BINARY_BIT_ORDERS, dtype=torch.float32)
    return math.tau / orders


def centered_orthogonal_bit_phases() -> tuple[Tensor, Tensor]:
    """Return symmetric representatives of two orthogonal projective rays."""
    zero = torch.full((8,), -0.25 * math.pi, dtype=torch.float32)
    one = torch.full((8,), 0.25 * math.pi, dtype=torch.float32)
    return zero, one


def bit_phase_byte_codebook(set_bit_radians: Tensor) -> Tensor:
    """Construct all 256 vectors from one independently encoded slot per bit."""
    return fixed_bit_targets(torch.arange(256, dtype=torch.int64), set_bit_radians)


def binary_bit_byte_codebook() -> Tensor:
    """Encode one byte bit per phase slot as orthogonal real-plane directions."""
    return bit_phase_byte_codebook(quarter_turn_set_bit_phases())


def prime_binary_bit_byte_codebook() -> Tensor:
    """Encode each byte bit in its slot using a distinct prime fraction."""
    return bit_phase_byte_codebook(prime_binary_set_bit_phases())


def centered_orthogonal_bit_byte_codebook() -> Tensor:
    """Return the fixed C2^8 byte-factorization control.

    ``centered`` names only the symmetric projective chart representatives at
    minus/plus one eighth turn.  It is not a claim that other byte embeddings
    are uncentered or that these raw complex coordinates have zero mean.
    """
    zero, one = centered_orthogonal_bit_phases()
    return binary_phase_targets(torch.arange(256, dtype=torch.int64), zero, one)


def root257_ordered_byte_codebook() -> Tensor:
    """Map 256 bytes into C257 roots 1..256, reserving its identity as null."""
    byte_roots = torch.arange(1, ROOT257_ORDER, dtype=torch.float32)
    return math.tau * byte_roots[:, None] / ROOT257_ORDER


def root257_complete_character_byte_codebook() -> Tensor:
    """Evaluate all 256 nontrivial C257 characters on its nonidentity roots."""
    roots = torch.arange(1, ROOT257_ORDER, dtype=torch.int64)[:, None]
    harmonics = torch.arange(1, ROOT257_ORDER, dtype=torch.int64)[None, :]
    residues = torch.remainder(roots * harmonics, ROOT257_ORDER)
    return math.tau * residues.to(dtype=torch.float32) / ROOT257_ORDER


def root257_shuffled_marginal_byte_codebook(
    *, seed: int = ROOT257_SHUFFLED_MARGINAL_SEED
) -> Tensor:
    """Match each character lane's root marginal while destroying character composition."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    root_indices = torch.stack(
        tuple(
            torch.randperm(ROOT257_ORDER - 1, generator=generator) + 1
            for _ in range(ROOT257_ORDER - 1)
        ),
        dim=1,
    )
    return math.tau * root_indices.to(dtype=torch.float32) / ROOT257_ORDER


def coprime_residue_byte_codebook() -> Tensor:
    """Inject bytes into eight phase circles using pairwise-coprime orders."""
    moduli = torch.tensor(PRIME_BINARY_BIT_ORDERS, dtype=torch.float32)
    byte = torch.arange(256, dtype=torch.float32)[:, None]
    angles = math.tau * torch.remainder(byte, moduli[None, :]) / moduli[None, :]
    return retract_phase(Phase(angles)).radians
