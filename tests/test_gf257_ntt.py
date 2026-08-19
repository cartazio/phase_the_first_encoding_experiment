from __future__ import annotations

import pytest
import torch

from phase_the_first.gf257_ntt import (
    GF257_MODULUS,
    GF257_PRIMITIVE_GENERATOR,
    direct_circular_convolution,
    direct_ntt,
    exact_butterfly_core,
    gf257_ntt_exact,
    gf257_ntt_inverse_exact,
    gf257_ntt_inverse_stagewise,
    gf257_ntt_stagewise,
    random_invertible_bank,
    root_for_length,
    root_order,
    transport_shared_core,
)


def values(examples: int, length: int, *, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(
        GF257_MODULUS,
        (examples, length),
        generator=generator,
        dtype=torch.int64,
    )


def test_three_is_a_primitive_generator() -> None:
    assert pow(GF257_PRIMITIVE_GENERATOR, 256, GF257_MODULUS) == 1
    assert pow(GF257_PRIMITIVE_GENERATOR, 128, GF257_MODULUS) == 256
    assert root_order(GF257_PRIMITIVE_GENERATOR) == 256


@pytest.mark.parametrize("length", (1, 2, 4, 8, 16, 32, 64, 128, 256))
def test_exact_factorization_matches_direct_definition(length: int) -> None:
    panel = values(3, length, seed=1000 + length)

    assert root_order(root_for_length(length)) == length
    assert torch.equal(gf257_ntt_exact(panel), direct_ntt(panel))


def test_exact_inverse_and_convolution_identities() -> None:
    left = values(4, 256, seed=81)
    right = values(4, 256, seed=82)

    transformed = gf257_ntt_exact(left)
    assert torch.equal(gf257_ntt_inverse_exact(transformed), left)
    assert torch.equal(gf257_ntt_inverse_exact(direct_ntt(left)), left)
    spectral = gf257_ntt_inverse_exact(
        torch.remainder(gf257_ntt_exact(left) * gf257_ntt_exact(right), 257)
    )
    assert torch.equal(spectral, direct_circular_convolution(left, right))


def test_arbitrary_invertible_stage_bank_roundtrips_exactly() -> None:
    bank = random_invertible_bank(8, seed=991)
    panel = values(5, 256, seed=992)

    transformed, _trace = gf257_ntt_stagewise(bank, panel)

    assert torch.equal(gf257_ntt_inverse_stagewise(bank, transformed), panel)
    assert not torch.equal(transformed, gf257_ntt_exact(panel))


def test_transport_copies_one_core_into_independent_storage() -> None:
    core = exact_butterfly_core()
    bank = transport_shared_core(core, maximum_stages=8)

    assert all(stage == core for stage in bank.cores)
    assert len({id(stage) for stage in bank.cores}) == 8


@pytest.mark.parametrize("length", (0, 3, 6, 257))
def test_invalid_radix2_lengths_are_rejected(length: int) -> None:
    panel = torch.zeros(length, dtype=torch.int64)
    with pytest.raises(ValueError, match="power of two"):
        gf257_ntt_exact(panel)
