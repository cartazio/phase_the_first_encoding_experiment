from __future__ import annotations

import pytest
import torch

from phase_the_first.fourier_recurrence import (
    ComplexButterflyCore,
    StagewiseComplexButterflyBank,
    bit_reversal_indices,
    direct_circular_convolution,
    direct_dft,
    exact_stagewise_bank,
    radix2_fft_exact,
    radix2_fft_shared,
    radix2_fft_stagewise,
    radix2_ifft_exact,
    transport_shared_core,
)


@pytest.mark.parametrize("length", (1, 2, 4, 8, 16, 32, 64, 128, 256))
def test_exact_factorization_matches_torch_fft(length: int) -> None:
    generator = torch.Generator(device="cpu").manual_seed(1000 + length)
    values = torch.complex(
        torch.randn(3, length, generator=generator, dtype=torch.float64),
        torch.randn(3, length, generator=generator, dtype=torch.float64),
    )

    actual = radix2_fft_exact(values)

    torch.testing.assert_close(actual, torch.fft.fft(values), rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(actual, direct_dft(values), rtol=1e-10, atol=1e-10)


def test_direct_dft_can_compute_complex128_external_reference() -> None:
    generator = torch.Generator(device="cpu").manual_seed(1701)
    values = torch.complex(
        torch.randn(3, 256, generator=generator, dtype=torch.float32),
        torch.randn(3, 256, generator=generator, dtype=torch.float32),
    )

    external = direct_dft(values, output_dtype=torch.complex128)
    exact_128 = radix2_fft_exact(values.to(torch.complex128))

    assert external.dtype == torch.complex128
    torch.testing.assert_close(external, exact_128, rtol=2.0e-12, atol=2.0e-12)


def test_bit_reversal_is_exact() -> None:
    assert bit_reversal_indices(8, device=torch.device("cpu")).tolist() == [
        0,
        4,
        2,
        6,
        1,
        5,
        3,
        7,
    ]


def test_exact_inverse_parseval_and_circular_convolution() -> None:
    generator = torch.Generator(device="cpu").manual_seed(82)
    left = torch.complex(
        torch.randn(5, 32, generator=generator, dtype=torch.float64),
        torch.randn(5, 32, generator=generator, dtype=torch.float64),
    )
    right = torch.complex(
        torch.randn(5, 32, generator=generator, dtype=torch.float64),
        torch.randn(5, 32, generator=generator, dtype=torch.float64),
    )
    transformed = radix2_fft_exact(left)

    torch.testing.assert_close(radix2_ifft_exact(transformed), left)
    torch.testing.assert_close(
        transformed.abs().square().sum(dim=-1),
        32 * left.abs().square().sum(dim=-1),
    )
    convolution = radix2_ifft_exact(radix2_fft_exact(left) * radix2_fft_exact(right))
    torch.testing.assert_close(
        convolution,
        torch.fft.ifft(torch.fft.fft(left) * torch.fft.fft(right)),
    )
    torch.testing.assert_close(
        convolution,
        direct_circular_convolution(left, right),
    )


def test_exact_shared_stagewise_and_transport_agree() -> None:
    values = torch.complex(
        torch.arange(32, dtype=torch.float32).reshape(2, 16),
        torch.zeros(2, 16),
    )
    shared = ComplexButterflyCore(seed=11)
    with torch.no_grad():
        shared.coefficients.copy_(
            torch.tensor(((1, 1), (1, -1)), dtype=torch.complex64)
        )
    transported = transport_shared_core(shared, maximum_stages=8)
    stagewise = exact_stagewise_bank(8)

    shared_output, _shared_trace = radix2_fft_shared(shared, values)
    transported_output, _transported_trace = radix2_fft_stagewise(transported, values)
    stagewise_output, _stagewise_trace = radix2_fft_stagewise(stagewise, values)

    torch.testing.assert_close(shared_output, radix2_fft_exact(values))
    torch.testing.assert_close(transported_output, shared_output)
    torch.testing.assert_close(stagewise_output, shared_output)


def test_cyclic_seen_stage_mapping_leaves_held_out_stages_unexposed() -> None:
    bank = StagewiseComplexButterflyBank(8, seed=19)
    values = torch.complex(
        torch.randn(3, 16),
        torch.randn(3, 16),
    )
    mappings = tuple(
        tuple((stage + offset) % 4 for stage in range(4)) for offset in range(4)
    )
    losses = tuple(
        radix2_fft_stagewise(
            bank,
            values,
            physical_stage_mapping=mapping,
        )[0]
        .abs()
        .square()
        .mean()
        for mapping in mappings
    )
    loss = torch.stack(losses).sum()
    loss.backward()

    assert bank.coefficients.grad is not None
    assert bool(torch.all(bank.coefficients.grad[:4].abs().sum(dim=(-2, -1)) > 0))
    assert torch.count_nonzero(bank.coefficients.grad[4:]) == 0


@pytest.mark.parametrize("length", (0, 3, 6))
def test_invalid_radix2_lengths_are_rejected(length: int) -> None:
    values = torch.zeros(length, dtype=torch.complex64)
    with pytest.raises(ValueError, match="power of two"):
        radix2_fft_exact(values)
