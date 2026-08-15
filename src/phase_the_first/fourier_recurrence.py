"""Complex radix-2 butterfly execution and trainable butterfly modules.

This module defines shared and stage-specific trainable butterfly modules. Experiment data,
training policy, artifact publication, and conclusions live elsewhere.

Author: Carter Schonwald
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor, nn

type ButterflyOperation = Callable[[Tensor, int], Tensor]


def radix2_stage_count(length: int) -> int:
    """Return log2(length), rejecting non-power-of-two transforms."""
    if length < 1 or length & (length - 1):
        raise ValueError("radix-2 transform length must be a positive power of two")
    return length.bit_length() - 1


def bit_reversal_indices(length: int, *, device: torch.device) -> Tensor:
    stages = radix2_stage_count(length)
    values = torch.arange(length, dtype=torch.int64, device=device)
    reversed_values = torch.zeros_like(values)
    for bit in range(stages):
        reversed_values |= values.bitwise_right_shift(bit).bitwise_and(1) << (
            stages - 1 - bit
        )
    return reversed_values


def analytic_twiddles(
    size: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    """Return forward-DFT twiddles for one radix-2 stage."""
    if size < 2 or size & (size - 1):
        raise ValueError("butterfly size must be a power of two of at least two")
    if dtype not in (torch.complex64, torch.complex128):
        raise TypeError("Fourier twiddles require a complex dtype")
    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
    positions = torch.arange(size // 2, dtype=real_dtype, device=device)
    angles = -2.0 * math.pi * positions / size
    return torch.polar(torch.ones_like(angles), angles).to(dtype=dtype)


def exact_butterfly_coefficients(
    *,
    dtype: torch.dtype = torch.complex64,
    device: torch.device | None = None,
) -> Tensor:
    if dtype not in (torch.complex64, torch.complex128):
        raise TypeError("butterfly coefficients require a complex dtype")
    execution_device = torch.device("cpu") if device is None else device
    return torch.tensor(
        ((1.0, 1.0), (1.0, -1.0)),
        dtype=dtype,
        device=execution_device,
    )


class ComplexButterflyCore(nn.Module):
    """One learned complex two-input/two-output butterfly circuit."""

    coefficients: nn.Parameter

    def __init__(self, *, seed: int, dtype: torch.dtype = torch.complex64) -> None:
        super().__init__()
        if dtype not in (torch.complex64, torch.complex128):
            raise TypeError("butterfly core requires a complex dtype")
        real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
        generator = torch.Generator(device="cpu").manual_seed(seed)
        real = torch.empty(2, 2, dtype=real_dtype).uniform_(
            -0.1, 0.1, generator=generator
        )
        imaginary = torch.empty(2, 2, dtype=real_dtype).uniform_(
            -0.1, 0.1, generator=generator
        )
        self.coefficients = nn.Parameter(torch.complex(real, imaginary))

    def forward(self, pairs: Tensor) -> Tensor:
        if pairs.shape[-1] != 2:
            raise ValueError("butterfly input must end in two lanes")
        return pairs @ self.coefficients.T


class StagewiseComplexButterflyBank(nn.Module):
    """One independently learned butterfly core per physical stage."""

    coefficients: nn.Parameter

    def __init__(
        self,
        maximum_stages: int,
        *,
        seed: int,
        dtype: torch.dtype = torch.complex64,
    ) -> None:
        super().__init__()
        if maximum_stages < 1:
            raise ValueError("stagewise butterfly bank must contain a stage")
        if dtype not in (torch.complex64, torch.complex128):
            raise TypeError("stagewise butterfly bank requires a complex dtype")
        self.maximum_stages = maximum_stages
        real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
        generator = torch.Generator(device="cpu").manual_seed(seed)
        real = torch.empty(maximum_stages, 2, 2, dtype=real_dtype).uniform_(
            -0.1, 0.1, generator=generator
        )
        imaginary = torch.empty(maximum_stages, 2, 2, dtype=real_dtype).uniform_(
            -0.1, 0.1, generator=generator
        )
        self.coefficients = nn.Parameter(torch.complex(real, imaginary))

    def forward(self, pairs: Tensor, *, physical_stage: int) -> Tensor:
        if pairs.shape[-1] != 2:
            raise ValueError("butterfly input must end in two lanes")
        if not 0 <= physical_stage < self.maximum_stages:
            raise ValueError("physical butterfly stage lies outside the bank")
        return pairs @ self.coefficients[physical_stage].T


def transport_shared_core(
    core: ComplexButterflyCore,
    *,
    maximum_stages: int,
) -> StagewiseComplexButterflyBank:
    bank = StagewiseComplexButterflyBank(
        maximum_stages,
        seed=0,
        dtype=core.coefficients.dtype,
    ).to(device=core.coefficients.device)
    with torch.no_grad():
        bank.coefficients.copy_(core.coefficients.expand(maximum_stages, -1, -1))
    return bank


def exact_stagewise_bank(
    maximum_stages: int,
    *,
    dtype: torch.dtype = torch.complex64,
    device: torch.device | None = None,
) -> StagewiseComplexButterflyBank:
    bank = StagewiseComplexButterflyBank(
        maximum_stages,
        seed=0,
        dtype=dtype,
    )
    execution_device = torch.device("cpu") if device is None else device
    bank = bank.to(device=execution_device)
    with torch.no_grad():
        bank.coefficients.copy_(
            exact_butterfly_coefficients(dtype=dtype, device=execution_device).expand(
                maximum_stages, -1, -1
            )
        )
    return bank


def _radix2_fft(
    values: Tensor,
    operation: ButterflyOperation,
) -> tuple[Tensor, tuple[Tensor, ...]]:
    if values.ndim < 1:
        raise ValueError("Fourier input must have a transform dimension")
    if not values.is_complex():
        raise TypeError("Fourier input must use a complex dtype")
    length = values.shape[-1]
    stages = radix2_stage_count(length)
    state = values.index_select(
        -1,
        bit_reversal_indices(length, device=values.device),
    )
    trace: list[Tensor] = []
    batch_shape = state.shape[:-1]
    for logical_stage in range(stages):
        size = 1 << (logical_stage + 1)
        half = size // 2
        grouped = state.reshape(*batch_shape, length // size, size)
        upper = grouped[..., :half]
        lower = grouped[..., half:] * analytic_twiddles(
            size,
            dtype=values.dtype,
            device=values.device,
        )
        outputs = operation(torch.stack((upper, lower), dim=-1), logical_stage)
        if outputs.shape != (*upper.shape, 2):
            raise ValueError("butterfly operation returned the wrong shape")
        state = torch.cat((outputs[..., 0], outputs[..., 1]), dim=-1).reshape(
            *batch_shape, length
        )
        trace.append(state)
    return state, tuple(trace)


def radix2_fft_exact_trace(values: Tensor) -> tuple[Tensor, tuple[Tensor, ...]]:
    coefficients = exact_butterfly_coefficients(
        dtype=values.dtype,
        device=values.device,
    )

    def operation(pairs: Tensor, _logical_stage: int) -> Tensor:
        return pairs @ coefficients.T

    return _radix2_fft(values, operation)


def radix2_fft_exact(values: Tensor) -> Tensor:
    result, _trace = radix2_fft_exact_trace(values)
    return result


def radix2_fft_shared(
    core: ComplexButterflyCore,
    values: Tensor,
) -> tuple[Tensor, tuple[Tensor, ...]]:
    return _radix2_fft(values, lambda pairs, _stage: core(pairs))


def radix2_fft_stagewise(
    bank: StagewiseComplexButterflyBank,
    values: Tensor,
    *,
    physical_stage_mapping: tuple[int, ...] | None = None,
) -> tuple[Tensor, tuple[Tensor, ...]]:
    stage_count = radix2_stage_count(values.shape[-1])
    mapping = (
        tuple(range(stage_count))
        if physical_stage_mapping is None
        else physical_stage_mapping
    )
    if len(mapping) != stage_count:
        raise ValueError("physical-stage mapping must cover every logical stage")
    if len(set(mapping)) != len(mapping):
        raise ValueError("one transform cannot reuse a physical stage core")
    return _radix2_fft(
        values,
        lambda pairs, logical_stage: bank(
            pairs,
            physical_stage=mapping[logical_stage],
        ),
    )


def radix2_ifft_exact(values: Tensor) -> Tensor:
    return torch.conj(radix2_fft_exact(torch.conj(values))) / values.shape[-1]


def radix2_ifft_shared(core: ComplexButterflyCore, values: Tensor) -> Tensor:
    transformed, _trace = radix2_fft_shared(core, torch.conj(values))
    return torch.conj(transformed) / values.shape[-1]


def radix2_ifft_stagewise(
    bank: StagewiseComplexButterflyBank,
    values: Tensor,
    *,
    physical_stage_mapping: tuple[int, ...] | None = None,
) -> Tensor:
    transformed, _trace = radix2_fft_stagewise(
        bank,
        torch.conj(values),
        physical_stage_mapping=physical_stage_mapping,
    )
    return torch.conj(transformed) / values.shape[-1]


def direct_dft(
    values: Tensor,
    *,
    output_dtype: torch.dtype | None = None,
) -> Tensor:
    """Direct O(N^2) forward DFT oracle independent of factorization."""
    if values.ndim < 1 or not values.is_complex():
        raise TypeError("direct DFT input must have a complex transform dimension")
    length = values.shape[-1]
    radix2_stage_count(length)
    result_dtype = values.dtype if output_dtype is None else output_dtype
    if result_dtype not in (torch.complex64, torch.complex128):
        raise TypeError("direct DFT output must use a complex dtype")
    real_dtype = torch.float32 if result_dtype == torch.complex64 else torch.float64
    positions = torch.arange(length, dtype=real_dtype, device=values.device)
    angles = -2.0 * math.pi * positions[:, None] * positions[None, :] / length
    matrix = torch.polar(torch.ones_like(angles), angles).to(dtype=result_dtype)
    return values.to(dtype=result_dtype) @ matrix.T


def direct_circular_convolution(left: Tensor, right: Tensor) -> Tensor:
    """Direct O(N^2) circular convolution without a Fourier implementation."""
    if left.shape != right.shape or left.ndim < 1:
        raise ValueError("circular-convolution operands must have matching shapes")
    if not left.is_complex() or not right.is_complex():
        raise TypeError("circular-convolution operands must use a complex dtype")
    length = left.shape[-1]
    radix2_stage_count(length)
    output_positions = torch.arange(length, device=left.device)[:, None]
    left_positions = torch.arange(length, device=left.device)[None, :]
    right_positions = (output_positions - left_positions).remainder(length)
    gathered_right = right[..., right_positions]
    return torch.sum(left.unsqueeze(-2) * gathered_right, dim=-1)
