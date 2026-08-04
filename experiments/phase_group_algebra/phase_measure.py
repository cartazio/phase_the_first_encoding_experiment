"""Differentiable phase-moment state over a cyclic semantic group.

A scalar state x = sum_j a_j delta[g_j] is represented by K Fourier moments

    M[k] = sum_j a_j exp(2 pi i k g_j / N),  k = 0..K-1.

Vector-valued coefficients replace a_j by value vectors. Translation, binding,
and finite differences are pointwise phase operations. With K >= 2S, an
S-sparse scalar state is generically recoverable by Prony/Berlekamp-Massey;
recovery is intentionally not in the neural hot path.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
from torch import Tensor


def phase_powers(points: Tensor, moments: int, modulus: int, *, dtype: torch.dtype) -> Tensor:
    """Return exp(2π i k point/N), shape [..., moments]."""
    if points.dtype not in (torch.int32, torch.int64):
        raise TypeError("points must be integer group indices")
    real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
    theta = points.to(real_dtype) * (2.0 * math.pi / modulus)
    k = torch.arange(moments, device=points.device, dtype=real_dtype)
    return torch.polar(torch.ones_like(theta[..., None] * k), theta[..., None] * k).to(dtype)


def encode_measure(
    points: Tensor,
    weights: Tensor,
    values: Optional[Tensor],
    moments: int,
    modulus: int,
    *,
    dtype: torch.dtype = torch.complex64,
) -> Tensor:
    """Encode scalar or vector-valued sparse atoms into phase moments.

    points:  [T] integer indices
    weights: [T] real/complex amplitudes
    values:  None for scalar state, otherwise [T, D]
    result:  [K] or [K, D] complex moments
    """
    if points.ndim != 1 or weights.ndim != 1 or points.shape[0] != weights.shape[0]:
        raise ValueError("points and weights must have matching shape [T]")
    phases = phase_powers(points, moments, modulus, dtype=dtype)  # [T,K]
    weighted = phases * weights.to(dtype)[:, None]
    if values is None:
        return weighted.sum(dim=0)
    if values.ndim != 2 or values.shape[0] != points.shape[0]:
        raise ValueError("values must have shape [T,D]")
    return torch.einsum("tk,td->kd", weighted, values.to(dtype))


def translate(moments: Tensor, shift: Tensor | int | float, modulus: int) -> Tensor:
    """Translate the represented state by a discrete or continuous group shift."""
    k = torch.arange(moments.shape[0], device=moments.device, dtype=moments.real.dtype)
    shift_t = torch.as_tensor(shift, device=moments.device, dtype=moments.real.dtype)
    phase = torch.polar(torch.ones_like(k), k * shift_t * (2.0 * math.pi / modulus))
    shape = (moments.shape[0],) + (1,) * (moments.ndim - 1)
    return moments * phase.reshape(shape)


def finite_difference(moments: Tensor, shift: Tensor | int | float, modulus: int) -> Tensor:
    return translate(moments, shift, modulus) - moments


def bind(left: Tensor, right: Tensor) -> Tensor:
    """Group-algebra convolution in phase coordinates."""
    if left.shape != right.shape:
        raise ValueError("binding requires matching moment shapes")
    return left * right


def query(moments: Tensor, point: Tensor | int | float, modulus: int) -> Tensor:
    """Truncated inverse-Fourier correlation at one point.

    This is a smooth neural read, not exact sparse decoding.
    """
    k = torch.arange(moments.shape[0], device=moments.device, dtype=moments.real.dtype)
    point_t = torch.as_tensor(point, device=moments.device, dtype=moments.real.dtype)
    phase = torch.polar(torch.ones_like(k), -k * point_t * (2.0 * math.pi / modulus))
    shape = (moments.shape[0],) + (1,) * (moments.ndim - 1)
    return (moments * phase.reshape(shape)).mean(dim=0)


@dataclass(frozen=True)
class PhaseMeasureConfig:
    modulus: int
    moments: int
    value_width: int
    dtype: torch.dtype = torch.complex64


class PhaseMeasureMemory(torch.nn.Module):
    """Streaming/vectorized phase-moment memory with fixed group addresses."""

    def __init__(self, config: PhaseMeasureConfig) -> None:
        super().__init__()
        self.config = config

    def forward(self, points: Tensor, weights: Tensor, values: Tensor) -> Tensor:
        return encode_measure(
            points,
            weights,
            values,
            self.config.moments,
            self.config.modulus,
            dtype=self.config.dtype,
        )

    def stream(self, points: Tensor, weights: Tensor, values: Tensor) -> Tensor:
        K, D = self.config.moments, self.config.value_width
        state = torch.zeros((K, D), device=values.device, dtype=self.config.dtype)
        for t in range(points.shape[0]):
            p = phase_powers(points[t:t+1], K, self.config.modulus, dtype=self.config.dtype)[0]
            state = state + p[:, None] * weights[t].to(self.config.dtype) * values[t].to(self.config.dtype)[None, :]
        return state
