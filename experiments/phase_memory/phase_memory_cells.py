from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import math

import torch
from torch import Tensor, nn


def as_complex(x: Tensor) -> Tensor:
    """Last axis stores [re_0, im_0, re_1, im_1, ...]."""
    if x.shape[-1] % 2:
        raise ValueError(f"complex interleaved width must be even, got {x.shape[-1]}")
    return torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2).contiguous())


def as_real_pairs(z: Tensor) -> Tensor:
    return torch.view_as_real(z).reshape(*z.shape[:-1], -1)


def safe_unit(z: Tensor, eps: float = 1e-6) -> Tensor:
    return z / torch.sqrt(z.real.square() + z.imag.square() + eps * eps)


@dataclass(frozen=True)
class Budget:
    parameters: int
    recurrent_scalars: int
    local_buffer_scalars: int = 0


class RoleEncoderBase(nn.Module):
    role_width: int
    address_scalars: int

    def budget(self, value_width: int) -> Budget:
        return Budget(
            parameters=sum(p.numel() * (2 if p.is_complex() else 1) for p in self.parameters()),
            recurrent_scalars=self.address_scalars * value_width,
        )


class RealDiagonalRoleEncoder(RoleEncoderBase):
    """Real linear feature map with a complex-valued diagonal bilinear readout.

    The memory is real, shape [address_scalars, value_width]. Two learned real
    query contractions produce the real and imaginary output channels. This is
    a standard finite-feature linear-attention baseline; it does not hard-code
    the complex multiplication table.
    """

    def __init__(self, role_width: int, address_scalars: int, *, bias: bool = False):
        super().__init__()
        self.role_width = role_width
        self.address_scalars = address_scalars
        self.key = nn.Linear(role_width, address_scalars, bias=bias)
        self.query_re = nn.Linear(role_width, address_scalars, bias=bias)
        self.query_im = nn.Linear(role_width, address_scalars, bias=bias)
        self.log_scale = nn.Parameter(torch.zeros(()))

    def encode_key(self, role: Tensor) -> Tensor:
        return self.key(role)

    def encode_query_pair(self, role: Tensor) -> tuple[Tensor, Tensor]:
        scale = self.log_scale.exp() / (self.address_scalars ** 0.5)
        return self.query_re(role) * scale, self.query_im(role) * scale


class ComplexRoleEncoder(RoleEncoderBase):
    """Unconstrained complex embedding, represented by paired real outputs."""

    def __init__(self, role_width: int, complex_width: int, *, bias: bool = False):
        super().__init__()
        self.role_width = role_width
        self.complex_width = complex_width
        self.address_scalars = 2 * complex_width
        self.proj = nn.Linear(role_width, 2 * complex_width, bias=bias)
        self.mode_weight_re = nn.Parameter(torch.ones(complex_width))
        self.mode_weight_im = nn.Parameter(torch.zeros(complex_width))

    def encode(self, role: Tensor) -> Tensor:
        return as_complex(self.proj(role))

    def coefficient_scale(self) -> Tensor:
        return torch.complex(self.mode_weight_re, self.mode_weight_im) / (
            self.complex_width ** 0.5
        )


class AmplitudePhaseRoleEncoder(RoleEncoderBase):
    """Compositional phase map with an independent bounded amplitude gate."""

    def __init__(self, role_width: int, complex_width: int, *, bias: bool = False):
        super().__init__()
        self.role_width = role_width
        self.complex_width = complex_width
        self.address_scalars = 2 * complex_width
        self.angle = nn.Linear(role_width, complex_width, bias=bias)
        self.amplitude = nn.Linear(role_width, complex_width, bias=bias)
        # A near-zero angle matrix makes every role initially coherent, which
        # inflates the kernel by O(D) and creates an easy collapse-to-zero
        # basin. Start with dispersed phases and unit amplitude instead.
        nn.init.uniform_(self.angle.weight, -math.pi, math.pi)
        nn.init.zeros_(self.amplitude.weight)
        initial_mode = 1.0 / (complex_width ** 0.5)
        self.mode_weight_re = nn.Parameter(torch.full((complex_width,), initial_mode))
        self.mode_weight_im = nn.Parameter(torch.zeros(complex_width))

    def encode(self, role: Tensor) -> Tensor:
        theta = self.angle(role)
        gate = 2.0 * torch.sigmoid(self.amplitude(role))
        return gate * torch.polar(torch.ones_like(theta), theta)

    def coefficient_scale(self) -> Tensor:
        return torch.complex(self.mode_weight_re, self.mode_weight_im) / (
            self.complex_width ** 0.5
        )


class RealLinearMemory(nn.Module):
    def __init__(self, role_width: int, address_scalars: int, value_width: int):
        super().__init__()
        self.encoder = RealDiagonalRoleEncoder(role_width, address_scalars)
        self.value_width = value_width

    def forward(self, write_roles: Tensor, values: Tensor, query_role: Tensor) -> Tensor:
        # K: [B,T,A], V: [B,T,V], state: [B,A,V]
        k = self.encoder.encode_key(write_roles)
        state = torch.einsum("bta,btv->bav", k, values)
        qr, qi = self.encoder.encode_query_pair(query_role)
        yr = torch.einsum("ba,bav->bv", qr, state)
        yi = torch.einsum("ba,bav->bv", qi, state)
        return torch.complex(yr, yi)

    def budget(self) -> Budget:
        return self.encoder.budget(self.value_width)


class ComplexBilinearMemory(nn.Module):
    def __init__(self, role_width: int, complex_width: int, value_width: int):
        super().__init__()
        self.encoder = ComplexRoleEncoder(role_width, complex_width)
        self.value_width = value_width

    def codes(self, roles: Tensor) -> Tensor:
        return self.encoder.encode(roles)

    def forward(self, write_roles: Tensor, values: Tensor, query_role: Tensor) -> Tensor:
        k = self.codes(write_roles)
        q = self.codes(query_role)
        state = torch.einsum("btd,btv->bdv", k.conj(), values.to(k.dtype))
        return torch.einsum("bd,d,bdv->bv", q, self.encoder.coefficient_scale(), state)

    def budget(self) -> Budget:
        return self.encoder.budget(self.value_width)


class AmplitudePhaseMemory(nn.Module):
    def __init__(self, role_width: int, complex_width: int, value_width: int):
        super().__init__()
        self.encoder = AmplitudePhaseRoleEncoder(role_width, complex_width)
        self.value_width = value_width

    def codes(self, roles: Tensor) -> Tensor:
        return self.encoder.encode(roles)

    def forward(self, write_roles: Tensor, values: Tensor, query_role: Tensor) -> Tensor:
        k = self.codes(write_roles)
        q = self.codes(query_role)
        state = torch.einsum("btd,btv->bdv", k.conj(), values.to(k.dtype))
        return torch.einsum("bd,d,bdv->bv", q, self.encoder.coefficient_scale(), state)

    def budget(self) -> Budget:
        return self.encoder.budget(self.value_width)


class PhaseLocalHybrid(AmplitudePhaseMemory):
    """Phase global memory plus exact local retrieval over a suffix.

    The local branch shares role codes and values, so it adds no projection
    parameters. It does add W * (2D + V) scalar buffer state at inference.
    """

    def __init__(
        self,
        role_width: int,
        complex_width: int,
        value_width: int,
        local_window: int,
    ):
        super().__init__(role_width, complex_width, value_width)
        self.local_window = local_window
        self.log_recency = nn.Parameter(torch.tensor(-1.0))
        # Local-vs-global selection is confidence-driven rather than a fixed
        # convex mixture. Exact phase matches should route to the suffix; weak
        # matches leave the long associative memory in control.
        self.log_gate_slope = nn.Parameter(torch.tensor(math.log(12.0)))
        self.gate_threshold = nn.Parameter(torch.tensor(0.65))

    def forward(
        self,
        write_roles: Tensor,
        values: Tensor,
        query_role: Tensor,
        *,
        return_parts: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        global_out = super().forward(write_roles, values, query_role)
        q = self.codes(query_role)
        # Normalize the commutative global read by coherent address mass. This
        # changes repeated writes from an unbounded sum into a bounded average,
        # so a small residual global gate cannot overwhelm an exact local hit.
        all_k = self.codes(write_roles)
        count_state = all_k.conj().sum(dim=1)
        mass = torch.einsum("bd,d,bd->b", q, self.encoder.coefficient_scale(), count_state)
        inv_mass = mass.conj() / (mass.abs().square() + 1e-4)
        global_out = global_out * inv_mass[:, None]
        k = all_k[:, -self.local_window :]
        v = values[:, -self.local_window :]
        # Strip amplitude only for the local identity test. This makes the
        # confidence a cosine on the phase torus and keeps it in [-1,1].
        ku = safe_unit(k)
        qu = safe_unit(q)
        alignment = torch.einsum("bd,btd->bt", qu, ku.conj()).real / k.shape[-1]
        w = alignment.shape[-1]
        recency = torch.linspace(-1.0, 0.0, w, device=alignment.device, dtype=alignment.dtype)
        score = alignment + self.log_recency.exp() * recency
        prob = torch.softmax(score, dim=-1)
        local_real = torch.einsum("bt,btv->bv", prob, v)
        local_out = torch.complex(local_real, torch.zeros_like(local_real))
        confidence = alignment.max(dim=-1).values
        gate = torch.sigmoid(self.log_gate_slope.exp() * (confidence - self.gate_threshold))
        out = (1.0 - gate[:, None]) * global_out + gate[:, None] * local_out
        if return_parts:
            return out, global_out, local_out
        return out

    def budget(self) -> Budget:
        b = super().budget()
        return Budget(
            parameters=sum(p.numel() * (2 if p.is_complex() else 1) for p in self.parameters()),
            recurrent_scalars=b.recurrent_scalars,
            local_buffer_scalars=self.local_window
            * (self.encoder.address_scalars + self.value_width),
        )


Model = RealLinearMemory | ComplexBilinearMemory | AmplitudePhaseMemory | PhaseLocalHybrid


def normalized_complex_mse(pred: Tensor, target: Tensor, eps: float = 1e-8) -> Tensor:
    num = (pred - target).abs().square().mean()
    den = target.abs().square().mean().clamp_min(eps)
    return num / den


def logits_from_complex(out: Tensor) -> Tensor:
    # Magnitude preserves phase-coherent support but is nonnegative. Add real
    # alignment so an exactly aligned witness has a stronger logit than a
    # purely quadrature witness of equal magnitude.
    return out.real + 0.25 * out.abs()
