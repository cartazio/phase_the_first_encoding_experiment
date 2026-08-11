"""Linear maps whose every stored parameter has literal compact support.

Two constructions, both trained by ordinary AdamW plus a post-step projection
back to the declared support (same discipline as ``parameter_geometry.py``):

* ``CompactBoxLinear`` stores one angle per weight entry.  The effective
  weight is ``radius * sin(theta) / sqrt(fan_in)``: stored parameters live on
  a product of circles, effective weights in a closed box.  Gradient through
  ``sin`` vanishes at the box boundary, so the box is soft-saturating rather
  than a hard clip.

* ``CompactStiefelLinear`` stores a strictly-upper-triangular tensor with
  entries clamped to ``[-1, 1]`` plus one signed amplitude per output row in
  ``[-1, 1]``.  The Cayley transform of the induced skew-symmetric matrix is
  special orthogonal; slicing rows/columns gives a Stiefel frame.  The
  effective weight is ``radius * diag(scale) @ Q[:out, :in]``.  SO(n) and the
  clamped raw entries are compact, so the whole parameter set is compact and
  the effective map has spectral norm at most ``radius``.

``project_compact_parameters_`` is the single traversal that returns every
declared parameter to its support, mirroring ``project_prime_phase_parameters_``.

Vendored with provenance from phase_the_first_encoding_experiment
(src/phase_the_first/{phase_codebooks,byte_language_model}.py, branch
carters_intern/prime-phase-zoom): ``shortest_arc_distance``,
``projective_ray_distance``, ``byte_bits``, ``binary_phase_targets``,
``centered_orthogonal_bit_byte_codebook``.

Author: Carter Schonwald
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import cast

import torch
from torch import Tensor, nn

# ---------------------------------------------------------------------------
# Vendored fixed-codebook primitives (provenance in module docstring).
# ---------------------------------------------------------------------------


def shortest_arc_distance(left: Tensor, right: Tensor) -> Tensor:
    """Unsigned length of the shorter arc between two angles."""
    remainder = torch.remainder(torch.abs(left.float() - right.float()), math.tau)
    return torch.minimum(remainder, math.tau - remainder)


def projective_ray_distance(left: Tensor, right: Tensor) -> Tensor:
    """Unoriented angular distance after identifying antipodal vectors."""
    oriented = shortest_arc_distance(left, right)
    return torch.minimum(oriented, math.pi - oriented)


def byte_bits(targets: Tensor) -> Tensor:
    """Expand bytes into eight little-endian binary coordinates."""
    lane = torch.arange(8, device=targets.device, dtype=torch.int64)
    return torch.bitwise_and(
        torch.bitwise_right_shift(targets.to(torch.int64)[..., None], lane), 1
    )


def binary_phase_targets(
    targets: Tensor, zero_bit_radians: Tensor, one_bit_radians: Tensor
) -> Tensor:
    """Encode byte bits using explicit zero and one representatives."""
    if zero_bit_radians.shape != (8,) or one_bit_radians.shape != (8,):
        raise ValueError("binary phase code must specify exactly eight slots")
    bits = byte_bits(targets).bool()
    zero = zero_bit_radians.to(device=targets.device, dtype=torch.float32)
    one = one_bit_radians.to(device=targets.device, dtype=torch.float32)
    return torch.where(bits, one, zero)


def centered_orthogonal_bit_byte_codebook() -> Tensor:
    """Encode byte bits as symmetric rays at minus/plus one eighth turn."""
    zero = torch.full((8,), -0.25 * math.pi, dtype=torch.float32)
    one = torch.full((8,), 0.25 * math.pi, dtype=torch.float32)
    return binary_phase_targets(torch.arange(256, dtype=torch.int64), zero, one)


# ---------------------------------------------------------------------------
# Marker classes: same taxonomy as parameter_geometry.py.
# ---------------------------------------------------------------------------


class PhaseAngleParameterModule(nn.Module):
    """Marker for modules whose direct parameters are angles on the circle."""


class CompactIntervalParameterModule(nn.Module):
    """Marker for modules whose direct parameters live in a closed interval."""


class CompactBoxLinear(PhaseAngleParameterModule):
    """Linear map with one stored angle per entry; weights in a closed box.

    By default the effective weight is ``radius * sin(theta) / sqrt(fan_in)``.
    An explicit ``coefficient_bound`` separates compact-domain allocation from
    fan-in scaling, giving ``weight = coefficient_bound * sin(theta)``.
    Stored parameters live on ``(S^1)^(out*in)`` after retraction.
    """

    theta: nn.Parameter

    def __init__(
        self,
        in_features: int,
        out_features: int,
        radius: float = 3.0,
        *,
        coefficient_bound: float | None = None,
    ) -> None:
        super().__init__()
        if in_features < 1 or out_features < 1:
            raise ValueError("compact box linear needs nonempty axes")
        if radius <= 0.0:
            raise ValueError("compact box radius must be positive")
        self.in_features = in_features
        self.out_features = out_features
        self.radius = radius
        if coefficient_bound is None:
            coefficient_bound = radius / math.sqrt(in_features)
        if not math.isfinite(coefficient_bound) or coefficient_bound <= 0.0:
            raise ValueError("compact coefficient bound must be finite and positive")
        self.coefficient_bound = coefficient_bound
        target_std = math.sqrt(2.0) * math.sqrt(2.0 / (in_features + out_features))
        draw = torch.randn(out_features, in_features) * target_std
        ratio = (draw / coefficient_bound).clamp(-0.99, 0.99)
        self.theta = nn.Parameter(torch.asin(ratio))

    @property
    def effective_weight(self) -> Tensor:
        return self.coefficient_bound * torch.sin(self.theta)

    def forward(self, features: Tensor) -> Tensor:
        return nn.functional.linear(features, self.effective_weight)

    @torch.no_grad()
    def retract_parameters_(self) -> None:
        self.theta.copy_(
            torch.remainder(self.theta.float() + math.pi, math.tau) - math.pi
        )


class CompactBoxEmbedding(PhaseAngleParameterModule):
    """Embedding table stored as angles; rows live in a closed box."""

    theta: nn.Parameter

    def __init__(
        self,
        vocabulary: int,
        width: int,
        radius: float = 3.0,
        *,
        coefficient_bound: float | None = None,
    ) -> None:
        super().__init__()
        self.width = width
        self.radius = radius
        if coefficient_bound is None:
            coefficient_bound = radius
        if not math.isfinite(coefficient_bound) or coefficient_bound <= 0.0:
            raise ValueError("compact embedding bound must be finite and positive")
        self.coefficient_bound = coefficient_bound
        target_std = 1.0
        draw = torch.randn(vocabulary, width) * target_std
        ratio = (draw / coefficient_bound).clamp(-0.99, 0.99)
        self.theta = nn.Parameter(torch.asin(ratio))

    def forward(self, tokens: Tensor) -> Tensor:
        return self.coefficient_bound * torch.sin(self.theta)[tokens]

    @torch.no_grad()
    def retract_parameters_(self) -> None:
        self.theta.copy_(
            torch.remainder(self.theta.float() + math.pi, math.tau) - math.pi
        )


class CompactStiefelLinear(CompactIntervalParameterModule):
    """Bounded-amplitude Stiefel-frame linear map via the Cayley transform.

    Stored parameters: strictly-upper-triangular ``raw`` entries in ``[-1, 1]``
    and per-output-row signed ``scale`` in ``[-1, 1]``.  Both supports are
    closed intervals; projection is clamping.  The effective weight is
    ``radius * diag(scale) @ Q[:out, :in]`` with ``Q = (I - A)(I + A)^{-1}``
    and ``A`` skew-symmetric, so every effective row has norm at most
    ``radius`` and the map's spectral norm is at most ``radius``.
    """

    raw: nn.Parameter
    scale: nn.Parameter
    triangle_mask: Tensor

    def __init__(self, in_features: int, out_features: int, radius: float = 2.0) -> None:
        super().__init__()
        if in_features < 1 or out_features < 1:
            raise ValueError("compact stiefel linear needs nonempty axes")
        if radius <= 0.0:
            raise ValueError("compact stiefel radius must be positive")
        self.in_features = in_features
        self.out_features = out_features
        self.radius = radius
        frame = max(in_features, out_features)
        self.frame = frame
        self.raw = nn.Parameter(torch.empty(frame, frame).uniform_(-0.25, 0.25))
        target_std = math.sqrt(2.0) * math.sqrt(2.0 / (in_features + out_features))
        initial_scale = min(0.98, target_std * math.sqrt(frame) / radius)
        self.scale = nn.Parameter(torch.full((out_features,), initial_scale))
        self.register_buffer(
            "triangle_mask",
            torch.triu(torch.ones(frame, frame, dtype=torch.bool), diagonal=1),
            persistent=False,
        )

    def _orthogonal_frame(self) -> Tensor:
        upper = torch.where(self.triangle_mask, self.raw, torch.zeros(()))
        skew = upper - upper.transpose(-2, -1)
        identity = torch.eye(self.frame, device=skew.device, dtype=skew.dtype)
        return cast(Tensor, torch.linalg.solve(identity + skew, identity - skew))

    @property
    def effective_weight(self) -> Tensor:
        frame = self._orthogonal_frame()[: self.out_features, : self.in_features]
        return self.radius * self.scale[:, None] * frame

    def forward(self, features: Tensor) -> Tensor:
        return nn.functional.linear(features, self.effective_weight)

    @torch.no_grad()
    def project_parameters_(self) -> None:
        self.raw.clamp_(-1.0, 1.0)
        self.scale.clamp_(-1.0, 1.0)


@torch.no_grad()
def project_compact_parameters_(module: nn.Module) -> None:
    """Return every declared circular or interval parameter to its support.

    Dispatch is structural: any module exposing ``retract_parameters_`` (circle
    supports) or ``project_parameters_`` (interval supports) is returned to its
    declared support, so new compact-support heads participate without editing
    this traversal.
    """
    for child in module.modules():
        retract = getattr(child, "retract_parameters_", None)
        if callable(retract):
            retract()
            continue
        project = getattr(child, "project_parameters_", None)
        if callable(project):
            project()


def assert_all_parameters_compact(module: nn.Module) -> None:
    """Raise unless every trainable parameter belongs to a compact-support module.

    Ownership is declared, not inferred: the three module families here own all
    their direct parameters, and any other module may expose
    ``compact_parameters()`` naming exactly the direct parameters whose support
    is compact (so a module with one circle parameter and one unbounded gain
    cannot bless the gain by association).
    """
    compact_owned: set[int] = set()
    for child in module.modules():
        if isinstance(
            child,
            (CompactBoxLinear, CompactBoxEmbedding, CompactStiefelLinear),
        ):
            for parameter in child.parameters(recurse=False):
                compact_owned.add(id(parameter))
            continue
        declared = getattr(child, "compact_parameters", None)
        if callable(declared):
            owned = cast(Callable[[], Iterable[nn.Parameter]], declared)()
            compact_owned.update(id(parameter) for parameter in owned)
    loose = [
        name
        for name, parameter in module.named_parameters()
        if parameter.requires_grad and id(parameter) not in compact_owned
    ]
    if loose:
        raise AssertionError(f"parameters outside compact support: {loose}")
