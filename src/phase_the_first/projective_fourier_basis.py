"""Half-restricted C257 Fourier bins and projective update distributions.

The language candidate restricts the prime representation twice without
changing its modulus: frequencies retain DC plus one of each of 128 conjugate
pairs, and every retained character is represented by a half-circle phase
``theta in [0, pi)`` observed only through ``exp(2 i theta)``.  A learned radial
coefficient receives group L1, removing whole Fourier bins rather than
privileging Cartesian axes.  Oriented C514 lifts remain coordinate proofs and
are not the semantic embedding.

Author: Carter Schonwald
"""

from __future__ import annotations

import math
from typing import cast

import torch
from torch import Tensor

ROOT257_MODULUS = 257
ROOT257_POSITIVE_FREQUENCIES = (ROOT257_MODULUS - 1) // 2
ROOT257_ORIENTED_DOUBLE_COVER_ORDER = 2 * ROOT257_MODULUS
ROOT257_INVERSE_OF_TWO = 129


def _real_same_shape(name: str, values: tuple[Tensor, ...]) -> None:
    if not values:
        raise ValueError(f"{name} requires at least one tensor")
    shape = values[0].shape
    for value in values:
        if torch.is_complex(value):
            raise TypeError(f"{name} requires real tensors")
        if value.shape != shape:
            raise ValueError(f"{name} tensors must have identical shapes")


def root257_positive_character_phases(
    *,
    include_null: bool,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> Tensor:
    """Return phases for frequencies 1..128 over C257 elements."""

    if not dtype.is_floating_point:
        raise TypeError("character phases require a floating dtype")
    first_element = 0 if include_null else 1
    elements = torch.arange(
        first_element, ROOT257_MODULUS, dtype=torch.int64, device=device
    )[:, None]
    frequencies = torch.arange(
        1,
        ROOT257_POSITIVE_FREQUENCIES + 1,
        dtype=torch.int64,
        device=device,
    )[None, :]
    residues = torch.remainder(elements * frequencies, ROOT257_MODULUS)
    return math.tau * residues.to(dtype=dtype) / ROOT257_MODULUS


def root257_projective_ray_phases(
    *,
    include_null: bool,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> Tensor:
    """Traverse the 257 C257 rays exactly once around the projective circle.

    Doubling these half-angle coordinates recovers the ordinary C257 character.
    Their oriented C514 lift is only the canonical two-cover: its sign is gauge,
    while the represented quotient remains the prime-order C257 domain.
    """

    if not dtype.is_floating_point:
        raise TypeError("projective ray phases require a floating dtype")
    first_element = 0 if include_null else 1
    elements = torch.arange(
        first_element, ROOT257_MODULUS, dtype=dtype, device=device
    )
    return math.pi * elements / ROOT257_MODULUS


def root257_restricted_projective_character_phases(
    *,
    include_null: bool,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> Tensor:
    """Return the 128 nontrivial half-spectrum C257 characters in [0, pi).

    Rows are C257 elements and columns are frequencies 1..128.  Doubling these
    projective phases recovers the corresponding ordinary complex characters.
    """

    if not dtype.is_floating_point:
        raise TypeError("projective character phases require a floating dtype")
    first_element = 0 if include_null else 1
    elements = torch.arange(
        first_element, ROOT257_MODULUS, dtype=torch.int64, device=device
    )[:, None]
    frequencies = torch.arange(
        1,
        ROOT257_POSITIVE_FREQUENCIES + 1,
        dtype=torch.int64,
        device=device,
    )[None, :]
    residues = torch.remainder(elements * frequencies, ROOT257_MODULUS)
    return math.pi * residues.to(dtype=dtype) / ROOT257_MODULUS


def root257_full_circle_labels_in_projective_order(
    *, device: torch.device | str | None = None
) -> Tensor:
    """Order old full-circle root labels by their projective ray angles.

    Projectivizing ``2*pi*r/257`` sends ``r`` to ray index ``2*r``.  Multiplying
    angular indices by the inverse of two therefore exposes the alternating
    near-antipodal perfect shuffle ``0,129,1,130,...,128``.
    """

    ray_indices = torch.arange(ROOT257_MODULUS, dtype=torch.int64, device=device)
    return torch.remainder(ROOT257_INVERSE_OF_TWO * ray_indices, ROOT257_MODULUS)


def root257_projective_addition_lift(
    left: Tensor, right: Tensor
) -> tuple[Tensor, Tensor]:
    """Add C257 ray labels and return residue plus oriented-lift carry sign.

    The sign is the C2 gauge of the C514 coordinate cover, not an additional
    semantic factor.  Inputs may broadcast and must contain integer residues in
    ``0..256``.  The returned tensors use int64, with signs in ``{-1, +1}``.
    """

    for name, value in (("left", left), ("right", right)):
        if value.dtype == torch.bool or value.is_floating_point() or value.is_complex():
            raise TypeError(f"{name} projective root labels must be integers")
        if not bool(((value >= 0) & (value < ROOT257_MODULUS)).all()):
            raise ValueError(f"{name} projective root labels must lie in 0..256")
    left_broadcast, right_broadcast = cast(
        tuple[Tensor, Tensor],
        torch.broadcast_tensors(left.to(torch.int64), right.to(torch.int64)),
    )
    total = left_broadcast + right_broadcast
    carry = torch.div(total, ROOT257_MODULUS, rounding_mode="floor")
    residue = torch.remainder(total, ROOT257_MODULUS)
    orientation = 1 - 2 * carry
    return residue, orientation


def root257_real_fourier_frame(
    *,
    include_null: bool,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> Tensor:
    """Return the orthogonal real frame from DC plus 128 complex bins.

    The sqrt(2) factor is the realification isometry.  With the null/group
    identity included, the returned 257 by 257 matrix satisfies
    ``frame @ frame.T == 257 I`` up to floating-point roundoff.
    """

    phases = root257_positive_character_phases(
        include_null=include_null, dtype=dtype, device=device
    )
    dc = torch.ones((phases.shape[0], 1), dtype=dtype, device=device)
    scale = math.sqrt(2.0)
    return torch.cat((dc, scale * torch.cos(phases), scale * torch.sin(phases)), -1)


def homogeneous_observations(amplitude: Tensor, phase: Tensor) -> Tensor:
    """Map an oriented-line chart to its gauge-invariant R2 lift value."""

    _real_same_shape("homogeneous observations", (amplitude, phase))
    return torch.stack(
        (amplitude * torch.cos(phase), amplitude * torch.sin(phase)), dim=-1
    )


def projective_doubled_observations(amplitude: Tensor, phase: Tensor) -> Tensor:
    """Observe a half-circle phase without choosing an oriented lift.

    This is invariant under ``phase -> phase + pi`` with amplitude unchanged and
    is the observation map for the half-restricted C257 language candidate.
    """

    _real_same_shape("projective doubled observations", (amplitude, phase))
    doubled = 2.0 * phase
    return torch.stack(
        (amplitude * torch.cos(doubled), amplitude * torch.sin(doubled)), dim=-1
    )


def retract_projective_phase(phase: Tensor) -> Tensor:
    """Retract a real projective phase to its [0, pi) fundamental domain."""

    if torch.is_complex(phase):
        raise TypeError("projective phase retraction requires a real tensor")
    if not phase.is_floating_point():
        raise TypeError("projective phase retraction requires a floating tensor")
    retracted = torch.remainder(phase, math.pi)
    seam_tolerance = 8.0 * torch.finfo(phase.dtype).eps * math.pi
    return torch.where(
        math.pi - retracted <= seam_tolerance,
        torch.zeros_like(retracted),
        retracted,
    )


def retract_homogeneous_projective(
    amplitude: Tensor, phase: Tensor
) -> tuple[Tensor, Tensor]:
    """Retract phase to [-pi/2, pi/2) while preserving its represented value."""

    _real_same_shape("homogeneous projective retraction", (amplitude, phase))
    half_turn = math.pi
    half_chart = math.pi / 2.0
    retracted_phase = torch.remainder(phase + half_chart, half_turn) - half_chart
    chart_turns = torch.round((phase - retracted_phase) / half_turn).to(torch.int64)
    sign = torch.where(
        chart_turns.remainder(2) == 0,
        torch.ones_like(amplitude),
        -torch.ones_like(amplitude),
    )
    return amplitude * sign, retracted_phase


def radial_group_l1(paired_real: Tensor) -> Tensor:
    """Phase-symmetric L1: L1 across bins and L2 within each real pair."""

    if torch.is_complex(paired_real):
        raise TypeError("radial group L1 requires paired real coordinates")
    if paired_real.ndim < 1 or paired_real.shape[-1] != 2:
        raise ValueError("radial group L1 requires a final real-pair axis")
    radius = cast(Tensor, torch.linalg.vector_norm(paired_real, dim=-1))
    return radius.sum()


def radial_group_soft_threshold(paired_real: Tensor, *, threshold: float) -> Tensor:
    """Proximal operator for phase-symmetric radial group L1."""

    if threshold < 0.0 or not math.isfinite(threshold):
        raise ValueError("radial L1 threshold must be finite and nonnegative")
    if torch.is_complex(paired_real):
        raise TypeError("radial threshold requires paired real coordinates")
    if paired_real.ndim < 1 or paired_real.shape[-1] != 2:
        raise ValueError("radial threshold requires a final real-pair axis")
    radius = cast(Tensor, torch.linalg.vector_norm(paired_real, dim=-1))
    denominator = radius.clamp_min(torch.finfo(radius.dtype).tiny)
    scale = (radius - threshold).clamp_min(0.0) / denominator
    return paired_real * scale[..., None]


def projective_homogeneous_cone_proposal(
    amplitude: Tensor,
    phase: Tensor,
    *,
    amplitude_adam_step: Tensor,
    phase_adam_step: Tensor,
    radial_multiplier: Tensor,
    angular_offset: Tensor,
    angular_aperture: float,
    radial_floor: float,
    fallback_axis: Tensor,
    l1_threshold: float,
) -> tuple[Tensor, Tensor]:
    """Sample an update cone around Adam, then apply proximal radial L1.

    The ordinary Adam-plus-L1 candidate is obtained with radial multiplier one,
    angular offset zero, and radial floor zero.  A nonzero floor permits a cone
    proposal at the Adam-displacement apex; its axis must be supplied explicitly
    (normally from optimizer momentum) rather than invented here.
    """

    _real_same_shape(
        "projective homogeneous cone proposal",
        (
            amplitude,
            phase,
            amplitude_adam_step,
            phase_adam_step,
            radial_multiplier,
            angular_offset,
            fallback_axis,
        ),
    )
    if l1_threshold < 0.0 or not math.isfinite(l1_threshold):
        raise ValueError("L1 threshold must be finite and nonnegative")
    if radial_floor < 0.0 or not math.isfinite(radial_floor):
        raise ValueError("cone radial floor must be finite and nonnegative")
    if (
        angular_aperture <= 0.0
        or angular_aperture > math.pi
        or not math.isfinite(angular_aperture)
    ):
        raise ValueError("cone angular aperture must lie in (0, pi]")
    if not bool(torch.isfinite(radial_multiplier).all()) or bool(
        (radial_multiplier < 0.0).any()
    ):
        raise ValueError("cone radial multipliers must be finite and nonnegative")
    if not bool(torch.isfinite(angular_offset).all()):
        raise ValueError("cone angular offsets must be finite")
    wrapped_offset = (
        torch.remainder(angular_offset + math.pi, math.tau) - math.pi
    )
    if bool((wrapped_offset.abs() > angular_aperture + 1.0e-12).any()):
        raise ValueError("cone angular offset exceeds its declared aperture")

    current = homogeneous_observations(amplitude, phase)
    adam = homogeneous_observations(
        amplitude + amplitude_adam_step, phase + phase_adam_step
    )
    displacement = adam - current
    adam_radius = cast(Tensor, torch.linalg.vector_norm(displacement, dim=-1))
    adam_axis = torch.atan2(displacement[..., 1], displacement[..., 0])
    axis = torch.where(adam_radius > 0.0, adam_axis, fallback_axis)
    sampled_radius = adam_radius.clamp_min(radial_floor) * radial_multiplier
    sampled_axis = axis + wrapped_offset
    sampled_displacement = sampled_radius[..., None] * torch.stack(
        (torch.cos(sampled_axis), torch.sin(sampled_axis)), dim=-1
    )
    proposed = radial_group_soft_threshold(
        current + sampled_displacement, threshold=l1_threshold
    )
    proposed_radius = cast(Tensor, torch.linalg.vector_norm(proposed, dim=-1))
    proposed_phase = torch.atan2(proposed[..., 1], proposed[..., 0])
    return retract_homogeneous_projective(proposed_radius, proposed_phase)
