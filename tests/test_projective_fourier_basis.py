"""Exact exact checks for the 129-bin real C257 projective Fourier basis.

Author: Carter Schonwald
"""

from __future__ import annotations

import math

import torch

from phase_the_first.projective_fourier_basis import (
    ROOT257_INVERSE_OF_TWO,
    ROOT257_ORIENTED_DOUBLE_COVER_ORDER,
    homogeneous_observations,
    projective_doubled_observations,
    projective_homogeneous_cone_proposal,
    radial_group_l1,
    radial_group_soft_threshold,
    retract_homogeneous_projective,
    retract_projective_phase,
    root257_full_circle_labels_in_projective_order,
    root257_positive_character_phases,
    root257_projective_addition_lift,
    root257_projective_ray_phases,
    root257_real_fourier_frame,
    root257_restricted_projective_character_phases,
)


def test_129_bins_form_the_complete_real_c257_fourier_frame() -> None:
    phases = root257_positive_character_phases(include_null=True)
    frame = root257_real_fourier_frame(include_null=True)

    assert phases.shape == (257, 128)
    assert frame.shape == (257, 257)
    gram = frame @ frame.T
    torch.testing.assert_close(
        gram,
        257.0 * torch.eye(257, dtype=frame.dtype),
        rtol=0.0,
        atol=2.0e-10,
    )


def test_half_restricted_projective_characters_are_the_real_fourier_frame() -> None:
    phases = root257_restricted_projective_character_phases(include_null=True)
    amplitudes = torch.full_like(phases, math.sqrt(2.0))
    observed = projective_doubled_observations(amplitudes, phases)
    frame = root257_real_fourier_frame(include_null=True)

    assert phases.shape == (257, 128)
    assert bool((phases >= 0.0).all())
    assert bool((phases < math.pi).all())
    torch.testing.assert_close(
        observed[..., 0], frame[:, 1:129], rtol=0.0, atol=2.0e-14
    )
    torch.testing.assert_close(
        observed[..., 1], frame[:, 129:], rtol=0.0, atol=2.0e-14
    )


def test_doubled_observation_is_projective_without_an_oriented_lift() -> None:
    amplitude = torch.tensor([0.0, 0.25, -2.0, 3.5], dtype=torch.float64)
    phase = torch.tensor([-7.0, -0.2, 1.1, 19.0], dtype=torch.float64)
    retracted = retract_projective_phase(phase)

    assert bool((retracted >= 0.0).all())
    assert bool((retracted < math.pi).all())
    torch.testing.assert_close(
        projective_doubled_observations(amplitude, phase + math.pi),
        projective_doubled_observations(amplitude, phase),
        rtol=0.0,
        atol=7.0e-15,
    )
    torch.testing.assert_close(
        projective_doubled_observations(amplitude, retracted),
        projective_doubled_observations(amplitude, phase),
        rtol=0.0,
        atol=7.0e-15,
    )


def test_projective_half_prime_preserves_c257_addition_after_doubling() -> None:
    phases = root257_projective_ray_phases(include_null=True)
    left = torch.arange(257, dtype=torch.int64)[:, None]
    right = torch.arange(257, dtype=torch.int64)[None, :]
    residue, _ = root257_projective_addition_lift(left, right)

    summed_phase = retract_projective_phase(phases[:, None] + phases[None, :])
    torch.testing.assert_close(summed_phase, phases[residue], rtol=0.0, atol=2.0e-15)
    torch.testing.assert_close(
        torch.exp(2j * phases[:, None]) * torch.exp(2j * phases[None, :]),
        torch.exp(2j * phases[residue]),
        rtol=0.0,
        atol=7.0e-15,
    )


def test_positive_frequency_bins_reconstruct_the_negative_characters() -> None:
    phases = root257_positive_character_phases(include_null=True)
    positive = torch.polar(torch.ones_like(phases), phases)
    elements = torch.arange(257, dtype=torch.float64)[:, None]
    negative_frequencies = torch.arange(129, 257, dtype=torch.float64)[None, :]
    expected_negative = torch.exp(
        1j * math.tau * elements * negative_frequencies / 257.0
    )

    torch.testing.assert_close(
        positive.flip(-1).conj(), expected_negative, rtol=0.0, atol=2.0e-12
    )


def test_projective_half_angles_quotient_c514_to_the_c257_character() -> None:
    phases = root257_projective_ray_phases(include_null=True)
    elements = torch.arange(257, dtype=torch.float64)

    torch.testing.assert_close(
        torch.exp(2j * phases),
        torch.exp(1j * math.tau * elements / 257.0),
        rtol=0.0,
        atol=7.0e-15,
    )
    generator = phases[1]
    torch.testing.assert_close(
        torch.exp(1j * 257.0 * generator),
        torch.tensor(-1.0 + 0.0j, dtype=torch.complex128),
        rtol=0.0,
        atol=2.0e-15,
    )
    torch.testing.assert_close(
        torch.exp(1j * ROOT257_ORIENTED_DOUBLE_COVER_ORDER * generator),
        torch.tensor(1.0 + 0.0j, dtype=torch.complex128),
        rtol=0.0,
        atol=2.0e-15,
    )


def test_projectivized_full_circle_is_the_alternating_inverse_two_shuffle() -> None:
    order = root257_full_circle_labels_in_projective_order()
    expected = torch.empty(257, dtype=torch.int64)
    expected[0::2] = torch.arange(129, dtype=torch.int64)
    expected[1::2] = torch.arange(129, 257, dtype=torch.int64)

    assert ROOT257_INVERSE_OF_TWO == 129
    assert (2 * ROOT257_INVERSE_OF_TWO) % 257 == 1
    torch.testing.assert_close(order, expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        torch.remainder(2 * order, 257),
        torch.arange(257, dtype=torch.int64),
        rtol=0.0,
        atol=0.0,
    )
    high_lift = order >= 129
    assert bool(torch.equal(high_lift[:-1], torch.arange(256).remainder(2) == 1))
    closed = torch.cat((high_lift, high_lift[:1]))
    assert int((closed[1:] == closed[:-1]).sum()) == 1


def test_projective_c257_addition_has_only_the_oriented_lift_carry() -> None:
    left = torch.arange(257, dtype=torch.int64)[:, None]
    right = torch.arange(257, dtype=torch.int64)[None, :]
    residue, orientation = root257_projective_addition_lift(left, right)
    phases = root257_projective_ray_phases(include_null=True)

    lifted_product = torch.exp(1j * (phases[:, None] + phases[None, :]))
    lifted_result = orientation * torch.exp(1j * phases[residue])
    torch.testing.assert_close(
        lifted_product, lifted_result, rtol=0.0, atol=2.0e-15
    )


def test_homogeneous_retraction_preserves_value_and_l1_across_gauge_flips() -> None:
    amplitude = torch.tensor([2.0, -3.0, 0.0, 1.25], dtype=torch.float64)
    phase = torch.tensor(
        [0.2, math.pi + 0.3, -7.0 * math.pi / 2.0, 19.0],
        dtype=torch.float64,
    )
    original = homogeneous_observations(amplitude, phase)

    retracted_amplitude, retracted_phase = retract_homogeneous_projective(
        amplitude, phase
    )
    reconstructed = homogeneous_observations(retracted_amplitude, retracted_phase)

    assert bool((retracted_phase >= -math.pi / 2.0).all())
    assert bool((retracted_phase < math.pi / 2.0).all())
    torch.testing.assert_close(reconstructed, original, rtol=0.0, atol=2.0e-14)
    torch.testing.assert_close(
        retracted_amplitude.abs().sum(), amplitude.abs().sum(), rtol=0.0, atol=0.0
    )


def test_homogeneous_observation_identifies_the_projective_gauge_flip() -> None:
    amplitude = torch.tensor([0.25, -2.0, 3.5], dtype=torch.float64)
    phase = torch.tensor([-1.1, 0.0, 2.7], dtype=torch.float64)

    torch.testing.assert_close(
        homogeneous_observations(-amplitude, phase + math.pi),
        homogeneous_observations(amplitude, phase),
        rtol=0.0,
        atol=2.0e-15,
    )


def test_radial_l1_is_rotation_invariant_and_thresholds_whole_bins() -> None:
    values = torch.tensor(
        [[3.0, 4.0], [0.3, 0.4], [0.0, 0.0]], dtype=torch.float64
    )
    angle = torch.tensor(0.731, dtype=torch.float64)
    rotation = torch.tensor(
        [
            [torch.cos(angle), -torch.sin(angle)],
            [torch.sin(angle), torch.cos(angle)],
        ]
    )
    rotated = values @ rotation.T

    torch.testing.assert_close(
        radial_group_l1(rotated), radial_group_l1(values), rtol=0.0, atol=2.0e-15
    )
    thresholded = radial_group_soft_threshold(values, threshold=1.0)
    torch.testing.assert_close(
        thresholded,
        torch.tensor([[2.4, 3.2], [0.0, 0.0], [0.0, 0.0]], dtype=torch.float64),
        rtol=0.0,
        atol=2.0e-15,
    )


def test_adam_axis_cone_proposal_is_compact_and_uses_proximal_l1() -> None:
    amplitude = torch.tensor([0.6, -0.1], dtype=torch.float64)
    phase = torch.tensor([1.4, -1.4], dtype=torch.float64)
    proposed_amplitude, proposed_phase = projective_homogeneous_cone_proposal(
        amplitude,
        phase,
        amplitude_adam_step=torch.tensor([0.1, 0.15], dtype=torch.float64),
        phase_adam_step=torch.tensor([50.2, -50.2], dtype=torch.float64),
        radial_multiplier=torch.ones(2, dtype=torch.float64),
        angular_offset=torch.zeros(2, dtype=torch.float64),
        angular_aperture=0.5,
        radial_floor=0.0,
        fallback_axis=phase,
        l1_threshold=0.2,
    )

    assert bool((proposed_phase >= -math.pi / 2.0).all())
    assert bool((proposed_phase < math.pi / 2.0).all())
    torch.testing.assert_close(
        proposed_amplitude.abs().sort().values,
        torch.tensor([0.0, 0.5], dtype=torch.float64),
        rtol=0.0,
        atol=2.0e-15,
    )


def test_zero_noise_proposal_is_the_projective_adam_step_not_a_kick() -> None:
    amplitude = torch.tensor([0.5], dtype=torch.float64)
    phase = torch.tensor([1.5], dtype=torch.float64)
    proposed_amplitude, proposed_phase = projective_homogeneous_cone_proposal(
        amplitude,
        phase,
        amplitude_adam_step=torch.tensor([0.25], dtype=torch.float64),
        phase_adam_step=torch.tensor([0.2], dtype=torch.float64),
        radial_multiplier=torch.ones(1, dtype=torch.float64),
        angular_offset=torch.zeros(1, dtype=torch.float64),
        angular_aperture=0.5,
        radial_floor=0.0,
        fallback_axis=phase,
        l1_threshold=0.1,
    )

    expected = homogeneous_observations(
        torch.tensor([0.65], dtype=torch.float64),
        torch.tensor([1.7], dtype=torch.float64),
    )
    torch.testing.assert_close(
        homogeneous_observations(proposed_amplitude, proposed_phase),
        expected,
        rtol=0.0,
        atol=2.0e-15,
    )


def test_cone_samples_radial_and_angular_alternatives_around_adam() -> None:
    amplitude = torch.tensor([1.0], dtype=torch.float64)
    phase = torch.tensor([0.0], dtype=torch.float64)
    proposed_amplitude, proposed_phase = projective_homogeneous_cone_proposal(
        amplitude,
        phase,
        amplitude_adam_step=torch.tensor([1.0], dtype=torch.float64),
        phase_adam_step=torch.zeros(1, dtype=torch.float64),
        radial_multiplier=torch.tensor([2.0], dtype=torch.float64),
        angular_offset=torch.tensor([math.pi / 3.0], dtype=torch.float64),
        angular_aperture=math.pi / 3.0,
        radial_floor=0.0,
        fallback_axis=phase,
        l1_threshold=0.5,
    )
    observations = homogeneous_observations(proposed_amplitude, proposed_phase)

    torch.testing.assert_close(
        torch.linalg.vector_norm(observations, dim=-1),
        torch.tensor([math.sqrt(7.0) - 0.5], dtype=torch.float64),
        rtol=0.0,
        atol=2.0e-15,
    )


def test_cone_apex_floor_can_birth_a_bin_without_inventing_a_fixed_direction() -> None:
    amplitude = torch.zeros(1, dtype=torch.float64)
    phase = torch.zeros(1, dtype=torch.float64)
    fallback_axis = torch.tensor([0.7], dtype=torch.float64)
    proposed_amplitude, proposed_phase = projective_homogeneous_cone_proposal(
        amplitude,
        phase,
        amplitude_adam_step=torch.zeros(1, dtype=torch.float64),
        phase_adam_step=torch.zeros(1, dtype=torch.float64),
        radial_multiplier=torch.ones(1, dtype=torch.float64),
        angular_offset=torch.zeros(1, dtype=torch.float64),
        angular_aperture=0.5,
        radial_floor=0.2,
        fallback_axis=fallback_axis,
        l1_threshold=0.1,
    )

    torch.testing.assert_close(
        homogeneous_observations(proposed_amplitude, proposed_phase),
        homogeneous_observations(
            torch.tensor([0.1], dtype=torch.float64), fallback_axis
        ),
        rtol=0.0,
        atol=2.0e-15,
    )
