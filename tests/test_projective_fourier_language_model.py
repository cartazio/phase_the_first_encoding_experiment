"""Structural proofs for the 20M half-prime C257 language candidate.

Author: Carter Schonwald
"""

from __future__ import annotations

import math
from typing import cast

import pytest
import torch
from torch.nn import functional as F

from phase_the_first.geometry import Phase
from phase_the_first.projective_fourier_language_model import (
    DEFAULT_PROJECTIVE_FOURIER_CONFIG,
    PROJECTIVE_FOURIER_REAL_DIMENSIONS,
    ProjectiveBlockAttnRes,
    ProjectiveFourierConfig,
    ProjectiveFourierLanguageModel,
    TwoBackConvexSkip,
    root257_half_spectrum_projective_codebook,
    root257_position_rotors,
)
from phase_the_first.semantic_coordinates import (
    ClassRunKindPhase,
    ContextPositionPhase,
    LayerSequencePosition,
    SentenceInParagraphPhase,
    TokenInputFacts,
    WordInSentencePhase,
)


def _small_config() -> ProjectiveFourierConfig:
    return ProjectiveFourierConfig(
        attention_bins=129,
        attention_heads=3,
        hidden_bins=43,
        layers=1,
    )


def _facts(tokens: torch.Tensor) -> TokenInputFacts:
    shape = (*tokens.shape, 1)
    zero = Phase(torch.zeros(shape, dtype=torch.float32))
    return TokenInputFacts(
        WordInSentencePhase(zero),
        SentenceInParagraphPhase(zero),
        ClassRunKindPhase(zero),
    )


def _position(tokens: torch.Tensor) -> LayerSequencePosition:
    shape = (*tokens.shape, 1)
    return LayerSequencePosition(
        ContextPositionPhase(Phase(torch.zeros(shape, dtype=torch.float32)))
    )


def test_codebook_is_the_exact_real_c257_frame_without_null() -> None:
    codebook = root257_half_spectrum_projective_codebook(
        include_null=False, dtype=torch.float64
    )
    assert codebook.shape == (256, PROJECTIVE_FOURIER_REAL_DIMENSIONS)
    gram = codebook @ codebook.T
    torch.testing.assert_close(
        gram, 257.0 * torch.eye(256, dtype=torch.float64), rtol=0.0, atol=2.0e-10
    )


def test_default_candidate_has_the_declared_twenty_million_parameter_budget() -> None:
    model = ProjectiveFourierLanguageModel(DEFAULT_PROJECTIVE_FOURIER_CONFIG)
    assert sum(parameter.numel() for parameter in model.parameters()) == 20_026_903
    assert tuple(model.token_codebook.shape) == (256, 257)
    assert not any(isinstance(module, torch.nn.Embedding) for module in model.modules())


def test_dc_is_one_real_coordinate_and_an_exact_final_residual_sink() -> None:
    torch.manual_seed(11)
    model = ProjectiveFourierLanguageModel(_small_config()).eval()
    state = torch.randn(2, 3, 257)
    changed = state.clone()
    changed[..., 0] = 1.0e6

    logits, _ = model.output(model.final_norm(state))
    changed_logits, _ = model.output(model.final_norm(changed))
    torch.testing.assert_close(logits.values, changed_logits.values, rtol=0.0, atol=0.0)


def test_two_weights_and_their_remainder_form_the_three_path_simplex() -> None:
    skip = TwoBackConvexSkip(initial_mass=0.2)
    current = torch.randn(2, 3, 257)
    one_back = torch.randn(2, 3, 257)
    two_back = torch.randn(2, 3, 257)
    mixed = skip(current, one_back, two_back)
    weights = skip.weights().detach()

    torch.testing.assert_close(
        mixed,
        weights[0] * current + weights[1] * one_back + weights[2] * two_back,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        weights,
        torch.tensor([0.8, 0.1, 0.1]),
        rtol=0.0,
        atol=2.0e-8,
    )
    mixed_norm = cast(torch.Tensor, torch.linalg.vector_norm(mixed, dim=-1))
    convex_bound = cast(
        torch.Tensor,
        weights[0] * torch.linalg.vector_norm(current, dim=-1)
        + weights[1] * torch.linalg.vector_norm(one_back, dim=-1)
        + weights[2] * torch.linalg.vector_norm(two_back, dim=-1),
    )
    assert bool((mixed_norm <= convex_bound + 2.0e-6).all())


def test_two_back_arm_costs_exactly_two_independent_parameters() -> None:
    base = ProjectiveFourierLanguageModel(_small_config())
    skipped = ProjectiveFourierLanguageModel(
        ProjectiveFourierConfig(
            attention_bins=129,
            attention_heads=3,
            hidden_bins=43,
            layers=1,
            two_back_skip=True,
        )
    )
    base_count = sum(parameter.numel() for parameter in base.parameters())
    skipped_count = sum(parameter.numel() for parameter in skipped.parameters())
    assert skipped_count == base_count + 2


def test_block_attn_res_zero_query_uniformly_mixes_available_sources() -> None:
    torch.manual_seed(13)
    mixer = ProjectiveBlockAttnRes()
    embedding = torch.randn(2, 3, 257)
    completed = torch.randn(2, 3, 257)
    partial = torch.randn(2, 3, 257)

    at_block_start, start_weights = mixer((embedding, completed), None)
    within_block, partial_weights = mixer((embedding, completed), partial)

    torch.testing.assert_close(
        start_weights,
        torch.full_like(start_weights, 0.5),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        at_block_start,
        torch.stack((embedding, completed)).mean(dim=0),
        rtol=0.0,
        atol=1.0e-7,
    )
    torch.testing.assert_close(
        partial_weights,
        torch.full_like(partial_weights, 1.0 / 3.0),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        within_block,
        torch.stack((embedding, completed, partial)).mean(dim=0),
        rtol=0.0,
        atol=2.0e-7,
    )
    assert float(mixer.query_l1().detach()) == 0.0


def test_block_attn_res_has_one_mixer_per_sublayer_plus_final_output() -> None:
    config = ProjectiveFourierConfig(block_attn_res=True, attn_res_block_size=4)
    model = ProjectiveFourierLanguageModel(config)

    assert model.block_attn_res is not None
    assert len(model.block_attn_res.sublayer_mixers) == 34
    assert model.block_attn_res.completed_block_count == 9
    assert sum(parameter.numel() for parameter in model.parameters()) == 20_040_413
    assert all(
        bool((mixer.query == 0.0).all())
        for mixer in (
            *(
                cast(ProjectiveBlockAttnRes, module)
                for module in model.block_attn_res.sublayer_mixers
            ),
            model.block_attn_res.final_mixer,
        )
    )


def test_static_two_back_and_block_attn_res_are_distinct_arms() -> None:
    with pytest.raises(ValueError, match="distinct experimental arms"):
        ProjectiveFourierConfig(two_back_skip=True, block_attn_res=True)


def test_position_rotors_are_exact_c257_characters() -> None:
    rotors = root257_position_rotors(
        257, 132, dtype=torch.float64, device=torch.device("cpu")
    )
    assert rotors.shape == (257, 132, 2)
    torch.testing.assert_close(
        torch.linalg.vector_norm(rotors, dim=-1),
        torch.ones(257, 132, dtype=torch.float64),
        rtol=0.0,
        atol=2.0e-16,
    )
    first = torch.complex(rotors[:, 0, 0], rotors[:, 0, 1])
    torch.testing.assert_close(
        first,
        torch.exp(1j * math.tau * torch.arange(257, dtype=torch.float64) / 257.0),
        rtol=0.0,
        atol=2.0e-15,
    )


def test_small_model_is_causal_finite_and_exposes_radial_l1() -> None:
    torch.manual_seed(17)
    model = ProjectiveFourierLanguageModel(_small_config()).eval()
    left = torch.tensor([[1, 2, 3, 4]], dtype=torch.int64)
    right = torch.tensor([[1, 2, 7, 9]], dtype=torch.int64)

    left_prediction = model(left, _facts(left), _position(left))
    right_prediction = model(right, _facts(right), _position(right))

    assert left_prediction.byte.values.shape == (1, 4, 256)
    assert bool(torch.isfinite(left_prediction.byte.values).all())
    assert bool(torch.isfinite(left_prediction.radial_group_l1))
    assert float(left_prediction.radial_group_l1.detach()) > 0.0
    torch.testing.assert_close(
        left_prediction.byte.values[:, :2],
        right_prediction.byte.values[:, :2],
        rtol=0.0,
        atol=0.0,
    )


def test_byte_only_entry_point_is_identical_to_common_signature() -> None:
    torch.manual_seed(11)
    model = ProjectiveFourierLanguageModel(_small_config()).eval()
    tokens = torch.tensor([[3, 17, 255]], dtype=torch.int64)
    facts, position = _facts(tokens), _position(tokens)

    common = model(tokens, facts, position)
    strict = model.forward_bytes(tokens)

    torch.testing.assert_close(
        common.byte.values, strict.byte.values, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        common.radial_group_l1, strict.radial_group_l1, rtol=0.0, atol=0.0
    )


def test_cross_entropy_plus_radial_l1_has_finite_gradients() -> None:
    torch.manual_seed(23)
    model = ProjectiveFourierLanguageModel(_small_config())
    tokens = torch.tensor([[0, 1, 2], [253, 254, 255]], dtype=torch.int64)
    targets = torch.tensor([[1, 2, 3], [254, 255, 0]], dtype=torch.int64)
    prediction = model(tokens, _facts(tokens), _position(tokens))
    loss = (
        F.cross_entropy(prediction.byte.values.flatten(0, 1), targets.flatten())
        + 1.0e-4 * prediction.radial_group_l1
    )
    loss.backward()

    assert bool(torch.isfinite(loss))
    gradients = tuple(
        parameter.grad for parameter in model.parameters() if parameter.grad is not None
    )
    assert gradients
    assert all(bool(torch.isfinite(gradient).all()) for gradient in gradients)
