"""Training-contract tests for the half-prime C257 candidate.

Author: Carter Schonwald
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn

from phase_the_first.projective_fourier_language_model import (
    ProjectiveFourierConfig,
    ProjectiveFourierLanguageModel,
)
from phase_the_first.projective_fourier_training import (
    ProjectiveFourierTrainingConfig,
    ProjectiveFourierTrainingObjective,
    checkpoint_config_record,
    model_config_record,
    optimizer_group_record,
    projective_optimizer_parameter_groups,
    save_checkpoint,
    source_hash_manifest,
    validate_training_config,
)


def _small_model(
    *, two_back_skip: bool = False, block_attn_res: bool = False
) -> ProjectiveFourierLanguageModel:
    return ProjectiveFourierLanguageModel(
        ProjectiveFourierConfig(
            attention_bins=4,
            attention_heads=2,
            hidden_bins=3,
            layers=2,
            two_back_skip=two_back_skip,
            block_attn_res=block_attn_res,
        )
    )


def test_default_screen_is_fp32_and_exact_twenty_million_tier() -> None:
    config = ProjectiveFourierTrainingConfig()
    model = ProjectiveFourierLanguageModel(config.model_config())

    assert config.dtype == "float32"
    assert config.radial_l1_coefficient > 0.0
    assert config.depth_query_l1_coefficient > 0.0
    assert sum(parameter.numel() for parameter in model.parameters()) == 20_026_903


def test_two_back_arm_changes_only_two_trainable_parameters() -> None:
    base = ProjectiveFourierTrainingConfig().model_config()
    arm = ProjectiveFourierTrainingConfig(two_back_skip=True).model_config()

    base_parameters = sum(
        parameter.numel()
        for parameter in ProjectiveFourierLanguageModel(base).parameters()
    )
    arm_parameters = sum(
        parameter.numel()
        for parameter in ProjectiveFourierLanguageModel(arm).parameters()
    )
    assert arm_parameters - base_parameters == 2


def test_block_attn_res_arm_adds_only_declared_depth_mixers() -> None:
    base = ProjectiveFourierTrainingConfig().model_config()
    arm = ProjectiveFourierTrainingConfig(block_attn_res=True).model_config()

    base_parameters = sum(
        parameter.numel()
        for parameter in ProjectiveFourierLanguageModel(base).parameters()
    )
    arm_parameters = sum(
        parameter.numel()
        for parameter in ProjectiveFourierLanguageModel(arm).parameters()
    )
    assert arm_parameters - base_parameters == 13_510


def test_objective_is_cross_entropy_plus_explicit_radial_pressure() -> None:
    torch.manual_seed(19)
    coefficient = 7.5e-4
    model = _small_model()
    objective = ProjectiveFourierTrainingObjective(model, coefficient, 1.0e-5)
    tokens = torch.tensor([[0, 1, 2], [253, 254, 255]], dtype=torch.int64)
    targets = torch.tensor([[1, 2, 3], [254, 255, 0]], dtype=torch.int64)

    measured = objective(tokens, targets)
    prediction = model.forward_bytes(tokens)
    expected_cross_entropy = F.cross_entropy(
        prediction.byte.values.flatten(0, 1), targets.flatten()
    )

    torch.testing.assert_close(
        measured.cross_entropy, expected_cross_entropy, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        measured.loss,
        expected_cross_entropy + coefficient * prediction.radial_group_l1,
        rtol=0.0,
        atol=0.0,
    )


def test_block_attn_res_objective_includes_real_query_l1_pressure() -> None:
    torch.manual_seed(31)
    radial_coefficient = 7.5e-4
    query_coefficient = 2.5e-3
    model = _small_model(block_attn_res=True)
    assert model.block_attn_res is not None
    with torch.no_grad():
        model.block_attn_res.final_mixer.query.fill_(0.25)
    objective = ProjectiveFourierTrainingObjective(
        model, radial_coefficient, query_coefficient
    )
    tokens = torch.tensor([[0, 1, 2]], dtype=torch.int64)
    targets = torch.tensor([[1, 2, 3]], dtype=torch.int64)

    measured = objective(tokens, targets)
    expected = (
        measured.cross_entropy
        + radial_coefficient * measured.radial_group_l1
        + query_coefficient * measured.depth_query_l1
    )

    assert float(measured.depth_query_l1.detach()) > 0.0
    torch.testing.assert_close(measured.loss, expected, rtol=0.0, atol=0.0)


def test_optimizer_groups_cover_every_parameter_once() -> None:
    model = _small_model(two_back_skip=True)
    groups = projective_optimizer_parameter_groups(model, 0.1)
    members = [
        parameter
        for group in groups
        for parameter in cast(list[nn.Parameter], group["params"])
    ]

    assert len(members) == len(list(model.parameters()))
    assert len({id(parameter) for parameter in members}) == len(members)
    assert {id(parameter) for parameter in members} == {
        id(parameter) for parameter in model.parameters()
    }
    assert cast(float, groups[0]["weight_decay"]) == 0.1
    assert cast(float, groups[1]["weight_decay"]) == 0.0
    assert model.two_back_skip is not None
    assert any(
        parameter is model.two_back_skip.back_logits
        for parameter in cast(list[nn.Parameter], groups[1]["params"])
    )


def test_optimizer_group_record_accounts_for_exact_parameter_count() -> None:
    model = _small_model(two_back_skip=True)
    record = optimizer_group_record(model, 0.1)
    assert sum(cast(int, group["parameters"]) for group in record) == sum(
        parameter.numel() for parameter in model.parameters()
    )


def test_checkpoint_configuration_uses_only_safe_primitive_globals() -> None:
    config = ProjectiveFourierTrainingConfig(steps=1, two_back_skip=True)
    record = checkpoint_config_record(config)
    model_record = model_config_record(config.model_config())

    with tempfile.TemporaryDirectory() as temporary:
        checkpoint = Path(temporary) / "checkpoint.pt"
        torch.save(
            {"config": record, "model_config": model_record, "step": 1}, checkpoint
        )
        assert torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint) == []
        payload = torch.load(checkpoint, weights_only=True)

    assert payload["config"]["dtype"] == "float32"
    assert payload["config"]["two_back_skip"] is True
    assert payload["config"]["block_attn_res"] is False
    assert payload["model_config"]["real_dimensions"] == 257


def test_checkpoint_preserves_exact_update_cone_rng_state() -> None:
    model = _small_model()
    optimizer = torch.optim.AdamW(projective_optimizer_parameter_groups(model, 0.1))
    config = ProjectiveFourierTrainingConfig(
        steps=1,
        update_cone_interval=10,
        update_cone_distribution="centered_binomial",
    )
    cone_state = {
        "probe_generator": torch.Generator().manual_seed(41).get_state(),
        "proposal_generator": torch.Generator().manual_seed(43).get_state(),
    }

    with tempfile.TemporaryDirectory() as temporary:
        checkpoint = Path(temporary) / "checkpoint.pt"
        save_checkpoint(
            checkpoint,
            model,
            optimizer,
            {"generator": torch.Generator().get_state()},
            1,
            config,
            {"test": "update-cone-state"},
            cone_state,
        )
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)

    restored = cast(dict[str, torch.Tensor], payload["update_cone"])
    assert set(restored) == set(cone_state)
    for key, expected in cone_state.items():
        torch.testing.assert_close(restored[key], expected, rtol=0.0, atol=0.0)


def test_checkpoint_reconstitutes_bit_identical_model_output() -> None:
    torch.manual_seed(29)
    model = _small_model(two_back_skip=True).eval()
    optimizer = torch.optim.AdamW(projective_optimizer_parameter_groups(model, 0.1))
    tokens = torch.tensor([[0, 17, 255]], dtype=torch.int64)
    expected = model.forward_bytes(tokens)
    config = ProjectiveFourierTrainingConfig(steps=1, two_back_skip=True)

    with tempfile.TemporaryDirectory() as temporary:
        checkpoint = Path(temporary) / "checkpoint.pt"
        save_checkpoint(
            checkpoint,
            model,
            optimizer,
            {"generator": torch.Generator().get_state()},
            1,
            config,
            {"test": "restricted-loader-reconstitution"},
        )
        assert torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint) == []
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)

    assert payload["update_cone"] == {}

    restored_config = ProjectiveFourierConfig(**payload["model_config"])
    restored = ProjectiveFourierLanguageModel(restored_config).eval()
    restored.load_state_dict(payload["model"], strict=True)
    actual = restored.forward_bytes(tokens)
    torch.testing.assert_close(
        actual.byte.values, expected.byte.values, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        actual.radial_group_l1, expected.radial_group_l1, rtol=0.0, atol=0.0
    )


def test_block_attn_res_checkpoint_reconstitutes_bit_identical_output() -> None:
    torch.manual_seed(37)
    model = _small_model(block_attn_res=True).eval()
    optimizer = torch.optim.AdamW(projective_optimizer_parameter_groups(model, 0.1))
    tokens = torch.tensor([[0, 17, 255]], dtype=torch.int64)
    expected = model.forward_bytes(tokens)
    config = ProjectiveFourierTrainingConfig(steps=1, block_attn_res=True)

    with tempfile.TemporaryDirectory() as temporary:
        checkpoint = Path(temporary) / "checkpoint.pt"
        save_checkpoint(
            checkpoint,
            model,
            optimizer,
            {"generator": torch.Generator().get_state()},
            1,
            config,
            {"test": "block-attn-res-reconstitution"},
        )
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)

    restored = ProjectiveFourierLanguageModel(
        ProjectiveFourierConfig(**payload["model_config"])
    ).eval()
    restored.load_state_dict(payload["model"], strict=True)
    actual = restored.forward_bytes(tokens)
    torch.testing.assert_close(
        actual.byte.values, expected.byte.values, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        actual.depth_query_l1, expected.depth_query_l1, rtol=0.0, atol=0.0
    )


def test_invalid_regularization_and_position_domain_fail_closed() -> None:
    for coefficient in (-1.0, math.inf, math.nan):
        config = ProjectiveFourierTrainingConfig(radial_l1_coefficient=coefficient)
        try:
            validate_training_config(config)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid radial L1 coefficient was admitted")

    try:
        validate_training_config(ProjectiveFourierTrainingConfig(sequence_length=258))
    except ValueError:
        pass
    else:
        raise AssertionError("sequence outside the C257 position domain was admitted")


def test_update_cone_is_an_explicit_separate_training_arm() -> None:
    enabled = ProjectiveFourierTrainingConfig(
        update_cone_interval=10,
        update_cone_distribution="clipped_gaussian",
    )
    validate_training_config(enabled)

    invalid = (
        ProjectiveFourierTrainingConfig(
            update_cone_interval=10,
            update_cone_distribution="none",
        ),
        ProjectiveFourierTrainingConfig(
            update_cone_interval=0,
            update_cone_distribution="centered_binomial",
        ),
        ProjectiveFourierTrainingConfig(
            update_cone_interval=10,
            update_cone_distribution="clipped_gaussian",
            update_cone_radial_sigma=0.0,
            update_cone_angular_sigma=0.0,
        ),
    )
    for config in invalid:
        try:
            validate_training_config(config)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid update-cone arm was admitted")


def test_source_manifest_hashes_the_reconstitution_closure() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = source_hash_manifest(root)

    assert "src/phase_the_first/projective_fourier_language_model.py" in manifest
    assert "src/phase_the_first/projective_fourier_training.py" in manifest
    assert "src/phase_the_first/perturbation.py" in manifest
    assert all(len(digest) == 64 for digest in manifest.values())
