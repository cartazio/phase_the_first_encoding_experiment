# pyright: strict

"""Tests for the matched log-scaled complex training instrument.

Author: Carter Schonwald
"""

from typing import cast

import torch
from torch import Tensor

from phase_the_first.log_scaled_complex_training import (
    LogComplexState,
    MatchedComplexModel,
    RunConfig,
    RunRoots,
    generated_recurrence_batches,
    sigmoid_log_scaled,
    train_arm,
)


def test_log_complex_add_matches_cartesian_and_represents_cancellation() -> None:
    first_value = torch.tensor([[3.0 + 4.0j, 1.0 - 2.0j]], dtype=torch.complex64)
    second_value = torch.tensor([[-1.0 + 2.0j, 2.0 + 0.5j]], dtype=torch.complex64)
    first = LogComplexState.factor(first_value)
    second = LogComplexState.factor(second_value)

    torch.testing.assert_close(
        first.add(second).materialize(), first_value + second_value
    )
    zero = first.add(LogComplexState.factor(-first_value))
    assert torch.isneginf(zero.log_scale).all()
    torch.testing.assert_close(zero.direction, torch.tensor([[1.0 + 0.0j, 0.0 + 0.0j]]))


def test_huge_log_scaled_add_and_sigmoid_remain_finite() -> None:
    first = LogComplexState(
        torch.tensor([[1.0 + 0.0j, 0.0 + 0.0j]]), torch.tensor([[1000.0]])
    )
    second = LogComplexState(
        torch.tensor([[0.0 + 0.0j, 1.0 + 0.0j]]), torch.tensor([[999.0]])
    )

    result = first.add(second)
    gate = sigmoid_log_scaled(
        torch.tensor([-1.0, 0.0, 1.0]), torch.tensor([1000.0, 1000.0, 1000.0])
    )

    assert torch.isfinite(result.direction).all()
    assert torch.isfinite(result.log_scale).all()
    torch.testing.assert_close(gate, torch.tensor([0.0, 0.5, 1.0]))


def test_log_scaled_operations_match_cartesian_over_safe_dynamic_range() -> None:
    scales = torch.tensor([-20.0, -10.0, 0.0, 10.0, 20.0]).reshape(-1, 1)
    raw_direction = torch.tensor(
        [
            [1.0 + 2.0j, -0.5 + 0.25j, 0.75 - 1.0j],
            [0.5 - 0.5j, 2.0 + 0.25j, -1.0 + 0.75j],
            [1.5 + 0.0j, -0.25 - 0.5j, 0.5 + 1.0j],
            [-1.0 + 0.5j, 0.75 + 1.25j, 0.25 - 0.5j],
            [0.25 + 0.75j, -1.5 + 0.25j, 1.0 - 0.25j],
        ],
        dtype=torch.complex64,
    )
    norm = cast(
        Tensor,
        torch.linalg.vector_norm(  # pyright: ignore[reportUnknownMemberType]
            raw_direction, dim=-1, keepdim=True
        ),
    )
    direction = raw_direction / norm
    state = LogComplexState(direction, scales)
    weight = torch.tensor(
        [
            [1.0 + 0.25j, -0.5 + 0.5j, 0.25 - 0.75j],
            [-0.25 + 0.0j, 0.5 - 0.5j, 1.0 + 0.25j],
        ],
        dtype=torch.complex64,
    )
    cartesian = state.materialize()

    torch.testing.assert_close(
        state.linear(weight).materialize(),
        torch.nn.functional.linear(cartesian, weight),
        rtol=2e-5,
        atol=1e-13,
    )
    torch.testing.assert_close(
        state.add(state).materialize(),
        cartesian + cartesian,
        rtol=2e-5,
        atol=1e-13,
    )
    torch.testing.assert_close(
        state.scale(0.25).materialize(),
        cartesian * 0.25,
        rtol=2e-5,
        atol=1e-13,
    )
    zero = LogComplexState.zero_like(cartesian)
    assert torch.isneginf(zero.scale(0.25).log_scale).all()


def test_residual_gain_changes_math_without_changing_parameters() -> None:
    unscaled = MatchedComplexModel(
        vocab=11,
        width=8,
        heads=2,
        hidden_width=16,
        depth=2,
        mode="log_scaled",
        seed=17,
        residual_gain=1.0,
    )
    scaled = MatchedComplexModel(
        vocab=11,
        width=8,
        heads=2,
        hidden_width=16,
        depth=2,
        mode="log_scaled",
        seed=17,
        residual_gain=0.5,
    )
    for name, value in unscaled.state_dict().items():
        torch.testing.assert_close(value, scaled.state_dict()[name], rtol=0.0, atol=0.0)

    tokens = torch.arange(12).remainder(11).reshape(2, 6)
    unscaled_logits = unscaled(tokens)
    scaled_logits = scaled(tokens)
    assert not torch.allclose(unscaled_logits, scaled_logits)


def test_model_records_each_scale_boundary_and_invalid_count() -> None:
    model = MatchedComplexModel(
        vocab=11,
        width=8,
        heads=2,
        hidden_width=16,
        depth=3,
        mode="log_scaled",
        seed=17,
    )
    tokens = torch.arange(12).remainder(11).reshape(2, 6)

    logits = model(tokens)

    assert torch.isfinite(logits).all()
    for layer in range(3):
        for boundary in ("input", "post_attention", "post_mlp"):
            scale = model.last_telemetry[f"layer_{layer}_{boundary}_log_scale"]
            invalid_count = model.last_telemetry[
                f"layer_{layer}_{boundary}_invalid_count"
            ]
            assert scale.shape == (2, 6, 1)
            assert invalid_count.shape == ()
            assert int(invalid_count) == 0


def test_run_roots_are_full_width_distinct_and_domain_separated() -> None:
    roots = RunRoots(
        initialization="01" * 32,
        training_batches="02" * 32,
        provenance="explicit replay",
    )

    roots.validate()
    assert roots.torch_seed("initialization") == roots.torch_seed("initialization")
    assert roots.torch_seed("initialization") != roots.torch_seed("training_batches")
    assert roots.torch_seed("initialization") != RunRoots(
        initialization="03" * 32,
        training_batches="02" * 32,
        provenance="explicit replay",
    ).torch_seed("initialization")


def test_modes_share_parameters_and_both_backpropagate() -> None:
    common = {
        "vocab": 11,
        "width": 8,
        "heads": 2,
        "hidden_width": 16,
        "depth": 3,
        "seed": 17,
    }
    unit = MatchedComplexModel(**common, mode="unit")
    log_scaled = MatchedComplexModel(**common, mode="log_scaled")
    unit_state = unit.state_dict()
    log_state = log_scaled.state_dict()
    assert unit_state.keys() == log_state.keys()
    for name, value in unit_state.items():
        torch.testing.assert_close(value, log_state[name], rtol=0.0, atol=0.0)

    tokens = torch.arange(12).remainder(11).reshape(2, 6)
    for model in (unit, log_scaled):
        logits = model(tokens)
        loss = logits.square().mean()
        loss.backward()
        assert torch.isfinite(logits).all()
        for parameter in model.parameters():
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()


def test_depths_share_embedding_readout_and_block_prefix_initialization() -> None:
    shallow = MatchedComplexModel(
        vocab=11,
        width=8,
        heads=2,
        hidden_width=16,
        mode="unit",
        seed=17,
        depth=1,
    )
    deep = MatchedComplexModel(
        vocab=11,
        width=8,
        heads=2,
        hidden_width=16,
        mode="unit",
        seed=17,
        depth=4,
    )

    shallow_state = shallow.state_dict()
    deep_state = deep.state_dict()
    shared_names = ["embedding", "readout"] + [
        name for name in shallow_state if name.startswith("blocks.0.")
    ]
    for name in shared_names:
        torch.testing.assert_close(
            shallow_state[name], deep_state[name], rtol=0.0, atol=0.0
        )


def test_training_row_records_each_layer_gradient_and_boundary() -> None:
    config = RunConfig(
        updates=1,
        batch_size=2,
        tokens=4,
        vocab=7,
        width=4,
        heads=1,
        hidden_width=8,
        depth=2,
    )
    reference = MatchedComplexModel(
        vocab=config.vocab,
        width=config.width,
        heads=config.heads,
        hidden_width=config.hidden_width,
        depth=config.depth,
        mode="unit",
        seed=19,
    )
    initial_state = {
        name: value.detach().clone() for name, value in reference.state_dict().items()
    }
    batches = generated_recurrence_batches(config, torch.device("cpu"), 23)

    result = train_arm(
        "log_scaled", config, batches, initial_state, torch.device("cpu"), 19
    )

    rows = cast(list[dict[str, float | int | str]], result["rows"])
    assert len(rows) == 1
    row = rows[0]
    for layer in range(config.depth):
        assert cast(float, row[f"layer_{layer}_parameter_gradient_norm"]) > 0
        for boundary in ("input", "post_attention", "post_mlp"):
            assert row[f"layer_{layer}_{boundary}_invalid_count"] == 0
