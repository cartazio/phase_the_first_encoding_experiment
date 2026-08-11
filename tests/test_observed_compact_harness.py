from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

COMPACT_SUPPORT = Path(__file__).parents[1] / "experiments" / "compact_support"
sys.path.insert(0, str(COMPACT_SUPPORT))

from compact_support_linear import CompactBoxEmbedding, CompactBoxLinear  # noqa: E402
from observed_compact_harness import (  # noqa: E402
    FAN_IN_RADIUS_SUPPORT,
    XAVIER_SIGMA_SUPPORT,
    ByteLanguageModel,
    ByteWindows,
    Config,
    initialize_named_effective_operators_,
    linear_coefficient_bound,
    linear_target_std,
    make_window_generators,
    run,
    support_budget_summary,
    volume_matched_xavier_sigma_scale,
)
from observed_space_adam import (  # noqa: E402
    SineObservedAdamW,
    SineObservedParameter,
)


def _write_corpus(path: Path, size: int = 4096) -> Path:
    path.write_bytes(bytes(index % 251 for index in range(size)))
    return path


def _effective_operators(model: nn.Module) -> dict[str, torch.Tensor]:
    result: dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Embedding)):
            result[name] = module.weight
        elif isinstance(module, CompactBoxLinear):
            result[name] = module.effective_weight
        elif isinstance(module, CompactBoxEmbedding):
            result[name] = module.coefficient_bound * torch.sin(module.theta)
    return result


@pytest.mark.parametrize("support_law", [FAN_IN_RADIUS_SUPPORT, XAVIER_SIGMA_SUPPORT])
def test_named_initialization_is_exact_across_storage_laws(
    tmp_path: Path, support_law: str
) -> None:
    corpus = _write_corpus(tmp_path / "corpus.bin")
    shared = dict(
        corpus=str(corpus),
        support_law=support_law,
        width=16,
        layers=1,
        heads=4,
        hidden=24,
        context=8,
        batch_size=2,
        validation_bytes=512,
        guard_bytes=16,
        initial_sigma_limit=1.0,
    )
    vanilla_config = Config(variant="vanilla", **shared)
    compact_config = Config(variant="compact", **shared)

    torch.manual_seed(vanilla_config.seed)
    vanilla = ByteLanguageModel(vanilla_config)
    vanilla_record = initialize_named_effective_operators_(vanilla, vanilla_config)
    torch.manual_seed(compact_config.seed)
    compact = ByteLanguageModel(compact_config)
    compact_record = initialize_named_effective_operators_(compact, compact_config)

    vanilla_operators = _effective_operators(vanilla)
    compact_operators = _effective_operators(compact)
    assert vanilla_operators.keys() == compact_operators.keys()
    assert all(
        torch.equal(vanilla_operators[name], compact_operators[name])
        for name in vanilla_operators
    )
    assert vanilla_record["initialized_scalars"] == compact_record["initialized_scalars"]
    assert (
        vanilla_record["canonical_operator_sha3_256"]
        == compact_record["canonical_operator_sha3_256"]
    )
    assert (
        vanilla_record["effective_operator_sha3_256"]
        == compact_record["effective_operator_sha3_256"]
    )

    tokens = torch.arange(8).remainder(256).unsqueeze(0)
    assert torch.equal(vanilla(tokens), compact(tokens))


def test_support_laws_name_distinct_compactness_units() -> None:
    config = Config(variant="compact", corpus="unused", support_scale=3.0)
    square = linear_coefficient_bound(config, 64, 64)
    assert square == pytest.approx(3.0 / math.sqrt(64))
    square_sigma = square / linear_target_std(64, 64)
    assert square_sigma == pytest.approx(3.0 / math.sqrt(2.0))

    sigma_config = Config(
        variant="compact",
        corpus="unused",
        support_law=XAVIER_SIGMA_SUPPORT,
        support_scale=2.75,
    )
    for in_features, out_features in [(64, 64), (64, 384), (192, 64)]:
        bound = linear_coefficient_bound(
            sigma_config, in_features, out_features
        )
        assert bound / linear_target_std(in_features, out_features) == pytest.approx(
            2.75
        )


def test_volume_matched_sigma_law_preserves_standardized_product_volume() -> None:
    fan_in = Config(
        variant="compact",
        corpus="unused",
        support_law=FAN_IN_RADIUS_SUPPORT,
        support_scale=3.0,
    )
    matched_scale = volume_matched_xavier_sigma_scale(fan_in)
    sigma = Config(
        variant="compact",
        corpus="unused",
        support_law=XAVIER_SIGMA_SUPPORT,
        support_scale=matched_scale,
    )
    fan_budget = support_budget_summary(fan_in)
    sigma_budget = support_budget_summary(sigma)

    assert matched_scale == pytest.approx(2.7776217387)
    assert sigma_budget["minimum_support_standard_deviations"] == pytest.approx(
        matched_scale
    )
    assert sigma_budget["maximum_support_standard_deviations"] == pytest.approx(
        matched_scale
    )
    assert sigma_budget["standardized_log_volume_nats"] == pytest.approx(
        fan_budget["standardized_log_volume_nats"], abs=1.0e-9
    )


def test_explicit_compact_bounds_preserve_legacy_defaults() -> None:
    linear = CompactBoxLinear(25, 7, radius=4.0)
    embedding = CompactBoxEmbedding(11, 5, radius=4.0)
    assert linear.coefficient_bound == pytest.approx(4.0 / 5.0)
    assert embedding.coefficient_bound == pytest.approx(4.0)

    custom = CompactBoxLinear(25, 7, radius=4.0, coefficient_bound=0.125)
    assert custom.coefficient_bound == pytest.approx(0.125)
    assert float(custom.effective_weight.detach().abs().max()) <= 0.125


@torch.no_grad()
def test_validation_sampling_does_not_advance_training_stream(tmp_path: Path) -> None:
    corpus = _write_corpus(tmp_path / "corpus.bin")
    config = Config(
        variant="vanilla",
        corpus=str(corpus),
        context=8,
        validation_bytes=512,
        guard_bytes=16,
    )

    train_a, validation_a = make_window_generators(config)
    windows_a = ByteWindows(config, train_a, validation_a)
    first_a = windows_a.training_batch(3)
    second_a = windows_a.training_batch(3)

    train_b, validation_b = make_window_generators(config)
    windows_b = ByteWindows(config, train_b, validation_b)
    first_b = windows_b.training_batch(3)
    for _ in range(7):
        windows_b.validation_batch(5)
    second_b = windows_b.training_batch(3)

    assert all(torch.equal(left, right) for left, right in zip(first_a, first_b))
    assert all(torch.equal(left, right) for left, right in zip(second_a, second_b))


def test_observed_adamw_matches_dense_adamw_away_from_boundary() -> None:
    initial = torch.tensor([[0.20, -0.15], [0.05, 0.10]], dtype=torch.float32)
    dense = nn.Parameter(initial.clone())
    angle = nn.Parameter(torch.asin(initial / 2.0))
    observed = SineObservedParameter("weight", angle, 2.0)

    dense_optimizer = torch.optim.AdamW(
        [dense], lr=1.0e-3, weight_decay=0.03, foreach=False
    )
    compact_optimizer = SineObservedAdamW(
        [observed], lr=1.0e-3, weight_decay=0.03
    )

    features = torch.tensor([[0.7, -0.3], [-0.2, 0.4]])
    target = torch.tensor([[0.1, -0.4], [0.3, 0.2]])
    dense_loss = (features @ dense.T - target).square().mean()
    compact_weight = observed.materialize()
    compact_loss = (features @ compact_weight.T - target).square().mean()

    dense_optimizer.zero_grad(set_to_none=True)
    compact_optimizer.zero_grad(set_to_none=True)
    dense_loss.backward()
    compact_loss.backward()
    dense_optimizer.step()
    compact_optimizer.step()

    assert torch.allclose(observed.materialize(), dense, atol=2.0e-7, rtol=0.0)
    assert compact_optimizer.last_statistics["hard_stop_hits"] == 0


def test_observed_adamw_attributes_boundary_collisions() -> None:
    angle = nn.Parameter(torch.zeros(3))
    optimizer = SineObservedAdamW(
        [SineObservedParameter("probe.theta", angle, 1.0)], lr=2.0
    )
    angle.grad = torch.full_like(angle, -1.0)
    optimizer.step()

    local = optimizer.last_observation_statistics["probe.theta"]
    assert local["hard_stop_hits"] == 3
    assert local["proposal_scalars"] == 3
    assert local["hard_stop_fraction"] == pytest.approx(1.0)
    assert optimizer.last_statistics["hard_stop_hits"] == 3
    assert torch.sin(angle).detach().abs().max().item() < 1.0


def test_harness_writes_named_operator_telemetry(tmp_path: Path) -> None:
    corpus = _write_corpus(tmp_path / "corpus.bin", size=8192)
    output = tmp_path / "run.jsonl"
    config = Config(
        variant="compact",
        corpus=str(corpus),
        width=16,
        layers=1,
        heads=4,
        hidden=24,
        context=8,
        batch_size=2,
        steps=1,
        warmup_steps=1,
        evaluate_every=1,
        evaluation_batches=1,
        validation_bytes=1024,
        guard_bytes=32,
        learning_rate=1.0e-3,
        minimum_learning_rate=1.0e-3,
        gradient_clip=1.0,
    )
    run(config, output)

    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert [record["kind"] for record in records] == ["header", "heartbeat"]
    header, heartbeat = records
    assert header["sampling_law"] == "named_split_window_streams"
    assert header["initialization"]["law"] == (
        "named_sigma_truncated_effective_operator"
    )
    by_parameter = heartbeat["observed_optimizer"]["by_parameter"]
    assert "blocks.0.mlp_output.theta" in by_parameter
    assert by_parameter["blocks.0.mlp_output.theta"]["proposal_scalars"] == 16 * 24
