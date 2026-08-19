# pyright: strict

"""Properties of the live unit-complex transformer transport.

Author: Carter Schonwald
"""

import torch

from phase_the_first.hierarchical.suite import (
    CausalByteTransformer,
    ExperimentConfig,
    LogScaledComplexBlock,
    LogScaledComplexBlockTransport,
    LogScaledNativeComplexAttention,
    LogScaledNativeComplexFeedForward,
    NativeComplexAttention,
    NativeComplexFeedForward,
    ProseBatch,
    RelationFeatures,
    UnitComplexBlock,
    UnitComplexBlockTransport,
    block_transport_from_cli,
    hierarchical_source_closure_manifest,
)
from phase_the_first.unit_complex_vector import (
    LogScaledComplexVector,
    UnitComplexVector,
    random_unitary_matrix,
)


def _config() -> ExperimentConfig:
    return ExperimentConfig(
        moduli=(3, 5),
        harmonics=2,
        d_model=16,
        heads=2,
        layers=1,
        ff_mult=2,
    )


def test_unit_complex_block_preserves_global_norm_and_backpropagates() -> None:
    config = _config()
    relation = RelationFeatures(config, "phase", seed=17)
    generator = torch.Generator().manual_seed(23)
    block = UnitComplexBlock(
        config,
        relation,
        random_unitary_matrix(config.d_model // 2, generator=generator),
        rotate_values=True,
        causal=True,
    )
    value = torch.randn(
        2, 4, config.d_model // 2, dtype=torch.complex64, generator=generator
    ).requires_grad_()
    state = UnitComplexVector.from_complex(value)
    coords = torch.stack(
        (torch.arange(4).remainder(3), torch.arange(4).remainder(5)), dim=-1
    ).expand(2, -1, -1)

    output = block(state.value, coords)
    (output.real.square().sum() + 0.3 * output.imag.sum()).backward()

    torch.testing.assert_close(
        torch.linalg.vector_norm(  # pyright: ignore[reportUnknownMemberType]
            output, dim=-1
        ),
        torch.ones(2, 4),
        rtol=2e-5,
        atol=2e-5,
    )
    assert value.grad is not None
    assert torch.isfinite(value.grad).all()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in block.parameters()
    )


def test_sigmoid_attention_is_not_key_normalized_softmax() -> None:
    config = ExperimentConfig(
        moduli=(3,), harmonics=1, d_model=4, heads=1, layers=1, ff_mult=1
    )
    relation = RelationFeatures(config, "phase", seed=17)
    attention = NativeComplexAttention(
        config, relation, rotate_values=False, causal=True
    )
    with torch.no_grad():
        attention.qkv.weight.zero_()
        attention.qkv.weight[4:6].copy_(torch.eye(2, dtype=torch.complex64))
        attention.out.weight.copy_(torch.eye(2, dtype=torch.complex64))
        attention.reference_selector.weight.zero_()
        attention.relation_scale.zero_()
    value = torch.ones(1, 3, 2, dtype=torch.complex64)
    coords = torch.arange(3).remainder(3).reshape(1, 3, 1)

    output = attention(value, coords)

    expected = torch.tensor([0.5, 1.0, 1.5], dtype=torch.complex64).reshape(1, 3, 1)
    torch.testing.assert_close(output, expected.expand(-1, -1, 2))


def test_log_scaled_attention_matches_safe_cartesian_attention() -> None:
    config = _config()
    relation = RelationFeatures(config, "phase", seed=17)
    native = NativeComplexAttention(config, relation, rotate_values=True, causal=True)
    log_scaled = LogScaledNativeComplexAttention(
        config, relation, rotate_values=True, causal=True
    )
    log_scaled.load_state_dict(native.state_dict())
    generator = torch.Generator().manual_seed(991)
    value = 0.7 * torch.randn(
        2, 4, config.d_model // 2, dtype=torch.complex64, generator=generator
    )
    coords = torch.stack(
        (torch.arange(4).remainder(3), torch.arange(4).remainder(5)), dim=-1
    ).expand(2, -1, -1)

    expected = native(value, coords)
    actual, actual_weights = log_scaled.forward_log_scaled(
        LogScaledComplexVector.from_complex(value), coords
    )

    torch.testing.assert_close(actual.to_complex(), expected, rtol=3e-5, atol=3e-5)
    assert torch.isfinite(actual_weights).all()


def test_log_scaled_mlp_matches_safe_cartesian_mlp() -> None:
    native = NativeComplexFeedForward(8, 16)
    log_scaled = LogScaledNativeComplexFeedForward(8, 16)
    log_scaled.load_state_dict(native.state_dict())
    value = torch.randn(2, 4, 8, dtype=torch.complex64) * 0.4

    expected = native(value)
    actual, actual_gate = log_scaled.forward_log_scaled(
        LogScaledComplexVector.from_complex(value)
    )

    torch.testing.assert_close(actual.to_complex(), expected, rtol=3e-5, atol=3e-5)
    assert torch.isfinite(actual_gate).all()


def test_log_scaled_block_matches_safe_cartesian_arithmetic() -> None:
    config = _config()
    relation = RelationFeatures(config, "phase", seed=17)
    generator = torch.Generator().manual_seed(31337)
    block = LogScaledComplexBlock(
        config,
        relation,
        random_unitary_matrix(config.d_model // 2, generator=generator),
        rotate_values=True,
        causal=True,
        residual_gain=0.25,
    )
    value = (
        torch.randn(
            2, 4, config.d_model // 2, dtype=torch.complex64, generator=generator
        )
        * 0.25
    )
    coords = torch.stack(
        (torch.arange(4).remainder(3), torch.arange(4).remainder(5)), dim=-1
    ).expand(2, -1, -1)

    rotated = block.rotation.rotate_tensor(value)
    post_attention = rotated + 0.25 * block.attention(rotated, coords)
    expected = post_attention + 0.25 * block.feed_forward(post_attention)
    actual = block(LogScaledComplexVector.from_complex(value), coords)

    torch.testing.assert_close(actual.to_complex(), expected, rtol=4e-5, atol=4e-5)


def test_log_scaled_block_stays_finite_beyond_complex64_exponent_range() -> None:
    config = _config()
    relation = RelationFeatures(config, "phase", seed=17)
    generator = torch.Generator().manual_seed(2718)
    block = LogScaledComplexBlock(
        config,
        relation,
        random_unitary_matrix(config.d_model // 2, generator=generator),
        rotate_values=True,
        causal=True,
        residual_gain=0.25,
    )
    direction = UnitComplexVector.from_complex(
        torch.randn(
            2, 4, config.d_model // 2, dtype=torch.complex64, generator=generator
        )
    ).value
    state = LogScaledComplexVector.from_unit_direction_and_log_scale(
        direction, torch.full((2, 4, 1), 1000.0)
    )
    coords = torch.stack(
        (torch.arange(4).remainder(3), torch.arange(4).remainder(5)), dim=-1
    ).expand(2, -1, -1)

    actual = block(state, coords)

    assert torch.isfinite(actual.direction).all()
    assert torch.isfinite(actual.log_scale).all()
    torch.testing.assert_close(
        torch.linalg.vector_norm(  # pyright: ignore[reportUnknownMemberType]
            actual.direction, dim=-1
        ),
        torch.ones(2, 4),
        rtol=2e-5,
        atol=2e-5,
    )


def test_live_unit_and_log_scaled_models_have_identical_initial_state() -> None:
    config = _config()
    unit = CausalByteTransformer(
        config,
        "phase_coupled",
        codec_seed=101,
        transformer_seed=103,
        block_transport_spec=UnitComplexBlockTransport(residual_gain=0.25),
    )
    log_scaled = CausalByteTransformer(
        config,
        "phase_coupled",
        codec_seed=101,
        transformer_seed=103,
        block_transport_spec=LogScaledComplexBlockTransport(residual_gain=0.25),
    )

    unit_state = unit.state_dict()
    log_state = log_scaled.state_dict()
    assert unit_state.keys() == log_state.keys()
    for name in unit_state:
        torch.testing.assert_close(
            unit_state[name], log_state[name], rtol=0.0, atol=0.0, msg=name
        )


def test_log_scaled_transport_runs_the_causal_language_model() -> None:
    model = CausalByteTransformer(
        _config(),
        "phase_coupled",
        codec_seed=101,
        transformer_seed=103,
        block_transport_spec=LogScaledComplexBlockTransport(residual_gain=0.25),
    )
    tokens = torch.arange(8).reshape(2, 4)
    coords = torch.stack(
        (torch.arange(4).remainder(3), torch.arange(4).remainder(5)), dim=-1
    ).expand(2, -1, -1)
    batch = ProseBatch(
        tokens=tokens,
        targets=(tokens + 1).remainder(256),
        coords=coords,
        flags=torch.zeros(2, 4, 8, dtype=torch.bool),
        score_mask=torch.ones(2, 4, dtype=torch.bool),
    )

    logits = model(batch)
    torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), batch.targets.flatten()
    ).backward()  # pyright: ignore[reportUnknownMemberType]

    assert torch.isfinite(logits).all()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_unit_complex_transport_runs_the_causal_language_model() -> None:
    transport = block_transport_from_cli("unit_complex")
    assert isinstance(transport, UnitComplexBlockTransport)
    model = CausalByteTransformer(
        _config(),
        "phase_coupled",
        codec_seed=101,
        transformer_seed=103,
        block_transport_spec=transport,
    )
    tokens = torch.arange(8).reshape(2, 4)
    coords = torch.stack(
        (torch.arange(4).remainder(3), torch.arange(4).remainder(5)), dim=-1
    ).expand(2, -1, -1)
    batch = ProseBatch(
        tokens=tokens,
        targets=(tokens + 1).remainder(256),
        coords=coords,
        flags=torch.zeros(2, 4, 8, dtype=torch.bool),
        score_mask=torch.ones(2, 4, dtype=torch.bool),
    )

    logits = model(batch)
    torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), batch.targets.flatten()
    ).backward()  # pyright: ignore[reportUnknownMemberType]

    assert logits.shape == (2, 4, 256)
    assert torch.isfinite(logits).all()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_hierarchical_source_closure_includes_unit_complex_library() -> None:
    paths = {binding.path for binding in hierarchical_source_closure_manifest().files}
    assert "phase_the_first/unit_complex_vector.py" in paths
