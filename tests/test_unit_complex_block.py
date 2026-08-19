# pyright: strict

"""Properties of the unit-complex transformer block transport.

Author: Carter Schonwald
"""

import torch

from phase_the_first.hierarchical.suite import (
    CausalByteTransformer,
    ExperimentConfig,
    ProseBatch,
    RelationFeatures,
    UnitComplexBlock,
    UnitComplexBlockTransport,
    block_transport_from_cli,
    hierarchical_source_closure_manifest,
)
from phase_the_first.unit_complex_vector import (
    UnitComplexVector,
    random_unitary_matrix,
)


def test_unit_complex_block_preserves_global_unit_norm_and_backpropagates() -> None:
    config = ExperimentConfig(
        moduli=(3, 5),
        harmonics=2,
        d_model=16,
        heads=2,
        layers=1,
        ff_mult=2,
    )
    relation = RelationFeatures(config, "phase", seed=17)
    generator = torch.Generator().manual_seed(23)
    block = UnitComplexBlock(
        config,
        relation,
        random_unitary_matrix(config.d_model // 2, generator=generator),
        rotate_values=True,
        causal=True,
    )
    value = torch.complex(
        torch.randn(2, 4, config.d_model // 2, generator=generator),
        torch.randn(2, 4, config.d_model // 2, generator=generator),
    ).requires_grad_()
    state = UnitComplexVector.from_complex(value)
    coords = torch.stack(
        (
            torch.arange(4).remainder(3),
            torch.arange(4).remainder(5),
        ),
        dim=-1,
    ).expand(2, -1, -1)

    output = block(state, coords)
    objective = output.value.real.square().sum() + 0.3 * output.value.imag.sum()
    objective.backward()

    torch.testing.assert_close(
        torch.sqrt(output.value.abs().square().sum(dim=-1)),
        torch.ones(2, 4),
        rtol=2e-5,
        atol=2e-5,
    )
    assert value.grad is not None
    assert torch.isfinite(value.grad.real).all()
    assert torch.isfinite(value.grad.imag).all()
    for parameter in block.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_unit_complex_transport_runs_the_causal_language_model() -> None:
    transport = block_transport_from_cli("unit_complex")
    assert isinstance(transport, UnitComplexBlockTransport)
    config = ExperimentConfig(
        moduli=(3, 5),
        harmonics=2,
        d_model=16,
        heads=2,
        layers=1,
        ff_mult=2,
    )
    model = CausalByteTransformer(
        config,
        "phase_coupled",
        codec_seed=101,
        transformer_seed=103,
        block_transport_spec=transport,
    )
    tokens = torch.arange(8).reshape(2, 4)
    coords = torch.stack(
        (
            torch.arange(4).remainder(3),
            torch.arange(4).remainder(5),
        ),
        dim=-1,
    ).expand(2, -1, -1)
    batch = ProseBatch(
        tokens=tokens,
        targets=(tokens + 1).remainder(256),
        coords=coords,
        flags=torch.zeros(2, 4, 8, dtype=torch.bool),
        score_mask=torch.ones(2, 4, dtype=torch.bool),
    )

    logits = model(batch)
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), batch.targets.flatten()
    )
    loss.backward()  # pyright: ignore[reportUnknownMemberType]

    assert logits.shape == (2, 4, 256)
    assert torch.isfinite(logits).all()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_hierarchical_source_closure_includes_unit_complex_library() -> None:
    manifest = hierarchical_source_closure_manifest()
    paths = {binding.path for binding in manifest.files}
    assert "phase_the_first/unit_complex_vector.py" in paths
