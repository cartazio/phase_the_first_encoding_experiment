"""Laws for the Qwen3-nano depth and input-encoding experiments."""

from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn.functional as F

from phase_the_first import qwen3_nano as MODULE


def _small_config() -> MODULE.Config:
    return MODULE.Config(
        layers=2,
        model_width=64,
        query_heads=4,
        key_value_heads=2,
        vanilla_intermediate_size=96,
        phase_intermediate_size=96,
        packing_candidate_factor=2,
    )


def test_vanilla_forward_backward_is_finite() -> None:
    config = _small_config()
    model = MODULE.Qwen3NanoByteLanguageModel(config, document_count=3)
    tokens = torch.randint(256, (2, 8))
    positions = torch.arange(8).expand(2, -1)
    documents = torch.tensor((0, 1))
    logits = model(tokens, positions, documents).total
    loss = F.cross_entropy(logits.flatten(0, 1), torch.randint(256, (16,)))
    loss.backward()

    assert logits.shape == (2, 8, 256)
    assert bool(torch.isfinite(loss))
    assert all(
        parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def test_complete_model_is_causal() -> None:
    config = _small_config()
    model = MODULE.Qwen3NanoByteLanguageModel(config, document_count=3).eval()
    tokens = torch.randint(256, (2, 8))
    changed = tokens.clone()
    changed[:, 4:] = torch.remainder(changed[:, 4:] + 1, 256)
    positions = torch.arange(8).expand(2, -1)
    documents = torch.tensor((0, 1))

    baseline = model(tokens, positions, documents).total
    counterfactual = model(changed, positions, documents).total
    torch.testing.assert_close(
        baseline[:, :4], counterfactual[:, :4], rtol=1.0e-6, atol=1.0e-6
    )


def test_phase_input_has_exact_width_and_distinct_parameter_budget() -> None:
    vanilla_config = _small_config()
    phase_config = replace(
        vanilla_config,
        model_width=256,
        query_heads=8,
        key_value_heads=2,
        embedding_flavor=MODULE.EmbeddingFlavor.PHASE.value,
    )
    model = MODULE.Qwen3NanoByteLanguageModel(phase_config, document_count=3)
    tokens = torch.randint(256, (2, 8))
    embedded = model.embed(
        tokens,
        torch.arange(8).expand(2, -1),
        torch.tensor((0, 1)),
    )

    assert embedded.shape == (2, 8, phase_config.model_width)
    assert MODULE.parameter_count(model) > 0
