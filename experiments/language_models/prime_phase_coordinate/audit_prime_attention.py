#!/usr/bin/env python3
"""Exact diagnostics for the canonical PrimePhase attention implementation.

This script does not change model semantics. It measures initialization geometry,
position-score contribution, and gradient reachability.
"""

from __future__ import annotations

import json
import math
from typing import cast

import torch
import torch.nn.functional as F

from phase_the_first.geometry import Phase
from phase_the_first.prime_phase_language_model import PrimePhaseLanguageModel
from phase_the_first.semantic_coordinates import (
    ContextPositionPhase,
    LayerSequencePosition,
    TokenInputFacts,
    class_run_kind_phase,
    context_position_phase,
    sentence_in_paragraph_phase,
    word_in_sentence_phase,
)


def inputs(tokens: torch.Tensor) -> tuple[TokenInputFacts, LayerSequencePosition]:
    batch, length = tokens.shape
    position = torch.arange(length, dtype=torch.int64).expand(batch, -1)
    count = torch.full_like(position, length)
    facts = TokenInputFacts(
        word_in_sentence_phase(position, count),
        sentence_in_paragraph_phase(position, count),
        class_run_kind_phase(tokens.remainder(4)),
    )
    return facts, LayerSequencePosition(context_position_phase(position))


def score(
    attn, state: Phase, seq: LayerSequencePosition, with_position: bool
) -> torch.Tensor:
    radians = state.radians.float()
    obs = torch.cat((torch.sin(radians), torch.cos(radians)), dim=-1)
    carrier = attn.carrier(state).radians.float()
    q, k, _ = attn.content_turns(obs).chunk(3, dim=-1)
    q = carrier + attn._heads(q).transpose(1, 2)
    k = carrier + attn._heads(k).transpose(1, 2)
    if with_position:
        p = seq.radians().unsqueeze(-1)
        q = q + p
        k = k + p
    qc, qs = torch.cos(q).transpose(1, 2), torch.sin(q).transpose(1, 2)
    kc, ks = torch.cos(k).transpose(1, 2), torch.sin(k).transpose(1, 2)
    return torch.matmul(
        torch.cat((qc, qs), dim=-1),
        torch.cat((kc, ks), dim=-1).transpose(-2, -1),
    ) / math.sqrt(q.shape[-1])


def grad_norm(parameters) -> float:
    squares = []
    for p in parameters:
        if p.grad is not None:
            squares.append(p.grad.float().square().sum())
    if not squares:
        return 0.0
    return cast(float, torch.stack(squares).sum().sqrt().item())


def main() -> None:
    torch.manual_seed(0xC0FFEE)
    batch, length = 4, 257
    tokens = torch.randint(0, 256, (batch, length), dtype=torch.int64)
    facts, seq = inputs(tokens)
    model = PrimePhaseLanguageModel()
    state = model.embed(tokens, facts)
    radians = state.radians.float()
    unit = torch.cat((torch.sin(radians), torch.cos(radians)), dim=-1)
    chord = torch.cat((torch.sin(radians), torch.cos(radians) - 1.0), dim=-1)
    attn = model.blocks[0].attention
    with torch.no_grad():
        q, k, v = attn.content_turns(unit).chunk(3, dim=-1)
        turn_stats = {}
        for name, x in (("q", q), ("k", k), ("v", v)):
            mean = x.mean(dim=(0, 1), keepdim=True)
            token_variation = (x - mean).square().mean().sqrt()
            total = x.square().mean().sqrt()
            turn_stats[name] = {
                "token_variation_rms": float(token_variation),
                "total_rms": float(total),
                "token_variation_fraction": float(token_variation / total),
            }
        no_pos = score(attn, state, seq, False)
        with_pos = score(attn, state, seq, True)
        delta = with_pos - no_pos
        mask = torch.ones(length, length, dtype=torch.bool).tril()[None, None]

        def masked_stats(x: torch.Tensor) -> dict[str, float]:
            z = x.masked_select(mask.expand_as(x))
            return {
                "mean": float(z.mean()),
                "std": float(z.std()),
                "rms": float(z.square().mean().sqrt()),
                "min": float(z.min()),
                "max": float(z.max()),
            }

        lag_delta = {}
        for lag in (1, 4, 16, 64, 128, 256):
            d = torch.diagonal(delta, offset=-lag, dim1=-2, dim2=-1)
            lag_delta[str(lag)] = {"mean": float(d.mean()), "std": float(d.std())}

        def routing_stats(score_tensor: torch.Tensor) -> dict[str, float]:
            causal = torch.ones(length, length, dtype=torch.bool).tril()[None, None]
            w = torch.softmax(score_tensor.masked_fill(~causal, float("-inf")), dim=-1)
            q = torch.arange(length)[None, None, :, None]
            k = torch.arange(length)[None, None, None, :]
            lag = (q - k).clamp_min(0).float()
            late = slice(length // 2, None)
            expected = (w * lag).sum(dim=-1)[:, :, late].mean()
            last = w[:, :, -1]
            last_lag = lag[:, :, -1]
            return {
                "late_query_expected_lag": float(expected),
                "last_query_expected_lag": float((last * last_lag).sum(dim=-1).mean()),
                "last_query_mass_lag_le_64": float(
                    (last * (last_lag <= 64)).sum(dim=-1).mean()
                ),
                "last_query_mass_lag_le_128": float(
                    (last * (last_lag <= 128)).sum(dim=-1).mean()
                ),
            }

        routing_no_pos = routing_stats(no_pos)
        routing_with_pos = routing_stats(with_pos)

        # Which packed carrier lanes actually vary over all byte identities at
        # the initial state?  Hold hierarchy facts fixed; byte class is allowed
        # to vary because it is part of the declared token initialization.
        all_bytes = torch.arange(256, dtype=torch.int64)[:, None]
        zero_index = torch.zeros_like(all_bytes)
        one_count = torch.ones_like(all_bytes)
        all_facts = TokenInputFacts(
            word_in_sentence_phase(zero_index, one_count),
            sentence_in_paragraph_phase(zero_index, one_count),
            class_run_kind_phase(all_bytes.remainder(4)),
        )
        all_state = model.embed(all_bytes, all_facts)
        packed = attn.carrier(all_state).radians[:, 0]
        variable_by_head = (packed.std(dim=0) > 1.0e-7).sum(dim=-1)

    # Exact step-0 backbone reachability through the declared decoder/objective.
    small_tokens = tokens[:2, :17].clone()
    small_facts, small_seq = inputs(small_tokens)
    target = torch.randint(0, 256, small_tokens.shape, dtype=torch.int64)
    pred = model(small_tokens, small_facts, small_seq)
    loss = F.cross_entropy(pred.byte.values.flatten(0, 1), target.flatten())
    model.zero_grad(set_to_none=True)
    loss.backward()
    step0_first_block_grad = grad_norm(model.blocks[0].parameters())
    step0_decoder_grad = grad_norm(model.output.parameters())

    # Directly probe block-stack dependence on the sequence fact, bypassing decoder.
    model.zero_grad(set_to_none=True)
    seq_radians = small_seq.radians().detach().clone().requires_grad_()
    differentiable_seq = LayerSequencePosition(ContextPositionPhase(Phase(seq_radians)))
    phase = model.embed(small_tokens, small_facts)
    for block in model.blocks:
        phase = block(phase, differentiable_seq)
    probe = torch.randn_like(phase.radians)
    (phase.radians * probe).mean().backward()
    direct_sequence_grad = (
        0.0 if seq_radians.grad is None else float(seq_radians.grad.norm())
    )

    result = {
        "parameters": sum(p.numel() for p in model.parameters()),
        "initial_nonzero_phase_fraction": float((radians != 0).float().mean()),
        "unit_observation_mean": float(unit.mean()),
        "unit_observation_rms": float(unit.square().mean().sqrt()),
        "zero_referenced_chord_rms": float(chord.square().mean().sqrt()),
        "content_turns": turn_stats,
        "score_no_position": masked_stats(no_pos),
        "score_with_position": masked_stats(with_pos),
        "position_score_delta": masked_stats(delta),
        "position_score_delta_by_lag": lag_delta,
        "routing_without_position": routing_no_pos,
        "routing_with_position": routing_with_pos,
        "initial_variable_carrier_lanes_by_head": variable_by_head.tolist(),
        "declared_objective_step0_first_block_grad_norm": step0_first_block_grad,
        "declared_objective_step0_decoder_grad_norm": step0_decoder_grad,
        "direct_sequence_probe_grad_norm": direct_sequence_grad,
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
