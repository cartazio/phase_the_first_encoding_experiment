"""Executable forward/backward checks for the fresh prime phase block stack.

Author: Carter Schonwald
"""

from __future__ import annotations

import json
import math
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn

from phase_the_first.character_convolution import RESIDUAL_PHASES
from phase_the_first.geometry import Phase
from phase_the_first.prime_phase_language_model import (
    PrimePhaseBlock,
    PrimePhaseLanguageModel,
    project_prime_phase_parameters_,
)
from phase_the_first.semantic_coordinates import (
    CONTEXT_POSITIONS,
    ContextPositionPhase,
    LayerSequencePosition,
    TokenInputFacts,
    class_run_kind_phase,
    context_position_phase,
    sentence_in_paragraph_phase,
    word_in_sentence_phase,
)


def _inputs(
    tokens: torch.Tensor,
) -> tuple[TokenInputFacts, LayerSequencePosition]:
    batch, length = tokens.shape
    position = torch.arange(length, dtype=torch.int64).expand(batch, -1)
    item_count = torch.full_like(position, length)
    return (
        TokenInputFacts(
            word_in_sentence_phase(position, item_count),
            sentence_in_paragraph_phase(position, item_count),
            class_run_kind_phase(tokens.remainder(4)),
        ),
        LayerSequencePosition(context_position_phase(position)),
    )


def _check_sequence_domain() -> None:
    positions = torch.arange(CONTEXT_POSITIONS, dtype=torch.int64)
    source = context_position_phase(positions).phase.radians.squeeze(-1)

    expected_source = 0.5 * math.pi * (positions.float() + 1.0) / 259.0
    float32_epsilon = torch.finfo(source.dtype).eps
    if not torch.allclose(source, expected_source, rtol=0.0, atol=float32_epsilon):
        raise AssertionError("sequence phases do not follow (t+1)/259")
    if torch.unique(source).numel() != CONTEXT_POSITIONS:
        raise AssertionError("source context phase encoding is not injective")
    if not bool((source > 0.0).all() and (source < 0.5 * math.pi).all()):
        raise AssertionError("source context phases left the open first quadrant")


def _check_class_run_kind_phases() -> None:
    kinds = torch.arange(4, dtype=torch.int64)
    radians = class_run_kind_phase(kinds).phase.radians.squeeze(-1)
    expected_radians = (kinds.float() + 1.0) * math.pi / 12.0
    if not torch.allclose(radians, expected_radians, rtol=0.0, atol=0.0):
        raise AssertionError("class-run phases left the open four-way codebook")
    unavailable = class_run_kind_phase(
        kinds, torch.zeros_like(kinds, dtype=torch.bool)
    ).phase.radians
    if not bool((unavailable == 0.0).all()):
        raise AssertionError("unavailable class-run facts did not use zero phase")


def _forward(
    blocks: nn.ModuleList,
    residual: Phase,
    sequence_position: LayerSequencePosition,
) -> Phase:
    state = residual
    for module in blocks:
        if not isinstance(module, PrimePhaseBlock):
            raise TypeError("prime block stack contains the wrong module type")
        state = module(state, sequence_position)
    return state


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0xC0FFEE)
    _check_sequence_domain()
    _check_class_run_kind_phases()
    batch = 2
    length = 7
    tokens = torch.randint(0, 256, (batch, length), dtype=torch.int64)
    input_facts, sequence_position = _inputs(tokens)
    model = PrimePhaseLanguageModel()
    blocks = model.blocks

    initial = model.embed(tokens, input_facts)
    fact_lanes = input_facts.phase_lanes().radians
    if not torch.equal(initial.radians[..., :8], model.token_codebook[tokens]):
        raise AssertionError("byte identity did not initialize exactly eight lanes")
    if not torch.equal(initial.radians[..., 8:11], fact_lanes):
        raise AssertionError("document and class facts did not initialize three lanes")
    if not bool((initial.radians[..., 11:] == 0.0).all()):
        raise AssertionError("the 252 workspace lanes did not start at zero angle")

    differentiable_sequence_radians = (
        sequence_position.radians().detach().clone().requires_grad_()
    )
    differentiable_sequence = LayerSequencePosition(
        ContextPositionPhase(Phase(differentiable_sequence_radians))
    )
    output = _forward(blocks, initial, differentiable_sequence)
    if output.radians.shape != initial.radians.shape:
        raise AssertionError("prime block stack changed residual geometry")
    if not bool(torch.isfinite(output.radians).all()):
        raise AssertionError("prime block stack produced nonfinite phases")
    if not bool((output.radians >= -math.pi).all()):
        raise AssertionError("phase retraction crossed the lower representative bound")
    if not bool((output.radians < math.pi).all()):
        raise AssertionError("phase retraction crossed the upper representative bound")

    prediction = model.output(output)
    targets = torch.randint(0, 256, (batch, length), dtype=torch.int64)
    classification_loss = F.cross_entropy(
        prediction.byte.values.flatten(0, 1), targets.flatten()
    )
    phase_path_probe = output.radians.square().mean()
    loss = classification_loss + phase_path_probe
    loss.backward()
    sequence_gradient = differentiable_sequence_radians.grad
    if sequence_gradient is None or not bool(torch.isfinite(sequence_gradient).all()):
        raise AssertionError("direct sequence phase path lacks a finite gradient")
    sequence_gradient_norm = cast(
        float, torch.linalg.vector_norm(sequence_gradient).item()
    )
    if sequence_gradient_norm == 0.0:
        raise AssertionError("direct sequence phase path received a zero gradient")
    project_prime_phase_parameters_(blocks)

    split = 4
    changed_tokens = tokens.clone()
    changed_tokens[:, split:] = torch.remainder(changed_tokens[:, split:] + 73, 256)
    changed_facts, changed_sequence_position = _inputs(changed_tokens)
    changed_initial = model.embed(changed_tokens, changed_facts)
    if not torch.equal(
        initial.radians[:, :split], changed_initial.radians[:, :split]
    ):
        raise AssertionError("future token changes altered the initial causal prefix")
    if not torch.equal(
        sequence_position.radians()[:, :split],
        changed_sequence_position.radians()[:, :split],
    ):
        raise AssertionError("future token changes altered causal-prefix positions")
    with torch.no_grad():
        first_block = blocks[0]
        if not isinstance(first_block, PrimePhaseBlock):
            raise TypeError("prime block stack contains the wrong module type")
        repeated_baseline = first_block(initial, sequence_position).radians[:, :split]
        repeated_again = first_block(initial, sequence_position).radians[:, :split]
        if not torch.equal(repeated_baseline, repeated_again):
            difference = cast(
                float,
                torch.max(torch.abs(repeated_baseline - repeated_again)).item(),
            )
            raise AssertionError(
                f"repeated identical block input changed output by {difference}"
            )
        baseline_attention = first_block.attention(initial, sequence_position)
        changed_attention = first_block.attention(
            changed_initial, changed_sequence_position
        )
        if not torch.equal(
            baseline_attention.increment[:, :split],
            changed_attention.increment[:, :split],
        ):
            difference = cast(
                float,
                torch.max(
                    torch.abs(
                        baseline_attention.increment[:, :split]
                        - changed_attention.increment[:, :split]
                    )
                ).item(),
            )
            raise AssertionError(
                f"future coordinates changed first attention prefix by {difference}"
            )
        baseline_state = initial
        changed_state = changed_initial
        for layer_index, module in enumerate(blocks):
            if not isinstance(module, PrimePhaseBlock):
                raise TypeError("prime block stack contains the wrong module type")
            baseline_state = module(baseline_state, sequence_position)
            changed_state = module(changed_state, changed_sequence_position)
            baseline = baseline_state.radians[:, :split]
            changed = changed_state.radians[:, :split]
            if not torch.equal(baseline, changed):
                difference = cast(
                    float, torch.max(torch.abs(baseline - changed)).item()
                )
                raise AssertionError(
                    "future coordinates changed causal prefix "
                    f"at block {layer_index} by {difference}"
                )

    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(
        json.dumps(
            {
                "blocks": len(blocks),
                "class_run_kind_phases": 4,
                "initial_fact_lanes": 11,
                "loss": cast(float, loss.item()),
                "parameters": parameters,
                "prefix_causality": "bit-identical",
                "residual_shape": list(output.radians.shape),
                "sequence_gradient_norm": sequence_gradient_norm,
                "workspace_lanes": RESIDUAL_PHASES - 11,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
