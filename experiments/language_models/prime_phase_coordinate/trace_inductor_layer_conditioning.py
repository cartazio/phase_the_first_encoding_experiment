"""Trace forward phase drift and backward adjoint growth through compiled blocks.

Author: Carter Schonwald
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from phase_the_first.geometry import Phase
from phase_the_first.prime_phase_language_model import (
    PrimePhaseBlock,
    PrimePhaseLanguageModel,
)
from phase_the_first.semantic_coordinates import (
    LayerSequencePosition,
    TokenInputFacts,
    class_run_kind_phase,
    context_position_phase,
    sentence_in_paragraph_phase,
    word_in_sentence_phase,
)

BATCH = 10
SEQUENCE_LENGTH = 257


def run(
    model: PrimePhaseLanguageModel,
    blocks: Sequence[Callable[[Phase, LayerSequencePosition], Phase]],
    tokens: Tensor,
    targets: Tensor,
    facts: TokenInputFacts,
    context: LayerSequencePosition,
) -> tuple[float, list[Tensor]]:
    phase = Phase(model.embed(tokens, facts).radians.detach().requires_grad_())
    states = [phase.radians]
    states[0].retain_grad()
    for block in blocks:
        phase = block(phase, context)
        states.append(phase.radians)
        states[-1].retain_grad()
    prediction = model.output(phase)
    loss = F.cross_entropy(prediction.byte.values.flatten(0, 1), targets.flatten())
    loss.backward()
    return loss.detach().item(), states


def circular_distance(left: Tensor, right: Tensor) -> Tensor:
    remainder = torch.remainder(torch.abs(left - right), math.tau)
    return torch.minimum(remainder, math.tau - remainder)


def tensor_distance(
    left: Sequence[Tensor], right: Sequence[Tensor]
) -> dict[str, float]:
    difference_square_sum = torch.zeros((), device=left[0].device)
    left_square_sum = torch.zeros((), device=left[0].device)
    right_square_sum = torch.zeros((), device=left[0].device)
    dot_product = torch.zeros((), device=left[0].device)
    maximum_absolute = torch.zeros((), device=left[0].device)
    for left_value, right_value in zip(left, right, strict=True):
        difference = left_value - right_value
        difference_square_sum += difference.square().sum()
        left_square_sum += left_value.square().sum()
        right_square_sum += right_value.square().sum()
        dot_product += (left_value * right_value).sum()
        maximum_absolute = torch.maximum(maximum_absolute, difference.abs().max())
    return {
        "cosine": (
            dot_product
            / torch.sqrt((left_square_sum * right_square_sum).clamp_min(1.0e-30))
        ).item(),
        "maximum_absolute": maximum_absolute.item(),
        "relative_l2": torch.sqrt(
            difference_square_sum / left_square_sum.clamp_min(1.0e-30)
        ).item(),
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("conditioning trace requires CUDA")
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0xC0FFEE)
    torch.cuda.manual_seed_all(0xC0FFEE)
    device = torch.device("cuda")
    tokens = torch.randint(
        0, 256, (BATCH, SEQUENCE_LENGTH), device=device, dtype=torch.int64
    )
    targets = torch.randint_like(tokens, 0, 256)
    positions = torch.arange(SEQUENCE_LENGTH, device=device).expand(BATCH, -1)
    counts = torch.full_like(positions, SEQUENCE_LENGTH)
    facts = TokenInputFacts(
        word_in_sentence_phase(positions, counts),
        sentence_in_paragraph_phase(positions, counts),
        class_run_kind_phase(tokens.remainder(4)),
    )
    context = LayerSequencePosition(context_position_phase(positions))

    eager_model = PrimePhaseLanguageModel().to(device)
    compiled_model = PrimePhaseLanguageModel().to(device)
    compiled_model.load_state_dict(eager_model.state_dict())
    eager_blocks: list[Callable[[Phase, LayerSequencePosition], Phase]] = list(
        eager_model.blocks
    )
    compiled_blocks: list[Callable[[Phase, LayerSequencePosition], Phase]] = [
        torch.compile(
            block,
            backend="inductor",
            fullgraph=True,
            dynamic=False,
        )
        for block in compiled_model.blocks
        if isinstance(block, PrimePhaseBlock)
    ]
    eager_loss, eager_states = run(
        eager_model, eager_blocks, tokens, targets, facts, context
    )
    compiled_loss, compiled_states = run(
        compiled_model, compiled_blocks, tokens, targets, facts, context
    )
    torch.cuda.synchronize()

    layers: list[dict[str, float | int]] = []
    for layer, (eager_state, compiled_state) in enumerate(
        zip(eager_states, compiled_states, strict=True)
    ):
        if eager_state.grad is None or compiled_state.grad is None:
            raise RuntimeError("retained phase state did not receive a gradient")
        phase_difference = circular_distance(eager_state, compiled_state)
        gradient_difference = eager_state.grad - compiled_state.grad
        layers.append(
            {
                "boundary": layer,
                "compiled_gradient_rms": compiled_state.grad.square()
                .mean()
                .sqrt()
                .item(),
                "eager_gradient_rms": eager_state.grad.square().mean().sqrt().item(),
                "gradient_cosine": F.cosine_similarity(
                    eager_state.grad.flatten(), compiled_state.grad.flatten(), dim=0
                ).item(),
                "gradient_relative_l2": (
                    gradient_difference.norm()
                    / eager_state.grad.norm().clamp_min(1.0e-30)
                ).item(),
                "phase_difference_maximum": phase_difference.max().item(),
                "phase_difference_rms": phase_difference.square().mean().sqrt().item(),
            }
        )

    exact_vjps: list[dict[str, object]] = []
    for layer, (eager_block, compiled_block) in enumerate(
        zip(eager_blocks, compiled_blocks, strict=True)
    ):
        eager_model.zero_grad(set_to_none=True)
        compiled_model.zero_grad(set_to_none=True)
        eager_input = eager_states[layer].detach().clone().requires_grad_()
        compiled_input = eager_input.detach().clone().requires_grad_()
        eager_output = eager_block(Phase(eager_input), context).radians
        compiled_output = compiled_block(Phase(compiled_input), context).radians
        cotangent = eager_states[layer + 1].grad
        if cotangent is None:
            raise RuntimeError("next eager boundary has no retained gradient")
        eager_output.backward(cotangent.detach())
        compiled_output.backward(cotangent.detach())
        if eager_input.grad is None or compiled_input.grad is None:
            raise RuntimeError("exact-input VJP did not produce input gradients")
        eager_parameter_gradients = [
            parameter.grad
            for parameter in eager_model.blocks[layer].parameters()
            if parameter.grad is not None
        ]
        compiled_parameter_gradients = [
            parameter.grad
            for parameter in compiled_model.blocks[layer].parameters()
            if parameter.grad is not None
        ]
        exact_vjps.append(
            {
                "block": layer,
                "forward_phase_difference_rms": circular_distance(
                    eager_output, compiled_output
                )
                .square()
                .mean()
                .sqrt()
                .item(),
                "input_gradient": tensor_distance(
                    [eager_input.grad], [compiled_input.grad]
                ),
                "parameter_gradient": tensor_distance(
                    eager_parameter_gradients, compiled_parameter_gradients
                ),
            }
        )
    torch.cuda.synchronize()
    print(
        json.dumps(
            {
                "compiled_loss": compiled_loss,
                "eager_loss": eager_loss,
                "exact_input_vjps": exact_vjps,
                "layers": layers,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
