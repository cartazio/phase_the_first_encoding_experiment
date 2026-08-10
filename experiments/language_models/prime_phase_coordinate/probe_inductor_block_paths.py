"""Split the phase increment and interference-ledger backward paths.

Author: Carter Schonwald
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from phase_the_first.character_convolution import RESIDUAL_PHASES
from phase_the_first.geometry import Phase, retract_phase
from phase_the_first.prime_phase_language_model import PrimePhaseBlock
from phase_the_first.semantic_coordinates import (
    LayerSequencePosition,
    context_position_phase,
)

BATCH = 10
SEQUENCE_LENGTH = 257


@dataclass(frozen=True)
class PathPolicy:
    detach_increment: bool
    detach_ledger: bool


class BlockPath(nn.Module):
    def __init__(self, policy: PathPolicy) -> None:
        super().__init__()
        self.block = PrimePhaseBlock(0).cuda()
        self.policy = policy

    def forward(
        self, residual: Phase, sequence_position: LayerSequencePosition
    ) -> Phase:
        attended = self.block.attention(residual, sequence_position)
        increment = attended.increment
        if self.policy.detach_increment:
            increment = increment.detach()
        residual = retract_phase(Phase(residual.radians + increment))
        radians = residual.radians.float()
        ledger = attended.telemetry.interference_ledger.flatten(start_dim=-2)
        if self.policy.detach_ledger:
            ledger = ledger.detach()
        features = torch.cat((torch.sin(radians), torch.cos(radians), ledger), dim=-1)
        mlp_increment = self.block.mlp(features).float()
        return retract_phase(Phase(radians + mlp_increment))


def compare(name: str, policy: PathPolicy) -> dict[str, float | str]:
    eager = BlockPath(policy)
    compiled_source = BlockPath(policy)
    compiled_source.load_state_dict(eager.state_dict())
    compiled = torch.compile(
        compiled_source,
        backend="inductor",
        fullgraph=True,
        dynamic=False,
    )
    eager_input = torch.randn(
        (BATCH, SEQUENCE_LENGTH, RESIDUAL_PHASES),
        device="cuda",
        requires_grad=True,
    )
    compiled_input = eager_input.detach().clone().requires_grad_(True)
    positions = torch.arange(SEQUENCE_LENGTH, device="cuda").expand(BATCH, -1)
    context = LayerSequencePosition(context_position_phase(positions))
    eager_output = eager(Phase(eager_input), context).radians
    compiled_output = compiled(Phase(compiled_input), context).radians
    cotangent = torch.randn_like(eager_output)
    eager_output.backward(cotangent)
    compiled_output.backward(cotangent)
    if eager_input.grad is None or compiled_input.grad is None:
        raise RuntimeError("block path did not produce input gradients")
    difference = eager_input.grad - compiled_input.grad
    return {
        "forward_maximum_absolute": (eager_output - compiled_output).abs().max().item(),
        "gradient_cosine": F.cosine_similarity(
            eager_input.grad.flatten(), compiled_input.grad.flatten(), dim=0
        ).item(),
        "gradient_maximum_absolute": difference.abs().max().item(),
        "gradient_relative_l2": (
            difference.norm() / eager_input.grad.norm().clamp_min(1.0e-30)
        ).item(),
        "name": name,
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("block-path probe requires CUDA")
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0xC0FFEE)
    policies = (
        ("full", PathPolicy(False, False)),
        ("detach_ledger", PathPolicy(False, True)),
        ("detach_increment", PathPolicy(True, False)),
        ("detach_both", PathPolicy(True, True)),
    )
    results = [compare(name, policy) for name, policy in policies]
    torch.cuda.synchronize()
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
