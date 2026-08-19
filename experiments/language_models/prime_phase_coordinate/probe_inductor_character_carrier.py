"""Compare eager and Inductor VJPs of every integer-character carrier.

Author: Carter Schonwald
"""

from __future__ import annotations

import json

import torch
import torch.nn.functional as F

from phase_the_first.character_convolution import (
    MODEL_LAYERS,
    RESIDUAL_PHASES,
    DirectCharacterConvolutionCarrier,
)
from phase_the_first.geometry import Phase


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("character-carrier probe requires CUDA")
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0xC0FFEE)
    results: list[dict[str, float | int]] = []
    for layer in range(MODEL_LAYERS):
        eager_carrier = DirectCharacterConvolutionCarrier(layer).cuda()
        compiled_carrier = torch.compile(
            DirectCharacterConvolutionCarrier(layer).cuda(),
            backend="inductor",
            fullgraph=True,
            dynamic=False,
        )
        eager_input = torch.randn(
            (3, 17, RESIDUAL_PHASES), device="cuda", requires_grad=True
        )
        compiled_input = eager_input.detach().clone().requires_grad_(True)
        eager_output = eager_carrier(Phase(eager_input)).radians
        compiled_output = compiled_carrier(Phase(compiled_input)).radians
        cotangent = torch.randn_like(eager_output)
        eager_output.backward(cotangent)
        compiled_output.backward(cotangent)
        if eager_input.grad is None or compiled_input.grad is None:
            raise RuntimeError("carrier VJP did not produce input gradients")
        difference = eager_input.grad - compiled_input.grad
        results.append(
            {
                "forward_maximum_absolute": (eager_output - compiled_output)
                .abs()
                .max()
                .item(),
                "gradient_cosine": F.cosine_similarity(
                    eager_input.grad.flatten(), compiled_input.grad.flatten(), dim=0
                ).item(),
                "gradient_maximum_absolute": difference.abs().max().item(),
                "gradient_relative_l2": (
                    difference.norm() / eager_input.grad.norm().clamp_min(1.0e-30)
                ).item(),
                "layer": layer,
            }
        )
    torch.cuda.synchronize()
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
