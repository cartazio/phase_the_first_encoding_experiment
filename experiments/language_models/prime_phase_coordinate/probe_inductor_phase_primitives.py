"""Locate the smallest phase primitive whose Inductor gradient differs from eager.

Author: Carter Schonwald
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor


def smooth_phase(value: Tensor, _: Tensor) -> Tensor:
    return (torch.sin(value) + torch.cos(value)).square().mean()


def retracted_phase(value: Tensor, _: Tensor) -> Tensor:
    retracted = torch.remainder(value + math.pi, math.tau) - math.pi
    return (torch.sin(retracted) + torch.cos(retracted)).square().mean()


def shortest_arc(value: Tensor, target: Tensor) -> Tensor:
    remainder = torch.remainder(torch.abs(value - target), math.tau)
    distance = torch.minimum(remainder, math.tau - remainder)
    return distance.square().mean()


def projective_arc(value: Tensor, target: Tensor) -> Tensor:
    remainder = torch.remainder(torch.abs(value - target), math.tau)
    oriented = torch.minimum(remainder, math.tau - remainder)
    distance = torch.minimum(oriented, math.pi - oriented)
    return distance.square().mean()


def joint_projective_nll(value: Tensor, target: Tensor) -> Tensor:
    byte_index = target.to(torch.int64)
    arrangements = (
        torch.arange(256, device=value.device, dtype=torch.int64)[:, None]
        .bitwise_right_shift(torch.arange(8, device=value.device))
        .bitwise_and(1)
        .float()
    )
    arrangements = (arrangements * 2.0 - 1.0) * (math.pi / 4.0)
    difference = value[:, None, :] - arrangements[None, :, :]
    remainder = torch.remainder(torch.abs(difference), math.tau)
    oriented = torch.minimum(remainder, math.tau - remainder)
    projective = torch.minimum(oriented, math.pi - oriented)
    logits = cast(Tensor, -4.0 * torch.linalg.vector_norm(projective, dim=-1))
    return F.cross_entropy(logits, byte_index)


def compare(
    name: str,
    objective: Callable[[Tensor, Tensor], Tensor],
    shape: tuple[int, ...],
    target: Tensor,
) -> dict[str, float | str]:
    eager_value = torch.randn(shape, device="cuda", requires_grad=True)
    compiled_value = eager_value.detach().clone().requires_grad_(True)
    eager_loss = objective(eager_value, target)
    compiled_objective = torch.compile(
        objective,
        backend="inductor",
        fullgraph=True,
        dynamic=False,
    )
    compiled_loss = compiled_objective(compiled_value, target)
    eager_loss.backward()
    compiled_loss.backward()
    if eager_value.grad is None or compiled_value.grad is None:
        raise RuntimeError("objective did not produce both gradients")
    difference = eager_value.grad - compiled_value.grad
    return {
        "compiled_loss": compiled_loss.item(),
        "eager_loss": eager_loss.item(),
        "gradient_cosine": F.cosine_similarity(
            eager_value.grad.flatten(), compiled_value.grad.flatten(), dim=0
        ).item(),
        "gradient_maximum_absolute": difference.abs().max().item(),
        "gradient_relative_l2": (
            difference.norm() / eager_value.grad.norm().clamp_min(1.0e-30)
        ).item(),
        "name": name,
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Inductor phase probes require CUDA")
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0xC0FFEE)
    scalar_target = torch.randn((32, 263), device="cuda")
    byte_target = torch.randint(0, 256, (32,), device="cuda")
    results = [
        compare("smooth_phase", smooth_phase, (32, 263), scalar_target),
        compare("retracted_phase", retracted_phase, (32, 263), scalar_target),
        compare("shortest_arc", shortest_arc, (32, 263), scalar_target),
        compare("projective_arc", projective_arc, (32, 263), scalar_target),
        compare("joint_projective_nll", joint_projective_nll, (32, 8), byte_target),
    ]
    torch.cuda.synchronize()
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
