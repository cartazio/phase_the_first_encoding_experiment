"""Deterministic PyTorch and phase-geometry effect boundaries.

Author: Carter Schonwald
Provenance: extracted without numerical changes from ``hierarchical/suite.py``.
"""

from __future__ import annotations

import hashlib
import math
import os
import secrets
import time
from collections.abc import Callable
from typing import cast

# Establish deterministic CUDA policy before importing Torch.
# isort: off
from .bootstrap import establish_deterministic_cuda_environment

_ = establish_deterministic_cuda_environment()
# isort: on

import torch
from torch import Tensor, nn


def paired_real_to_complex(value: Tensor) -> Tensor:
    """Interpret adjacent real channels as complex values without copying."""
    if value.shape[-1] % 2:
        raise ValueError("paired-real tensor requires an even final dimension")
    return torch.view_as_complex(value.reshape(*value.shape[:-1], -1, 2).contiguous())


def complex_to_paired_real(value: Tensor) -> Tensor:
    """Flatten each complex final dimension back into adjacent real channels."""
    return torch.view_as_real(value).flatten(-2)


def floored_sqrt_from_squared_norm(squared_norm: Tensor, floor: float = 1e-8) -> Tensor:
    """Take a norm root with a finite zero subgradient.

    ``sqrt(x).clamp_min(floor)`` has a superficially safe forward value at
    ``x == 0`` but its backward path multiplies the clamp's zero derivative by
    the square root's infinite derivative, producing NaN. Flooring the squared
    quantity first is forward-equivalent and makes the apex gradient defined.
    """
    if floor <= 0.0 or not math.isfinite(floor):
        raise ValueError("norm floor must be finite and positive")
    return squared_norm.clamp_min(floor * floor).sqrt()


def unit_complex(value: Tensor) -> Tensor:
    """Return an exact unit phasor, choosing the identity at complex zero."""
    if not torch.is_complex(value):
        raise TypeError("unit phasor conversion requires a complex tensor")
    return unit_complex_from_angle(torch.angle(value))


def unit_complex_from_angle(angle: Tensor) -> Tensor:
    """Construct a unit phasor directly from a real angle tensor."""
    if torch.is_complex(angle):
        raise TypeError("unit phasor angle must be real")
    return torch.polar(torch.ones_like(angle), angle)


def bounded_unitary_turn(raw_pair: Tensor) -> Tensor:
    """Map two real controls to a smooth, exact unitary scalar rotation."""
    if torch.is_complex(raw_pair) or raw_pair.shape[-1] != 2:
        raise TypeError("bounded unitary turn requires a final real pair")
    angle = math.pi * torch.tanh(raw_pair[..., 0]) * torch.sigmoid(raw_pair[..., 1])
    return unit_complex_from_angle(angle)


def seed_torch(seed: int) -> None:
    """Narrow an imprecisely typed PyTorch API at the effect boundary."""
    manual_seed = cast(Callable[[int], torch.Generator], torch.manual_seed)  # pyright: ignore[reportUnknownMemberType]
    _ = manual_seed(seed)


def configure_deterministic_runtime() -> None:
    """Fail on nondeterministic operators instead of weakening replay."""
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.set_deterministic_debug_mode("error")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def deterministic_runtime_payload() -> dict[str, object]:
    return {
        "algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
        "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "debug_mode": torch.get_deterministic_debug_mode(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
    }


def backward_scalar(loss: Tensor) -> None:
    """Backpropagate one scalar loss through PyTorch's stub boundary."""
    if loss.ndim != 0:
        raise ValueError(f"expected scalar loss, got shape {tuple(loss.shape)}")
    backward = cast(Callable[[], None], loss.backward)  # pyright: ignore[reportUnknownMemberType]
    backward()


def step_optimizer(optimizer: torch.optim.Optimizer) -> None:
    """Take a closure-free optimizer step through PyTorch's stub boundary."""
    step = cast(Callable[[], object], optimizer.step)
    _ = step()


def synchronized_perf_counter(device: torch.device) -> float:
    """Read wall time after queued work on the measured device completes."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def initialize_projection(module: nn.Module) -> None:
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, std=0.02)


def trainable_parameter_count(module: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if parameter.requires_grad
    )


def fresh_root() -> str:
    return secrets.token_hex(32)


def derive_seed(root_hex: str, domain: str) -> int:
    root = bytes.fromhex(root_hex)
    digest = hashlib.sha3_256(
        b"phase-coordinate-transformer/v1\0" + domain.encode("utf-8") + b"\0" + root
    ).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def make_generator(device: torch.device, seed: int) -> torch.Generator:
    generator = torch.Generator(device=device.type)
    generator.manual_seed(seed)
    return generator
