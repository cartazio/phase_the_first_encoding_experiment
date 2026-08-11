#!/usr/bin/env python3
"""CPU thread-parity canary for the target-matched harness shapes.

at::parallel_for engages intra-op threading only above its 32,768-element
grain size, so a kernel whose chunk-offset math assumes divisible dimensions
is correct single-threaded and corrupts exactly in the
{non-power-of-two dims, buffer > 32k elements, threads > 1} cell — the same
off-the-fast-path family as the Inductor reshape-layout bug preserved next to
this file. This canary runs seeded forward+backward passes over the harness's
actual shapes at 1 thread and at N threads in separate subprocesses (intra-op
thread count cannot be raised after parallel work has run) and compares
gradients. Reduction-order differences are legitimate at ~1e-7 relative;
corruption is gross. Threshold: 1e-5 relative.

Author: Carter Schonwald
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from torch import Tensor

Fingerprint = dict[str, list[float]]


def gradient_fingerprint(threads: int) -> Fingerprint:
    import torch

    torch.set_num_threads(threads)
    torch.manual_seed(20260810)
    fingerprints: Fingerprint = {}

    # Shapes drawn from targetmatched_compact_harness: batch 16, context 128,
    # width 64, SwiGLU hidden 192 (non-pow2), gate 384 (non-pow2), and the
    # phase head's (batch, context, 256, angles) distance tensor with
    # angles = 24 (non-pow2). All activation buffers exceed 32,768 elements.
    cases: dict[str, Callable[[], list[float]]] = {
        "swiglu_192": lambda: _swiglu(16, 128, 64, 192),
        "distance_24": lambda: _distance(16, 128, 24),
        "linear_384": lambda: _linear(16, 128, 64, 384),
    }
    for name, build in cases.items():
        fingerprints[name] = build()
    return fingerprints


def _swiglu(batch: int, length: int, width: int, hidden: int) -> list[float]:
    import torch
    import torch.nn.functional as F

    gate_value = torch.randn(width, 2 * hidden, requires_grad=True)
    out = torch.randn(hidden, width, requires_grad=True)
    x = torch.randn(batch, length, width)
    gate, value = (x @ gate_value).chunk(2, dim=-1)
    y = (F.silu(gate) * value) @ out
    y.square().mean().backward()
    assert gate_value.grad is not None and out.grad is not None
    return [float(gate_value.grad.abs().sum()), float(out.grad.abs().sum())]


def _distance(batch: int, length: int, angles: int) -> list[float]:
    import torch

    readout = torch.randn(batch, length, angles, requires_grad=True)
    codebook = torch.randn(256, angles, requires_grad=True)
    delta = torch.remainder(
        torch.abs(readout[..., None, :] - codebook), math.tau
    )
    arc = torch.minimum(delta, math.tau - delta)
    ray = torch.minimum(arc, math.pi - arc)
    joint = cast("Tensor", torch.linalg.vector_norm(ray, dim=-1))
    joint.mean().backward()
    assert readout.grad is not None and codebook.grad is not None
    return [float(readout.grad.abs().sum()), float(codebook.grad.abs().sum())]


def _linear(batch: int, length: int, width: int, out_features: int) -> list[float]:
    import torch

    weight = torch.randn(out_features, width, requires_grad=True)
    x = torch.randn(batch, length, width)
    y = torch.nn.functional.linear(x, weight)
    y.square().mean().backward()
    assert weight.grad is not None
    return [float(weight.grad.abs().sum())]


def main() -> None:
    if len(sys.argv) == 2:
        # Subprocess mode: emit fingerprints for the requested thread count.
        print(json.dumps(gradient_fingerprint(int(sys.argv[1]))))
        return
    results: dict[int, Fingerprint] = {}
    for threads in (1, 4):
        proc = subprocess.run(
            [sys.executable, __file__, str(threads)],
            capture_output=True,
            text=True,
            check=True,
        )
        results[threads] = cast(
            Fingerprint, json.loads(proc.stdout.strip().splitlines()[-1])
        )
    worst = 0.0
    for case in results[1]:
        for a, b in zip(results[1][case], results[4][case]):
            rel = abs(a - b) / max(abs(a), 1e-12)
            worst = max(worst, rel)
            print(f"{case:14s} t1={a:.10g} t4={b:.10g} rel={rel:.3g}")
    if worst > 1.0e-5:
        raise SystemExit(f"THREAD PARITY FAILURE: worst relative diff {worst:.3g}")
    print(f"thread parity OK: worst relative diff {worst:.3g}")


if __name__ == "__main__":
    main()
