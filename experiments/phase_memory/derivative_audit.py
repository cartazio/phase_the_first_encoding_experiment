from __future__ import annotations

import csv
import json
import math
import statistics
import time
from pathlib import Path

import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from phase_memory_cells import (
    AmplitudePhaseMemory,
    ComplexBilinearMemory,
    PhaseLocalHybrid,
    RealLinearMemory,
    normalized_complex_mse,
)
from run_bakeoff import all_roles, character, role_one_hot, sample_relation_batch, split_roles


def real_parameter_vector(model: torch.nn.Module) -> torch.Tensor:
    if any(p.is_complex() for p in model.parameters()):
        raise ValueError("audit expects real-valued parameter storage")
    return parameters_to_vector(model.parameters())


def set_parameters(model: torch.nn.Module, vec: torch.Tensor) -> None:
    vector_to_parameters(vec, model.parameters())


def loss_value(model, batch) -> torch.Tensor:
    wr, values, qr, target = batch
    return normalized_complex_mse(model(wr, values, qr), target)


def gradient_vector(model, batch, *, create_graph: bool) -> torch.Tensor:
    loss = loss_value(model, batch)
    grads = torch.autograd.grad(loss, tuple(model.parameters()), create_graph=create_graph)
    return torch.cat([g.reshape(-1) for g in grads])


def timed(fn, reps: int = 15, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    xs = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        xs.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(xs)


def audit_one(name: str, model, batch, eps: float = 1e-2) -> dict:
    model.train()
    theta = real_parameter_vector(model).detach().clone()
    gen = torch.Generator().manual_seed(10101)
    direction = torch.randn(theta.shape, generator=gen)
    direction /= direction.norm()

    set_parameters(model, theta)
    grad = gradient_vector(model, batch, create_graph=False).detach()
    directional_autograd = float(torch.dot(grad, direction))

    with torch.no_grad():
        set_parameters(model, theta + eps * direction)
        lp = float(loss_value(model, batch))
        set_parameters(model, theta - eps * direction)
        lm = float(loss_value(model, batch))
        set_parameters(model, theta)
    directional_fd = (lp - lm) / (2.0 * eps)
    directional_rel = abs(directional_autograd - directional_fd) / max(
        1e-6, abs(directional_autograd), abs(directional_fd)
    )

    set_parameters(model, theta)
    grad_graph = gradient_vector(model, batch, create_graph=True)
    hvp = torch.autograd.grad(torch.dot(grad_graph, direction), tuple(model.parameters()))
    hvp_vec = torch.cat([h.reshape(-1) for h in hvp]).detach()

    set_parameters(model, theta + eps * direction)
    gp = gradient_vector(model, batch, create_graph=False).detach()
    set_parameters(model, theta - eps * direction)
    gm = gradient_vector(model, batch, create_graph=False).detach()
    set_parameters(model, theta)
    hvp_fd = (gp - gm) / (2.0 * eps)
    hvp_rel = float((hvp_vec - hvp_fd).norm() / hvp_fd.norm().clamp_min(1e-6))

    def fwd():
        with torch.no_grad():
            y = model(batch[0], batch[1], batch[2])
            _ = float(y.real.sum())

    def bwd():
        model.zero_grad(set_to_none=True)
        loss_value(model, batch).backward()

    def second():
        model.zero_grad(set_to_none=True)
        g = gradient_vector(model, batch, create_graph=True)
        hs = torch.autograd.grad(torch.dot(g, direction), tuple(model.parameters()))
        _ = float(sum(x.square().sum() for x in hs))

    forward_us = timed(fwd)
    backward_us = timed(bwd)
    hvp_us = timed(second, reps=9, warmup=2)

    return {
        "model": name,
        "real_parameter_scalars": theta.numel(),
        "directional_autograd": directional_autograd,
        "directional_finite_difference": directional_fd,
        "directional_relative_error": directional_rel,
        "hvp_relative_error": hvp_rel,
        "forward_median_us": forward_us,
        "forward_backward_median_us": backward_us,
        "hvp_median_us": hvp_us,
        "backward_over_forward": backward_us / forward_us,
        "hvp_over_forward": hvp_us / forward_us,
    }


def main() -> None:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(404)
    p, modulus, value_width = 3, 8, 8
    roles = all_roles(p, modulus, torch.device("cpu"))
    train_roles, _ = split_roles(roles, modulus)
    freq = torch.tensor([1.0, 3.0, 5.0])
    batch = sample_relation_batch(
        batch=16,
        writes=5,
        value_width=value_width,
        role_pool=train_roles,
        query_pool=train_roles,
        modulus=modulus,
        freq=freq,
    )
    role_width = p * modulus
    models = {
        "real_linear": RealLinearMemory(role_width, 32, value_width),
        "complex_raw": ComplexBilinearMemory(role_width, 16, value_width),
        "amp_phase": AmplitudePhaseMemory(role_width, 16, value_width),
        "phase_local": PhaseLocalHybrid(role_width, 16, value_width, 8),
    }
    rows = [audit_one(name, model, batch) for name, model in models.items()]
    out = Path("results/phase_memory_final")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "derivative_audit.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    (out / "derivative_audit.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))
    for row in rows:
        if row["directional_relative_error"] > 2e-2 or row["hvp_relative_error"] > 2e-2:
            raise SystemExit(f"derivative audit failed for {row['model']}: {row}")


if __name__ == "__main__":
    main()
