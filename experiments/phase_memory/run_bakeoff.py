from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from phase_memory_cells import (
    AmplitudePhaseMemory,
    ComplexBilinearMemory,
    PhaseLocalHybrid,
    RealLinearMemory,
    logits_from_complex,
    normalized_complex_mse,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def all_roles(p: int, modulus: int, device: torch.device) -> Tensor:
    grids = torch.meshgrid(*[torch.arange(modulus, device=device) for _ in range(p)], indexing="ij")
    return torch.stack(grids, dim=-1).reshape(-1, p)


def role_one_hot(role: Tensor, modulus: int) -> Tensor:
    # [*,P] -> [*,P*M], exactly P active coordinates.
    return F.one_hot(role.long(), num_classes=modulus).to(torch.float32).flatten(-2)


def character(role: Tensor, freq: Tensor, modulus: int) -> Tensor:
    angle = 2.0 * math.pi * (role.to(torch.float32) * freq).sum(dim=-1) / modulus
    return torch.polar(torch.ones_like(angle), angle)


def split_roles(roles: Tensor, modulus: int) -> tuple[Tensor, Tensor]:
    # A compositional holdout: every coordinate value remains represented in
    # train, but one quarter of cross-coordinate combinations is withheld.
    checksum = roles.sum(dim=-1).remainder(modulus)
    test_mask = checksum.remainder(4).eq(0)
    return roles[~test_mask], roles[test_mask]


def sample_relation_batch(
    *,
    batch: int,
    writes: int,
    value_width: int,
    role_pool: Tensor,
    query_pool: Tensor,
    modulus: int,
    freq: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    device = role_pool.device
    wr = role_pool[torch.randint(role_pool.shape[0], (batch, writes), device=device)]
    qr = query_pool[torch.randint(query_pool.shape[0], (batch,), device=device)]
    cls = torch.randint(value_width, (batch, writes), device=device)
    values = F.one_hot(cls, num_classes=value_width).to(torch.float32)
    gamma_q = character(qr, freq, modulus)
    gamma_k = character(wr, freq, modulus)
    coeff = gamma_q[:, None] * gamma_k.conj()
    target = torch.einsum("bt,btv->bv", coeff, values.to(coeff.dtype)) / math.sqrt(writes)
    return role_one_hot(wr, modulus), values / math.sqrt(writes), role_one_hot(qr, modulus), target


def make_model(name: str, role_width: int, address_scalars: int, value_width: int, local_window: int):
    if address_scalars % 2:
        raise ValueError("address_scalars must be even")
    d = address_scalars // 2
    if name == "real_linear":
        # Three projections make this baseline slightly parameter-richer than
        # the complex variants. We report exact counts rather than pretending.
        return RealLinearMemory(role_width, address_scalars, value_width)
    if name == "complex_raw":
        return ComplexBilinearMemory(role_width, d, value_width)
    if name == "amp_phase":
        return AmplitudePhaseMemory(role_width, d, value_width)
    if name == "phase_local":
        return PhaseLocalHybrid(role_width, d, value_width, local_window)
    raise ValueError(name)


def evaluate_relation(
    model,
    *,
    batches: int,
    batch_size: int,
    writes: int,
    value_width: int,
    role_pool: Tensor,
    query_pool: Tensor,
    modulus: int,
    freq: Tensor,
) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in range(batches):
            wr, values, qr, target = sample_relation_batch(
                batch=batch_size,
                writes=writes,
                value_width=value_width,
                role_pool=role_pool,
                query_pool=query_pool,
                modulus=modulus,
                freq=freq,
            )
            pred = model(wr, values, qr)
            losses.append(float(normalized_complex_mse(pred, target)))
    return float(np.mean(losses))


def train_relation(args, out_dir: Path) -> list[dict]:
    device = torch.device(args.device)
    p, m = args.role_factors, args.modulus
    roles = all_roles(p, m, device)
    train_roles, test_roles = split_roles(roles, m)
    role_width = p * m
    freq = torch.tensor(args.character_frequency, device=device, dtype=torch.float32)
    if freq.numel() != p:
        raise ValueError("character_frequency length must equal role_factors")

    rows = []
    for seed in args.seeds:
        for name in args.models:
            set_seed(seed)
            model = make_model(name, role_width, args.address_scalars, args.value_width, args.local_window).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            t0 = time.perf_counter()
            last = float("nan")
            for step in range(args.relation_steps):
                model.train()
                wr, values, qr, target = sample_relation_batch(
                    batch=args.batch_size,
                    writes=args.train_writes,
                    value_width=args.value_width,
                    role_pool=train_roles,
                    query_pool=train_roles,
                    modulus=m,
                    freq=freq,
                )
                pred = model(wr, values, qr)
                loss = normalized_complex_mse(pred, target)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
                last = float(loss.detach())
            elapsed = time.perf_counter() - t0
            budget = model.budget()
            for split, write_count, role_pool, query_pool in [
                ("train_roles_in_horizon", args.train_writes, train_roles, train_roles),
                ("heldout_roles_in_horizon", args.train_writes, test_roles, test_roles),
                ("heldout_roles_long_horizon", args.test_writes, test_roles, test_roles),
                ("cross_roles_long_horizon", args.test_writes, train_roles, test_roles),
            ]:
                nmse = evaluate_relation(
                    model,
                    batches=args.eval_batches,
                    batch_size=args.batch_size,
                    writes=write_count,
                    value_width=args.value_width,
                    role_pool=role_pool,
                    query_pool=query_pool,
                    modulus=m,
                    freq=freq,
                )
                rows.append(
                    {
                        "experiment": "relation_sum",
                        "model": name,
                        "seed": seed,
                        "split": split,
                        "writes": write_count,
                        "normalized_mse": nmse,
                        "last_train_loss": last,
                        "train_seconds": elapsed,
                        **asdict(budget),
                    }
                )
            torch.save(model.state_dict(), out_dir / f"relation_{name}_seed{seed}.pt")
    return rows


def sample_latest_batch(
    *,
    batch: int,
    writes: int,
    value_width: int,
    role_pool: Tensor,
    modulus: int,
    collision_probability: float,
    local_window: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    del local_window  # The queried overwrite is always the final write.
    device = role_pool.device
    wr = role_pool[torch.randint(role_pool.shape[0], (batch, writes), device=device)].clone()
    cls = torch.randint(value_width, (batch, writes), device=device)
    qr = role_pool[torch.randint(role_pool.shape[0], (batch,), device=device)]

    # The final event is the authoritative overwrite. Earlier occurrences of
    # the same role are injected independently. This keeps the target exact,
    # makes the collision count explicit, and avoids a Python loop in the hot
    # training generator.
    collision_mask = torch.rand(batch, writes - 1, device=device) < collision_probability
    wr[:, :-1] = torch.where(collision_mask[..., None], qr[:, None, :], wr[:, :-1])
    wr[:, -1] = qr
    target = cls[:, -1]
    collision_count = (wr == qr[:, None, :]).all(dim=-1).sum(dim=-1)
    values = F.one_hot(cls, num_classes=value_width).to(torch.float32)
    return role_one_hot(wr, modulus), values, role_one_hot(qr, modulus), target, collision_count


def eval_latest(model, args, role_pool: Tensor, collision_probability: float) -> dict:
    model.eval()
    correct = 0
    total = 0
    by_collision: dict[int, list[int]] = {}
    with torch.no_grad():
        for _ in range(args.eval_batches):
            wr, values, qr, target, counts = sample_latest_batch(
                batch=args.batch_size,
                writes=args.latest_writes,
                value_width=args.value_width,
                role_pool=role_pool,
                modulus=args.modulus,
                collision_probability=collision_probability,
                local_window=args.local_window,
            )
            logits = logits_from_complex(model(wr, values, qr))
            pred = logits.argmax(dim=-1)
            hits = pred.eq(target)
            correct += int(hits.sum())
            total += target.numel()
            for count, hit in zip(counts.tolist(), hits.tolist()):
                a = by_collision.setdefault(count, [0, 0])
                a[0] += int(hit)
                a[1] += 1
    return {
        "accuracy": correct / total,
        "by_collision": {str(k): v[0] / v[1] for k, v in sorted(by_collision.items())},
    }


def train_latest(args, out_dir: Path) -> list[dict]:
    device = torch.device(args.device)
    roles = all_roles(args.role_factors, args.modulus, device)
    train_roles, test_roles = split_roles(roles, args.modulus)
    role_width = args.role_factors * args.modulus
    rows = []
    for seed in args.seeds:
        for name in args.models:
            set_seed(seed + 10000)
            model = make_model(name, role_width, args.address_scalars, args.value_width, args.local_window).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            t0 = time.perf_counter()
            for _ in range(args.latest_steps):
                model.train()
                wr, values, qr, target, _ = sample_latest_batch(
                    batch=args.batch_size,
                    writes=args.latest_writes,
                    value_width=args.value_width,
                    role_pool=train_roles,
                    modulus=args.modulus,
                    collision_probability=args.train_collision_probability,
                    local_window=args.local_window,
                )
                logits = logits_from_complex(model(wr, values, qr))
                loss = F.cross_entropy(logits, target)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
            elapsed = time.perf_counter() - t0
            budget = model.budget()
            for split, pool in [("train_roles", train_roles), ("heldout_roles", test_roles)]:
                for cp in args.eval_collision_probabilities:
                    result = eval_latest(model, args, pool, cp)
                    rows.append(
                        {
                            "experiment": "latest_collision",
                            "model": name,
                            "seed": seed,
                            "split": split,
                            "collision_probability": cp,
                            "accuracy": result["accuracy"],
                            "by_collision_json": json.dumps(result["by_collision"], sort_keys=True),
                            "train_seconds": elapsed,
                            **asdict(budget),
                        }
                    )
            torch.save(model.state_dict(), out_dir / f"latest_{name}_seed{seed}.pt")
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/phase_memory"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 47])
    p.add_argument("--models", nargs="+", default=["real_linear", "complex_raw", "amp_phase", "phase_local"])
    p.add_argument("--role-factors", type=int, default=3)
    p.add_argument("--modulus", type=int, default=8)
    p.add_argument("--character-frequency", type=int, nargs="+", default=[1, 3, 5])
    p.add_argument("--address-scalars", type=int, default=32)
    p.add_argument("--value-width", type=int, default=8)
    p.add_argument("--local-window", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--relation-steps", type=int, default=700)
    p.add_argument("--train-writes", type=int, default=8)
    p.add_argument("--test-writes", type=int, default=32)
    p.add_argument("--latest-steps", type=int, default=500)
    p.add_argument("--latest-writes", type=int, default=24)
    p.add_argument("--train-collision-probability", type=float, default=0.15)
    p.add_argument("--eval-collision-probabilities", type=float, nargs="+", default=[0.0, 0.1, 0.25, 0.5])
    p.add_argument("--eval-batches", type=int, default=30)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = vars(args).copy()
    metadata["out"] = str(metadata["out"])
    metadata["torch_version"] = torch.__version__
    metadata["started_unix"] = time.time()
    (args.out / "config.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))

    relation = train_relation(args, args.out) if args.relation_steps > 0 else []
    if relation:
        write_csv(args.out / "relation_results.csv", relation)
    latest = train_latest(args, args.out) if args.latest_steps > 0 else []
    if latest:
        write_csv(args.out / "latest_results.csv", latest)
    print(json.dumps({"relation_rows": len(relation), "latest_rows": len(latest)}, indent=2))


if __name__ == "__main__":
    main()
