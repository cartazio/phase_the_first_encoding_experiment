from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from torch import nn

TAU = 2.0 * math.pi


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass(frozen=True)
class CyclicPhaseCarrier:
    """Byte b -> several characters of the cyclic group Z/256Z.

    Each frequency k is an integer character
        chi_k(b) = exp(2 pi i k b / 256).
    Componentwise multiplication implements modular addition exactly;
    multiplication by conjugate implements modular subtraction.
    """

    frequencies: tuple[int, ...]

    def table_numpy(self, dtype=np.complex64) -> np.ndarray:
        b = np.arange(256, dtype=np.float64)[:, None]
        k = np.asarray(self.frequencies, dtype=np.float64)[None, :]
        return np.exp(1j * TAU * b * k / 256.0).astype(dtype)

    def table_torch_real(self, device: torch.device | str = "cpu") -> torch.Tensor:
        table = self.table_numpy(np.complex64)
        return torch.from_numpy(np.concatenate([table.real, table.imag], axis=1)).to(device)

    def decode_numpy(self, z: np.ndarray) -> np.ndarray:
        table = self.table_numpy(np.complex64)
        # Character correlation. Magnitude can carry emphasis, so no input normalization.
        score = np.real(z @ table.conj().T)
        return score.argmax(axis=-1).astype(np.int64)


@dataclass(frozen=True)
class CRTPhaseCarrier:
    """Integer n -> characters of Z/p_j Z for coprime moduli.

    The tuple is unique modulo product(primes). For bounded integer ranges smaller
    than that product, composition recovers ordinary sums/differences rather than
    only byte-mod-256 arithmetic.
    """

    primes: tuple[int, ...]

    @property
    def modulus(self) -> int:
        out = 1
        for p in self.primes:
            out *= p
        return out

    def encode_numpy(self, values: np.ndarray, dtype=np.complex64) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)[..., None]
        p = np.asarray(self.primes, dtype=np.float64)
        return np.exp(1j * TAU * values / p).astype(dtype)

    def decode_bounded_numpy(self, z: np.ndarray, lo: int, hi: int) -> np.ndarray:
        candidates = np.arange(lo, hi + 1, dtype=np.int64)
        table = self.encode_numpy(candidates)
        score = np.real(z @ table.conj().T)
        return candidates[score.argmax(axis=-1)]


def exact_algebra_checks(out_dir: Path) -> dict[str, float | int]:
    carrier = CyclicPhaseCarrier((1, 3, 5, 7, 11, 13, 17, 19))
    table = carrier.table_numpy()
    bytes_ = np.arange(256, dtype=np.int64)

    decoded = carrier.decode_numpy(table)
    identity_acc = float(np.mean(decoded == bytes_))

    a = np.repeat(bytes_, 256)
    b = np.tile(bytes_, 256)
    za = table[a]
    zb = table[b]
    add_pred = carrier.decode_numpy(za * zb)
    sub_pred = carrier.decode_numpy(za * np.conj(zb))
    add_true = (a + b) & 255
    sub_true = (a - b) & 255

    # Radius is independent emphasis. It should not affect byte decoding.
    rng = np.random.default_rng(20260803)
    radii = np.exp(rng.uniform(-8.0, 8.0, size=(256, 1))).astype(np.float32)
    emphasis_pred = carrier.decode_numpy(table * radii)

    crt = CRTPhaseCarrier((3, 5, 7, 11))
    if crt.modulus <= 510:
        raise AssertionError("CRT product must exceed maximum unsigned byte sum")
    zcrt = crt.encode_numpy(bytes_)
    crt_identity = crt.decode_bounded_numpy(zcrt, 0, 255)
    crt_sum = crt.decode_bounded_numpy(zcrt[a] * zcrt[b], 0, 510)
    crt_diff = crt.decode_bounded_numpy(zcrt[a] * np.conj(zcrt[b]), -255, 255)

    result = {
        "cyclic_identity_accuracy": identity_acc,
        "cyclic_all_pair_add_accuracy": float(np.mean(add_pred == add_true)),
        "cyclic_all_pair_sub_accuracy": float(np.mean(sub_pred == sub_true)),
        "cyclic_emphasis_invariance_accuracy": float(np.mean(emphasis_pred == bytes_)),
        "crt_modulus": crt.modulus,
        "crt_identity_accuracy": float(np.mean(crt_identity == bytes_)),
        "crt_all_pair_integer_sum_accuracy": float(np.mean(crt_sum == (a + b))),
        "crt_all_pair_signed_diff_accuracy": float(np.mean(crt_diff == (a - b))),
    }
    (out_dir / "exact_algebra.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def noise_robustness(out_dir: Path, trials: int = 100_000) -> list[dict[str, float | int | str]]:
    rng = np.random.default_rng(20260803)
    configs = {
        "one_phase": (1,),
        "four_harmonics": (1, 3, 5, 7),
        "eight_harmonics": (1, 3, 5, 7, 11, 13, 17, 19),
    }
    sigmas = (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
    rows: list[dict[str, float | int | str]] = []
    target = rng.integers(0, 256, size=trials, dtype=np.int64)
    for name, freqs in configs.items():
        carrier = CyclicPhaseCarrier(freqs)
        base = carrier.table_numpy()[target]
        for sigma in sigmas:
            angular_noise = rng.normal(0.0, sigma, size=base.shape)
            noisy = base * np.exp(1j * angular_noise).astype(np.complex64)
            pred = carrier.decode_numpy(noisy)
            rows.append({
                "carrier": name,
                "complex_width": len(freqs),
                "angle_noise_sigma": sigma,
                "accuracy": float(np.mean(pred == target)),
            })

    with (out_dir / "noise_robustness.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


class PhaseProductLinear(nn.Module):
    def __init__(self, phase_table_real: torch.Tensor):
        super().__init__()
        self.register_buffer("phase", phase_table_real)
        width = phase_table_real.shape[1] // 2
        self.width = width
        self.head = nn.Linear(2 * width, 256)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        xa = self.phase[a]
        xb = self.phase[b]
        ar, ai = xa[:, : self.width], xa[:, self.width :]
        br, bi = xb[:, : self.width], xb[:, self.width :]
        # Complex product: phase actually executes modular addition.
        re = ar * br - ai * bi
        im = ar * bi + ai * br
        return self.head(torch.cat([re, im], dim=-1))


class PhaseProductPrototype(nn.Module):
    """Analytic decoder: the class weights are the phase prototypes themselves."""
    def __init__(self, phase_table_real: torch.Tensor):
        super().__init__()
        self.register_buffer("phase", phase_table_real)
        self.width = phase_table_real.shape[1] // 2

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        xa = self.phase[a]
        xb = self.phase[b]
        ar, ai = xa[:, : self.width], xa[:, self.width :]
        br, bi = xb[:, : self.width], xb[:, self.width :]
        re = ar * br - ai * bi
        im = ar * bi + ai * br
        feature = torch.cat([re, im], dim=-1)
        return feature @ self.phase.T


class FixedPhaseConcatMLP(nn.Module):
    def __init__(self, phase_table_real: torch.Tensor, hidden: int = 96):
        super().__init__()
        self.register_buffer("phase", phase_table_real)
        width = phase_table_real.shape[1]
        self.net = nn.Sequential(
            nn.Linear(2 * width, hidden),
            nn.GELU(),
            nn.Linear(hidden, 256),
        )

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([self.phase[a], self.phase[b]], dim=-1))


class LearnedEmbeddingMLP(nn.Module):
    def __init__(self, width: int = 16, hidden: int = 96):
        super().__init__()
        self.embedding = nn.Embedding(256, width)
        self.net = nn.Sequential(
            nn.Linear(2 * width, hidden),
            nn.GELU(),
            nn.Linear(hidden, 256),
        )

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([self.embedding(a), self.embedding(b)], dim=-1))


class RandomProductLinear(nn.Module):
    def __init__(self, complex_width: int, seed: int):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        angle = TAU * torch.rand((256, complex_width), generator=g)
        phase = torch.cat([torch.cos(angle), torch.sin(angle)], dim=-1)
        self.register_buffer("phase", phase)
        self.width = complex_width
        self.head = nn.Linear(2 * complex_width, 256)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        xa = self.phase[a]
        xb = self.phase[b]
        ar, ai = xa[:, : self.width], xa[:, self.width :]
        br, bi = xb[:, : self.width], xb[:, self.width :]
        re = ar * br - ai * bi
        im = ar * bi + ai * br
        return self.head(torch.cat([re, im], dim=-1))


def make_pair_split(seed: int, train_fraction: float = 0.125) -> tuple[torch.Tensor, torch.Tensor]:
    pairs = torch.cartesian_prod(torch.arange(256), torch.arange(256))
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(pairs), generator=g)
    n_train = int(len(pairs) * train_fraction)
    return pairs[perm[:n_train]], pairs[perm[n_train:]]


@torch.no_grad()
def pair_accuracy(model: nn.Module, pairs: torch.Tensor, batch: int = 8192) -> float:
    correct = 0
    total = 0
    model.eval()
    for start in range(0, len(pairs), batch):
        p = pairs[start : start + batch]
        y = (p[:, 0] + p[:, 1]) & 255
        pred = model(p[:, 0], p[:, 1]).argmax(dim=-1)
        correct += int((pred == y).sum())
        total += len(p)
    return correct / total


def train_pair_model(
    name: str,
    model: nn.Module,
    train_pairs: torch.Tensor,
    test_pairs: torch.Tensor,
    seed: int,
    steps: int = 700,
    batch_size: int = 1024,
) -> dict[str, float | int | str]:
    set_seed(seed)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        return {
            "seed": seed,
            "model": name,
            "parameters": 0,
            "steps": 0,
            "train_pairs": len(train_pairs),
            "test_pairs": len(test_pairs),
            "train_accuracy": pair_accuracy(model, train_pairs),
            "unseen_pair_accuracy": pair_accuracy(model, test_pairs),
            "elapsed_seconds": 0.0,
        }
    model.train()
    opt = torch.optim.AdamW(trainable, lr=3e-3, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed + 991)
    start_time = time.perf_counter()
    for step in range(steps):
        idx = torch.randint(len(train_pairs), (batch_size,), generator=g)
        p = train_pairs[idx]
        target = (p[:, 0] + p[:, 1]) & 255
        logits = model(p[:, 0], p[:, 1])
        loss = nn.functional.cross_entropy(logits, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    elapsed = time.perf_counter() - start_time
    return {
        "seed": seed,
        "model": name,
        "parameters": sum(p.numel() for p in model.parameters()),
        "steps": steps,
        "train_pairs": len(train_pairs),
        "test_pairs": len(test_pairs),
        "train_accuracy": pair_accuracy(model, train_pairs),
        "unseen_pair_accuracy": pair_accuracy(model, test_pairs),
        "elapsed_seconds": elapsed,
    }


def pair_generalization(out_dir: Path, seeds: Sequence[int], steps: int) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    carrier = CyclicPhaseCarrier((1, 3, 5, 7, 11, 13, 17, 19))
    phase = carrier.table_torch_real()
    for seed in seeds:
        train_pairs, test_pairs = make_pair_split(seed)
        models: list[tuple[str, nn.Module]] = [
            ("phase_product_prototype", PhaseProductPrototype(phase)),
            ("phase_product_linear", PhaseProductLinear(phase)),
            ("fixed_phase_concat_mlp", FixedPhaseConcatMLP(phase)),
            ("learned_embedding_mlp", LearnedEmbeddingMLP(width=16)),
            ("random_code_product_linear", RandomProductLinear(8, seed + 10000)),
        ]
        for name, model in models:
            rows.append(train_pair_model(name, model, train_pairs, test_pairs, seed, steps=steps))

    fields = list(rows[0].keys())
    with (out_dir / "pair_generalization.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows


class PhaseDeltaContextModel(nn.Module):
    """Fixed phase byte carrier plus adjacent conjugate products.

    The raw carrier says which bytes are present.  The phase differences
    e(b_t) conj(e(b_{t-1})) encode signed modular byte deltas exactly.
    """
    def __init__(self, phase_table_real: torch.Tensor, context: int, hidden: int = 128):
        super().__init__()
        self.register_buffer("phase", phase_table_real)
        self.context = context
        self.complex_width = phase_table_real.shape[1] // 2
        input_width = context * 2 * self.complex_width + (context - 1) * 2 * self.complex_width
        self.net = nn.Sequential(
            nn.Linear(input_width, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 256),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.phase[x]
        re, im = e[..., : self.complex_width], e[..., self.complex_width :]
        # current * conjugate(previous)
        dr = re[:, 1:] * re[:, :-1] + im[:, 1:] * im[:, :-1]
        di = im[:, 1:] * re[:, :-1] - re[:, 1:] * im[:, :-1]
        feature = torch.cat([
            e.reshape(x.shape[0], -1),
            dr.reshape(x.shape[0], -1),
            di.reshape(x.shape[0], -1),
        ], dim=-1)
        return self.net(feature)


class ByteContextModel(nn.Module):
    def __init__(self, input_table: torch.Tensor | None, embed_width: int, context: int, hidden: int):
        super().__init__()
        self.context = context
        if input_table is None:
            self.embedding = nn.Embedding(256, embed_width)
            self.register_buffer("fixed_table", torch.empty(0), persistent=False)
        else:
            self.embedding = None
            self.register_buffer("fixed_table", input_table)
            embed_width = input_table.shape[1]
        self.net = nn.Sequential(
            nn.Linear(context * embed_width, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 256),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.embedding is None:
            e = self.fixed_table[x]
        else:
            e = self.embedding(x)
        return self.net(e.reshape(x.shape[0], -1))


def collect_corpus(repo_root: Path, max_bytes: int = 2_000_000) -> np.ndarray:
    pieces: list[bytes] = []
    total = 0
    suffixes = {".rs", ".md", ".toml", ".py", ".txt"}
    for path in sorted(repo_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        try:
            data = path.read_bytes()
        except OSError:
            continue
        if not data:
            continue
        remaining = max_bytes - total
        if remaining <= 0:
            break
        data = data[:remaining]
        pieces.append(data)
        total += len(data)
    if total < 100_000:
        raise RuntimeError(f"corpus too small: {total}")
    return np.frombuffer(b"\n".join(pieces), dtype=np.uint8).copy()


def sample_context_batch(data: torch.Tensor, context: int, batch: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(0, len(data) - context - 1, (batch,), generator=generator)
    offsets = torch.arange(context)
    x = data[starts[:, None] + offsets[None, :]]
    y = data[starts + context]
    return x.long(), y.long()


@torch.no_grad()
def eval_bpb(model: nn.Module, data: torch.Tensor, context: int, seed: int, batches: int = 40, batch: int = 512) -> float:
    model.eval()
    g = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(batches):
        x, y = sample_context_batch(data, context, batch, g)
        losses.append(float(nn.functional.cross_entropy(model(x), y)))
    return float(np.mean(losses) / math.log(2.0))


def byte_lm_smoke(out_dir: Path, repo_root: Path, seeds: Sequence[int], steps: int = 300) -> list[dict[str, float | int | str]]:
    raw = collect_corpus(repo_root)
    split = int(0.9 * len(raw))
    train_data = torch.from_numpy(raw[:split])
    val_data = torch.from_numpy(raw[split:])
    context = 16
    carrier = CyclicPhaseCarrier((1, 3, 5, 7, 11, 13, 17, 19))
    phase = carrier.table_torch_real()

    # Fixed random code is a control for "a fixed nonlearned embedding helped".
    g0 = torch.Generator().manual_seed(777)
    random_table = torch.randn((256, 16), generator=g0)
    random_table = random_table / random_table.norm(dim=-1, keepdim=True)

    rows: list[dict[str, float | int | str]] = []
    for seed in seeds:
        set_seed(seed)
        models = [
            ("learned_embedding", ByteContextModel(None, 16, context, 192)),
            ("fixed_phase_carrier", ByteContextModel(phase, 16, context, 192)),
            ("fixed_phase_plus_deltas", PhaseDeltaContextModel(phase, context, 128)),
            ("fixed_random_carrier", ByteContextModel(random_table, 16, context, 192)),
        ]
        for name, model in models:
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
            g = torch.Generator().manual_seed(seed + 31337)
            t0 = time.perf_counter()
            model.train()
            for _ in range(steps):
                x, y = sample_context_batch(train_data, context, 256, g)
                loss = nn.functional.cross_entropy(model(x), y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            elapsed = time.perf_counter() - t0
            rows.append({
                "seed": seed,
                "model": name,
                "parameters": sum(p.numel() for p in model.parameters()),
                "steps": steps,
                "train_seconds": elapsed,
                "validation_bits_per_byte": eval_bpb(model, val_data, context, seed + 9000),
                "corpus_bytes": len(raw),
            })

    with (out_dir / "byte_lm_smoke.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def coherence_confidence(out_dir: Path, trials: int = 200_000, witnesses: int = 12) -> list[dict[str, float | int]]:
    """Sum noisy byte witnesses; the resultant radius should measure agreement.

    Eight cyclic characters are accumulated independently.  Their mean normalized
    resultant magnitude is the confidence statistic; byte decoding uses the same
    character-correlation decoder as the exact carrier.
    """
    rng = np.random.default_rng(20260804)
    carrier = CyclicPhaseCarrier((1, 3, 5, 7, 11, 13, 17, 19))
    table = carrier.table_numpy()
    true_b = rng.integers(0, 256, size=trials, dtype=np.int64)
    signal_prob = rng.uniform(0.1, 1.0, size=trials)
    choose_signal = rng.random((trials, witnesses)) < signal_prob[:, None]
    observed = rng.integers(0, 256, size=(trials, witnesses), dtype=np.int64)
    observed = np.where(choose_signal, true_b[:, None], observed)
    base = table[observed]
    angular_noise = rng.normal(0.0, 0.03, size=base.shape)
    resultant = (base * np.exp(1j * angular_noise).astype(np.complex64)).sum(axis=1)
    coherence = np.mean(np.abs(resultant), axis=1) / witnesses
    pred = carrier.decode_numpy(resultant)
    correct = pred == true_b
    quantiles = np.quantile(coherence, np.linspace(0.0, 1.0, 11))
    rows: list[dict[str, float | int]] = []
    for i in range(10):
        lo, hi = quantiles[i], quantiles[i + 1]
        mask = (coherence >= lo) & (coherence <= hi if i == 9 else coherence < hi)
        rows.append({
            "decile": i + 1,
            "coherence_lo": float(lo),
            "coherence_hi": float(hi),
            "examples": int(mask.sum()),
            "accuracy": float(correct[mask].mean()),
            "mean_signal_fraction": float(choose_signal[mask].mean()),
        })
    with (out_dir / "coherence_confidence.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def write_summary(out_dir: Path, exact: dict, noise: list[dict], pairs: list[dict], lm: list[dict]) -> None:
    def group_mean(rows: list[dict], key: str, value: str) -> dict[str, float]:
        names = sorted({str(r[key]) for r in rows})
        return {name: float(np.mean([float(r[value]) for r in rows if str(r[key]) == name])) for name in names}

    pair_mean = group_mean(pairs, "model", "unseen_pair_accuracy")
    lm_mean = group_mean(lm, "model", "validation_bits_per_byte")
    robust = {
        str(r["carrier"]): float(r["accuracy"])
        for r in noise
        if abs(float(r["angle_noise_sigma"]) - 0.05) < 1e-12
    }
    summary = {
        "exact_algebra": exact,
        "mean_unseen_pair_accuracy": pair_mean,
        "noise_accuracy_at_sigma_0_05": robust,
        "mean_validation_bits_per_byte": lm_mean,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--pair-steps", type=int, default=2500)
    parser.add_argument("--lm-steps", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 41, 89])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(5, torch.get_num_threads()))

    exact = exact_algebra_checks(args.out)
    noise = noise_robustness(args.out)
    pairs = pair_generalization(args.out, args.seeds, args.pair_steps)
    lm = byte_lm_smoke(args.out, args.repo_root, args.seeds, args.lm_steps)
    coherence_confidence(args.out)
    write_summary(args.out, exact, noise, pairs, lm)
    print(json.dumps(json.loads((args.out / "summary.json").read_text()), indent=2))


if __name__ == "__main__":
    main()
