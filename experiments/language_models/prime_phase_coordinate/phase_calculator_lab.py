#!/usr/bin/env python3
"""Try to induce a modular-arithmetic calculator in a phase circuit.

Modular addition is the group law of the circle: ``c = a + b (mod p)`` is
rotation composition, and the classic grokking literature shows real
transformers eventually *invent* Fourier phases to compute it. A phase-native
model is born with that representation. This lab asks whether gradient
training actually finds the group algorithm when it is native, and whether it
finds it faster than a matched real-state control.

Protocol (classic grokking setup, both arms identical):

* task: ``(a, b) -> (a + b) mod p`` (optionally subtraction via an operator
  token), full ``p^2`` table split into train/validation by fraction;
* arms: ``phase`` is ``MicroPhaseLM`` with the fixed byte-bit codebook
  replaced by a **learned** angle embedding (the architecture is generic:
  nothing adds angles for the model); ``real`` is a parameter-matched
  ``QwenMicroLM``;
* identical seeds, batches, optimizer (AdamW with weight decay: grokking
  requires it), and evaluation schedule;
* after training, a harmonic census: for every embedding lane the circular
  correlation with every harmonic ``theta = 2 pi k a / p`` is measured. A
  lane that learned the group algorithm has purity near one at some harmonic
  ``k``; a lookup table has no harmonic structure. The real arm gets the
  analogous Fourier power census of its embedding matrix.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from attention_ablation_lab import (
    MicroConfig,
    MicroPhaseLM,
    QwenConfig,
    QwenMicroLM,
    parameter_count,
)
from compact_phase_qwen_screen import git_commit
from torch import Tensor, nn

TAU = 2.0 * math.pi


def build_table(p: int, *, subtraction: bool) -> tuple[Tensor, Tensor]:
    """All (a, b [, op]) rows and their answers. Tokens: 0..p-1 digits."""

    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    add_inputs = torch.stack((a, b), dim=1)
    add_targets = (a + b) % p
    if not subtraction:
        return add_inputs, add_targets
    add_op = torch.full((p * p, 1), p, dtype=torch.long)
    sub_op = torch.full((p * p, 1), p + 1, dtype=torch.long)
    inputs = torch.cat(
        (
            torch.cat((add_inputs, add_op), dim=1),
            torch.cat((torch.stack((a, b), dim=1), sub_op), dim=1),
        ),
        dim=0,
    )
    targets = torch.cat((add_targets, (a - b) % p), dim=0)
    return inputs, targets


def split_table(
    inputs: Tensor, targets: Tensor, *, train_fraction: float, seed: int
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    generator = torch.Generator().manual_seed(seed + 3)
    order = torch.randperm(inputs.shape[0], generator=generator)
    cut = int(train_fraction * inputs.shape[0])
    train_index, validation_index = order[:cut], order[cut:]
    return (
        inputs[train_index],
        targets[train_index],
        inputs[validation_index],
        targets[validation_index],
    )


def spectral_character_entropy(embedding_angles: Tensor, p: int) -> Tensor:
    """Differentiable entropy of per-lane power over nontrivial characters.

    Unit modulus fixes total spectral power (Parseval), so the only prior a
    penalty can express is allocation among characters; minimizing this
    entropy is irreducibility pressure toward a single nontrivial character,
    with the trivial k=0 bin excluded because a constant lane is the
    collapse mode, not a calculator lane.
    """

    rotor = torch.polar(torch.ones_like(embedding_angles[:p]), embedding_angles[:p])
    spectrum = torch.fft.fft(rotor, dim=0).abs().square()[1:]
    probabilities = spectrum / spectrum.sum(dim=0, keepdim=True).clamp_min(1e-12)
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=0)
    return entropy.mean()


def build_phase_arm(vocab: int, seed: int, *, init_spread: float = 0.1) -> MicroPhaseLM:
    torch.manual_seed(seed)
    config = MicroConfig(
        vocab=vocab,
        residual=31,
        layers=2,
        heads=5,
        phases_per_head=11,
        score_mode="real_rope",
    )
    model = MicroPhaseLM(config)
    # The lab's question is whether training discovers harmonic structure, so
    # the fixed byte-bit codebook becomes a learned angle embedding with an
    # uninformative small-angle initialization.
    del model.codebook
    generator = torch.Generator().manual_seed(seed + 5)
    initial = init_spread * torch.randn(vocab, config.residual, generator=generator)
    model.codebook = nn.Parameter(initial)
    for layer, block in enumerate(model.blocks):
        block.attn.position_gain.requires_grad_(False)
    return model


def build_real_arm(vocab: int, seed: int) -> QwenMicroLM:
    torch.manual_seed(seed + 1)
    return QwenMicroLM(
        vocab=vocab,
        config=QwenConfig(
            layers=2,
            model_width=44,
            query_heads=2,
            key_value_heads=1,
            vanilla_intermediate_size=160,
        ),
    )


@torch.no_grad()
def accuracy_and_loss(
    model: nn.Module, inputs: Tensor, targets: Tensor, batch: int
) -> tuple[float, float]:
    model.eval()
    correct = 0
    loss_sum = 0.0
    for start in range(0, inputs.shape[0], batch):
        block_inputs = inputs[start : start + batch]
        block_targets = targets[start : start + batch]
        logits, _ = model(block_inputs)
        final = logits[:, -1, :]
        loss_sum += float(
            F.cross_entropy(final, block_targets, reduction="sum")
        )
        correct += int((final.argmax(dim=-1) == block_targets).sum())
    model.train()
    return correct / inputs.shape[0], loss_sum / inputs.shape[0]


@torch.no_grad()
def harmonic_census(embedding_angles: Tensor, p: int) -> dict[str, object]:
    """Circular correlation of each lane with every harmonic of Z/p."""

    digits = torch.arange(p, dtype=torch.float32)
    lanes = embedding_angles[:p].float()
    records = []
    for lane in range(lanes.shape[1]):
        theta = lanes[:, lane]
        best_purity = 0.0
        best_harmonic = 0
        for harmonic in range(1, p):
            aligned = theta - TAU * harmonic * digits / p
            purity = float(
                torch.complex(aligned.cos(), aligned.sin()).mean().abs()
            )
            if purity > best_purity:
                best_purity = purity
                best_harmonic = harmonic
        residual_spread = float(
            torch.complex(theta.cos(), theta.sin()).mean().abs()
        )
        records.append(
            {
                "lane": lane,
                "best_harmonic": best_harmonic,
                "best_purity": best_purity,
                "zero_harmonic_concentration": residual_spread,
            }
        )
    purities = sorted(
        (record["best_purity"] for record in records), reverse=True
    )
    return {
        "lanes": records,
        "top_purities": purities[:8],
        "lanes_above_0p9": sum(1 for value in purities if value > 0.9),
        "lanes_above_0p7": sum(1 for value in purities if value > 0.7),
    }


@torch.no_grad()
def fourier_census(embedding: Tensor, p: int) -> dict[str, object]:
    """Fourier power concentration of a real embedding over the digit axis."""

    rows = embedding[:p].float()
    rows = rows - rows.mean(dim=0, keepdim=True)
    spectrum = torch.fft.rfft(rows, dim=0).abs().square()
    total = float(spectrum.sum())
    per_frequency = spectrum.sum(dim=1)
    order = torch.argsort(per_frequency, descending=True)
    top = [
        {
            "frequency": int(index),
            "power_fraction": float(per_frequency[index] / total),
        }
        for index in order[:8]
    ]
    return {
        "top_frequencies": top,
        "top4_power_fraction": float(
            per_frequency[order[:4]].sum() / total
        ),
    }


@torch.no_grad()
def quick_harmonic_summary(embedding_angles: Tensor, p: int) -> dict[str, float]:
    """Cheap in-training probe: best purity over all lanes and harmonics."""

    digits = torch.arange(p, dtype=torch.float32)
    lanes = embedding_angles[:p].float()
    harmonics = torch.arange(1, p, dtype=torch.float32)
    aligned = lanes[:, None, :] - (
        TAU / p
    ) * harmonics[None, :, None] * digits[:, None, None]
    purity = torch.complex(aligned.cos(), aligned.sin()).mean(dim=0).abs()
    best_per_lane = purity.max(dim=0).values
    return {
        "harmonic_purity_max": float(best_per_lane.max()),
        "harmonic_purity_mean": float(best_per_lane.mean()),
        "lanes_above_0p7": int((best_per_lane > 0.7).sum()),
    }


def train_arm(
    arm: str,
    model: nn.Module,
    data: tuple[Tensor, Tensor, Tensor, Tensor],
    *,
    steps: int,
    batch: int,
    learning_rate: float,
    weight_decay: float,
    evaluate_every: int,
    seed: int,
    stop_at_validation_accuracy: float,
    modulus: int | None = None,
    angle_weight_decay: float | None = None,
    spectral_prior: float = 0.0,
    angle_jitter: float = 0.0,
    angle_grid_bits: int | None = None,
) -> dict[str, object]:
    train_inputs, train_targets, validation_inputs, validation_targets = data
    # Weight decay on angle coordinates pulls toward the basepoint, which is
    # not a simplicity prior on a compact manifold; the angle embedding gets
    # its own decay knob so the Euclidean grokking pressure can be applied to
    # the Euclidean maps only.
    angle_parameters = []
    if angle_weight_decay is not None and hasattr(model, "codebook"):
        codebook = model.codebook
        if isinstance(codebook, nn.Parameter):
            angle_parameters = [codebook]
    euclidean_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
        and all(parameter is not angle for angle in angle_parameters)
    ]
    groups: list[dict[str, object]] = [
        {"params": euclidean_parameters, "weight_decay": weight_decay}
    ]
    if angle_parameters:
        groups.append(
            {"params": angle_parameters, "weight_decay": angle_weight_decay}
        )
    optimizer = torch.optim.AdamW(
        groups,
        lr=learning_rate,
        betas=(0.9, 0.98),
    )
    generator = torch.Generator().manual_seed(seed + 7)
    jitter_generator = torch.Generator().manual_seed(seed + 13)
    grid_residual = (
        torch.zeros_like(model.codebook)
        if angle_grid_bits is not None and hasattr(model, "codebook")
        else None
    )
    curve: list[dict[str, float | int]] = []
    solved_step: int | None = None
    started = time.perf_counter()
    for step in range(1, steps + 1):
        picks = torch.randint(
            0, train_inputs.shape[0], (batch,), generator=generator
        )
        logits, _ = model(train_inputs[picks])
        loss = F.cross_entropy(logits[:, -1, :], train_targets[picks])
        if spectral_prior > 0.0 and modulus is not None:
            loss = loss + spectral_prior * spectral_character_entropy(
                model.codebook, modulus
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if angle_grid_bits is not None and hasattr(model, "codebook"):
            # Keep the message on a finite root-of-unity grid with sigma-delta
            # error feedback: the learned point is always exactly on the grid,
            # while the unrepresentable remainder is carried forward so slow
            # drift is not lost. Cell width TAU / 2**b is the error-correction
            # margin any later noise must stay inside.
            with torch.no_grad():
                step_size = TAU / (1 << angle_grid_bits)
                target = model.codebook + grid_residual
                snapped = torch.round(target / step_size) * step_size
                grid_residual = target - snapped
                model.codebook.copy_(snapped)
        if angle_jitter > 0.0 and hasattr(model, "codebook"):
            # Thermal relaxation on the torus: wrapped Gaussian jitter,
            # linearly annealed to zero, keeps the memorization attractor
            # soft while the spectral prior organizes lanes. Compactness
            # bounds every excursion, so heat cannot diverge.
            with torch.no_grad():
                temperature = angle_jitter * max(0.0, 1.0 - step / steps)
                model.codebook.add_(
                    temperature * torch.randn(
                        model.codebook.shape, generator=jitter_generator
                    )
                )
        if step % evaluate_every == 0 or step == steps:
            train_accuracy, train_loss = accuracy_and_loss(
                model, train_inputs, train_targets, 4096
            )
            validation_accuracy, validation_loss = accuracy_and_loss(
                model, validation_inputs, validation_targets, 4096
            )
            point: dict[str, float | int] = {
                "step": step,
                "train_accuracy": train_accuracy,
                "train_loss": train_loss,
                "validation_accuracy": validation_accuracy,
                "validation_loss": validation_loss,
            }
            if arm == "phase" and modulus is not None:
                point.update(
                    quick_harmonic_summary(
                        model.codebook.detach(), modulus
                    )
                )
            curve.append(point)
            if (
                solved_step is None
                and validation_accuracy >= stop_at_validation_accuracy
            ):
                solved_step = step
                break
    return {
        "kind": "calculator_arm",
        "arm": arm,
        "trainable_parameters": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
        "stored_parameters_total": parameter_count(model),
        "solved_step": solved_step,
        "seconds": time.perf_counter() - started,
        "curve": curve,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modulus", type=int, default=97)
    parser.add_argument("--subtraction", action="store_true")
    parser.add_argument("--train-fraction", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--spectral-prior", type=float, default=0.0)
    parser.add_argument("--angle-jitter", type=float, default=0.0)
    parser.add_argument("--angle-grid-bits", type=int, default=None)
    parser.add_argument("--init-spread", type=float, default=0.1)
    parser.add_argument(
        "--arm", choices=("phase", "real", "both"), default="both"
    )
    parser.add_argument(
        "--angle-weight-decay",
        type=float,
        default=None,
        help=(
            "separate weight decay for the phase arm's angle embedding; "
            "unset keeps the global decay on every parameter"
        ),
    )
    parser.add_argument("--evaluate-every", type=int, default=25)
    parser.add_argument("--seed", type=int, action="append", required=True)
    parser.add_argument("--solve-threshold", type=float, default=0.999)
    parser.add_argument("--threads", type=int, default=1)
    arguments = parser.parse_args()
    torch.set_num_threads(max(1, arguments.threads))

    vocab = arguments.modulus + (2 if arguments.subtraction else 0)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("w", encoding="utf-8") as sink:
        header = {
            "kind": "header",
            "modulus": arguments.modulus,
            "subtraction": arguments.subtraction,
            "train_fraction": arguments.train_fraction,
            "steps": arguments.steps,
            "batch": arguments.batch,
            "learning_rate": arguments.learning_rate,
            "weight_decay": arguments.weight_decay,
            "solve_threshold": arguments.solve_threshold,
            "seeds": arguments.seed,
            "torch_version": torch.__version__,
            "git_commit": git_commit(),
        }
        sink.write(json.dumps(header, sort_keys=True) + "\n")
        print(json.dumps(header, sort_keys=True), flush=True)
        for seed in arguments.seed:
            table = build_table(
                arguments.modulus, subtraction=arguments.subtraction
            )
            data = split_table(
                *table, train_fraction=arguments.train_fraction, seed=seed
            )
            arms = ("phase", "real") if arguments.arm == "both" else (arguments.arm,)
            for arm in arms:
                if arm == "phase":
                    model: nn.Module = build_phase_arm(
                        vocab, seed, init_spread=arguments.init_spread
                    )
                else:
                    model = build_real_arm(vocab, seed)
                record = train_arm(
                    arm,
                    model,
                    data,
                    steps=arguments.steps,
                    batch=arguments.batch,
                    learning_rate=arguments.learning_rate,
                    weight_decay=arguments.weight_decay,
                    evaluate_every=arguments.evaluate_every,
                    seed=seed,
                    stop_at_validation_accuracy=arguments.solve_threshold,
                    modulus=arguments.modulus,
                    angle_weight_decay=(
                        arguments.angle_weight_decay if arm == "phase" else None
                    ),
                    spectral_prior=(
                        arguments.spectral_prior if arm == "phase" else 0.0
                    ),
                    angle_jitter=(
                        arguments.angle_jitter if arm == "phase" else 0.0
                    ),
                    angle_grid_bits=(
                        arguments.angle_grid_bits if arm == "phase" else None
                    ),
                )
                record["seed"] = seed
                if arm == "phase":
                    record["harmonic_census"] = harmonic_census(
                        model.codebook.detach(), arguments.modulus
                    )
                else:
                    record["fourier_census"] = fourier_census(
                        model.byte_embedding.weight.detach()
                        if hasattr(model, "byte_embedding")
                        else next(
                            module
                            for module in model.modules()
                            if isinstance(module, nn.Embedding)
                        ).weight.detach(),
                        arguments.modulus,
                    )
                sink.write(json.dumps(record, sort_keys=True) + "\n")
                sink.flush()
                summary = {
                    "arm": arm,
                    "seed": seed,
                    "params": record["trainable_parameters"],
                    "solved_step": record["solved_step"],
                    "final_validation_accuracy": record["curve"][-1][
                        "validation_accuracy"
                    ],
                }
                print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
