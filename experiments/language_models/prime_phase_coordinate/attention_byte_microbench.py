#!/usr/bin/env python3
"""~100k parameter CPU byte-LM bench for Prime-style attention ablations.

Uses the bundled prose corpus but intentionally strips away semantic-coordinate
facts and the eight-angle Prime decoder. The point is to compare attention/state
mechanics with an ordinary 256-way categorical readout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from attention_ablation_lab import (
    MicroConfig,
    MicroPhaseLM,
    QwenMicroLM,
    RealTransformerLM,
    parameter_count,
)
from attention_ablation_lab import (
    QwenConfig as QwenMicroConfig,
)
from torch import nn

LEARNING_RATE = 2e-3


def corpus_sha3_12(path: Path) -> str:
    return hashlib.sha3_256(path.read_bytes()).hexdigest()[:12]


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def batch_from(
    data: torch.Tensor, starts: torch.Tensor, length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    offset = torch.arange(length + 1)
    window = data[starts[:, None] + offset[None]]
    return window[:, :-1], window[:, 1:]


def train_variant(
    name: str, steps: int, batch: int, length: int, seed: int, corpus: torch.Tensor
) -> dict[str, object]:
    torch.manual_seed(seed)
    base = MicroConfig(vocab=256, seed=seed)
    if name == "phase_original":
        model: nn.Module = MicroPhaseLM(base)
    elif name == "phase_first_chord_rms":
        model = MicroPhaseLM(replace(base, first_layer_observation="chord_rms"))
    elif name == "phase_first_carrier_fanout":
        model = MicroPhaseLM(replace(base, first_carrier_fanout=True))
    elif name == "phase_carrier_round_robin":
        model = MicroPhaseLM(replace(base, carrier_round_robin=True))
    elif name == "phase_character_pos":
        model = MicroPhaseLM(replace(base, position="characters"))
    elif name == "phase_root_character_pos":
        model = MicroPhaseLM(replace(base, position="root_characters"))
    elif name == "phase_rope_clocks":
        model = MicroPhaseLM(replace(base, position="rope_clocks"))
    elif name == "phase_gated_broadcast":
        model = MicroPhaseLM(replace(base, position="gated_broadcast"))
    elif name == "phase_no_pos":
        model = MicroPhaseLM(replace(base, position="none"))
    elif name == "phase_turnQK":
        model = MicroPhaseLM(replace(base, qk_carrier="turns_only"))
    elif name == "phase_realV":
        model = MicroPhaseLM(replace(base, values="real"))
    elif name == "phase_metric":
        model = MicroPhaseLM(replace(base, score_concentration=True))
    elif name == "phase_no_pos_frame":
        model = MicroPhaseLM(replace(base, receiver_position=False))
    elif name == "phase_metric_fanout":
        model = MicroPhaseLM(
            replace(base, score_concentration=True, first_carrier_fanout=True)
        )
    elif name == "phase_metric_character":
        model = MicroPhaseLM(
            replace(base, score_concentration=True, position="characters")
        )
    elif name == "phase_realQK":
        model = MicroPhaseLM(replace(base, score_mode="real_rope"))
    elif name == "phase_realQK_no_rope":
        model = MicroPhaseLM(replace(base, score_mode="real_dot"))
    elif name == "phase_realQK_no_pos_frame":
        model = MicroPhaseLM(
            replace(base, score_mode="real_rope", receiver_position=False)
        )
    elif name == "phase_realQK_realV":
        model = MicroPhaseLM(replace(base, score_mode="real_rope", values="real"))
    elif name == "qwen_micro":
        model = QwenMicroLM(vocab=256)
    elif name == "qwen_matched_projected_phase":
        # Parameter-matched (95,160) AND encoding-matched: the identical fixed
        # sin/cos byte observation the phase arms consume, mixed in by a
        # learned bias-free projection. The honest same-params/same-encoding
        # Qwen3-recipe cell.
        model = QwenMicroLM(
            vocab=256,
            projected_phase_input=True,
            config=QwenMicroConfig(
                layers=3,
                model_width=48,
                query_heads=4,
                key_value_heads=1,
                vanilla_intermediate_size=144,
            ),
        )
    elif name == "qwen_matched_fixed_phase":
        # Parameter-matched (94,781) continuity cell for the archived crippled
        # zero-pad-plus-scalar-gain input path.
        model = QwenMicroLM(
            vocab=256,
            fixed_phase_input=True,
            config=QwenMicroConfig(
                layers=3,
                model_width=56,
                query_heads=4,
                key_value_heads=1,
                vanilla_intermediate_size=112,
            ),
        )
    elif name == "qwen_micro_matched":
        # Parameter-matched Qwen-architecture control: width 48 / intermediate 128 gives
        # 97,560 parameters, within 1.1% of the 96,519-parameter phase arms
        # (the default qwen_micro carries +43% and must not be compared).
        model = QwenMicroLM(
            vocab=256,
            config=QwenMicroConfig(
                layers=3,
                model_width=48,
                query_heads=4,
                key_value_heads=1,
                vanilla_intermediate_size=128,
            ),
        )
    elif name == "qwen_fixed_phase_input":
        model = QwenMicroLM(vocab=256, fixed_phase_input=True)
    elif name == "real_transformer":
        model = RealTransformerLM(vocab=256)
    else:
        raise ValueError(name)

    split = int(0.95 * corpus.numel())
    train = corpus[:split]
    valid = corpus[split:]
    train_gen = torch.Generator().manual_seed(seed + 1)
    eval_gen = torch.Generator().manual_seed(seed + 2)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.95), weight_decay=0.01
    )
    checkpoints = []
    started = time.perf_counter()
    for step in range(1, steps + 1):
        starts = torch.randint(
            0, train.numel() - length - 1, (batch,), generator=train_gen
        )
        x, y = batch_from(train, starts, length)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step in {1, 10, 25, 50, 100, 200, 300, 500, 1000, steps}:
            checkpoints.append(
                {
                    "step": step,
                    "train_bpb": float(loss.detach()) / math.log(2.0),
                    "grad_norm": float(grad.detach()),
                }
            )
    elapsed = time.perf_counter() - started

    model.eval()
    total_loss = 0.0
    total_targets = 0
    with torch.no_grad():
        for _ in range(40):
            starts = torch.randint(
                0, valid.numel() - length - 1, (batch,), generator=eval_gen
            )
            x, y = batch_from(valid, starts, length)
            logits, _ = model(x)
            total_loss += F.cross_entropy(
                logits.flatten(0, 1), y.flatten(), reduction="sum"
            ).item()
            total_targets += y.numel()
    return {
        "name": name,
        "parameters": parameter_count(model),
        "seed": seed,
        "learning_rate": LEARNING_RATE,
        "steps": steps,
        "batch": batch,
        "length": length,
        "targets_seen": steps * batch * length,
        "eval_bpb": total_loss / total_targets / math.log(2.0),
        "seconds": elapsed,
        "steps_per_second": steps / elapsed,
        "checkpoints": checkpoints,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--length", type=int, default=64)
    p.add_argument("--seed", type=int, default=20260809)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--variant", action="append", required=True)
    p.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/phase_prose_corpus_v2_20260804T235352NYC_23e139d6c69c.txt"),
    )
    args = p.parse_args()
    torch.set_num_threads(max(1, args.threads))
    corpus = torch.tensor(list(args.corpus.read_bytes()), dtype=torch.long)
    provenance = {
        "corpus": str(args.corpus),
        "corpus_sha3_12": corpus_sha3_12(args.corpus),
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "git_commit": git_commit(),
    }
    # Every variant trains from the SAME seed: matched-seed comparison. The
    # retired `seed + 31 * i` procedure made the seed depend on CLI argument order,
    # which silently unmatched arms run in one invocation.
    for name in args.variant:
        result = train_variant(
            name, args.steps, args.batch, args.length, args.seed, corpus
        )
        result.update(provenance)
        print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
