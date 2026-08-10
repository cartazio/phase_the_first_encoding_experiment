"""Class-run packet byte LM: tokens are maximal same-kind byte runs.

The byte stream is segmented by a deterministic transducer: maximal runs of
one semantic kind (alphanumeric / whitespace / symbolic / other, the repo's
SemanticRunKind collapse of the CP1252 classes), split at capacity ``k`` into
continuation packets.  Because segmentation is a pure function of the bytes,
p(bytes) factorizes exactly over per-byte conditionals with zero probability
mass spent on boundaries: the global model consumes packets 1..t, and a causal
microdecoder emits packet t+1's bytes one at a time.  Every byte is predicted
exactly once.

Packet input encoding honors the NUL-is-data rule: byte slots index a
257-row table where row 256 is literal ABSENCE (also reused as the micro
decoder's begin-of-packet marker, which never collides with a real prefix
byte).  Packet length, kind, and continuation flags are explicit fields.

Variants: ``packet_vanilla`` (ordinary layers) and ``packet_box`` (every
trainable parameter on compact support via CompactBox modules).

BPB is measured per corpus byte, so results compare directly against the
byte-level runs from targetmatched_compact_harness at equal cumulative byte
targets.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from class_run_packet_statistics import maximal_runs
from compact_support_linear import (
    CompactBoxEmbedding,
    CompactBoxLinear,
    assert_all_parameters_compact,
    project_compact_parameters_,
)
from targetmatched_compact_harness import (
    Block,
    learning_rate,
    rms_normalize,
    sinusoidal_positions,
)
from targetmatched_compact_harness import (
    Config as BackboneConfig,
)
from torch import Tensor, nn

ABSENT_OR_BEGIN = 256
RUN_KINDS = 4


@dataclass(frozen=True)
class PacketConfig:
    variant: str
    corpus: str
    seed: int = 20260810
    capacity: int = 8
    packet_context: int = 64
    global_width: int = 128
    global_layers: int = 3
    global_heads: int = 4
    global_hidden: int = 384
    byte_embed_width: int = 32
    micro_width: int = 64
    micro_heads: int = 2
    micro_hidden: int = 192
    batch_size: int = 16
    steps: int = 340
    warmup_steps: int = 20
    learning_rate: float = 3.0e-3
    minimum_learning_rate: float = 3.0e-4
    gradient_clip: float = 1.0
    evaluate_every: int = 20
    evaluation_batches: int = 8
    validation_bytes: int = 524_288
    guard_bytes: int = 4_096


def make_linear(flavor: str, in_features: int, out_features: int) -> nn.Module:
    if flavor == "vanilla":
        layer = nn.Linear(in_features, out_features, bias=False)
        nn.init.xavier_normal_(layer.weight, gain=math.sqrt(2.0))
        return layer
    if flavor == "box":
        return CompactBoxLinear(in_features, out_features)
    raise ValueError(f"unknown linear flavor {flavor!r}")


def make_table(flavor: str, rows: int, width: int) -> nn.Module:
    if flavor == "vanilla":
        table = nn.Embedding(rows, width)
        nn.init.normal_(table.weight, std=1.0)
        return table
    return CompactBoxEmbedding(rows, width)


class PacketCorpus:
    """Deterministic packetization of one byte corpus with a byte-split holdout."""

    def __init__(self, config: PacketConfig, generator: torch.Generator) -> None:
        raw = np.frombuffer(Path(config.corpus).read_bytes(), dtype=np.uint8)
        cache = Path(f"packet_cache_k{config.capacity}.pt")
        if cache.exists():
            stored = torch.load(cache, weights_only=True)
            self.slots = stored["slots"]
            self.packet_start = stored["start"].numpy()
            self.packet_length = stored["length"].numpy()
            self.packet_kind = stored["kind"].numpy()
            self.packet_continuation = stored["cont"].numpy()
        else:
            starts, ends, kinds = maximal_runs(raw)
            meta: list[tuple[int, int, int, int, int]] = []  # start,len,kind,cont,unused
            capacity = config.capacity
            for start, end, kind in zip(starts, ends, kinds):
                for piece_index, piece_start in enumerate(range(start, end, capacity)):
                    piece_end = min(piece_start + capacity, end)
                    meta.append(
                        (piece_start, piece_end - piece_start, int(kind), int(piece_index > 0), 0)
                    )
            self.packet_start = np.array([m[0] for m in meta], dtype=np.int64)
            self.packet_length = np.array([m[1] for m in meta], dtype=np.int64)
            self.packet_kind = np.array([m[2] for m in meta], dtype=np.int64)
            self.packet_continuation = np.array([m[3] for m in meta], dtype=np.int64)
            slots = np.full((len(meta), capacity), ABSENT_OR_BEGIN, dtype=np.int64)
            for row, (start, length, _, _, _) in enumerate(meta):
                slots[row, :length] = raw[start : start + length]
            self.slots = torch.from_numpy(slots)
            torch.save(
                {
                    "slots": self.slots,
                    "start": torch.from_numpy(self.packet_start),
                    "length": torch.from_numpy(self.packet_length),
                    "kind": torch.from_numpy(self.packet_kind),
                    "cont": torch.from_numpy(self.packet_continuation),
                },
                cache,
            )
        rebuilt_length = int(self.packet_length.sum())
        if rebuilt_length != raw.size:
            raise AssertionError("packetization dropped or duplicated bytes")
        split_byte = raw.size - config.validation_bytes
        packet_end = self.packet_start + self.packet_length
        self.training_indices = np.flatnonzero(
            packet_end <= split_byte - config.guard_bytes
        )
        self.validation_indices = np.flatnonzero(self.packet_start >= split_byte)
        self.window = config.packet_context + 1
        self.generator = generator
        self.mean_bytes_per_packet = float(self.packet_length.mean())

    def _sample(self, region: np.ndarray, batch: int) -> dict[str, Tensor]:
        upper = region.size - self.window
        picks = torch.randint(
            0, upper, (batch,), generator=self.generator, dtype=torch.int64
        ).numpy()
        rows = region[picks[:, None] + np.arange(self.window)[None, :]]
        return {
            "slots": self.slots[rows],
            "length": torch.from_numpy(self.packet_length[rows]),
            "kind": torch.from_numpy(self.packet_kind[rows]),
            "continuation": torch.from_numpy(self.packet_continuation[rows]),
        }

    def training_batch(self, batch: int) -> dict[str, Tensor]:
        return self._sample(self.training_indices, batch)

    def validation_batch(self, batch: int) -> dict[str, Tensor]:
        return self._sample(self.validation_indices, batch)


class ClassRunPacketModel(nn.Module):
    packet_positions: Tensor
    micro_positions: Tensor

    def __init__(self, config: PacketConfig) -> None:
        super().__init__()
        flavor = {"packet_vanilla": "vanilla", "packet_box": "box"}[config.variant]
        self.config = config
        width = config.global_width
        self.byte_table = make_table(flavor, ABSENT_OR_BEGIN + 1, config.byte_embed_width)
        self.slot_position = make_table(flavor, config.capacity, config.byte_embed_width)
        self.packer = make_linear(
            flavor, config.capacity * config.byte_embed_width, width
        )
        self.kind_table = make_table(flavor, RUN_KINDS, width)
        self.length_table = make_table(flavor, config.capacity, width)
        self.continuation_table = make_table(flavor, 2, width)
        backbone = BackboneConfig(
            variant="vanilla_full",
            corpus="unused",
            width=width,
            layers=config.global_layers,
            heads=config.global_heads,
            hidden=config.global_hidden,
            context=config.packet_context,
        )
        self.register_buffer(
            "packet_positions",
            sinusoidal_positions(config.packet_context, width),
            persistent=False,
        )
        self.blocks = nn.ModuleList(
            Block(backbone, flavor) for _ in range(config.global_layers)
        )
        self.bridge = make_linear(flavor, width, config.micro_width)
        micro_backbone = BackboneConfig(
            variant="vanilla_full",
            corpus="unused",
            width=config.micro_width,
            layers=1,
            heads=config.micro_heads,
            hidden=config.micro_hidden,
            context=config.capacity + 1,
        )
        self.micro_byte_in = make_linear(
            flavor, config.byte_embed_width, config.micro_width
        )
        self.register_buffer(
            "micro_positions",
            sinusoidal_positions(config.capacity + 1, config.micro_width),
            persistent=False,
        )
        self.micro_block = Block(micro_backbone, flavor)
        self.head = make_linear(flavor, config.micro_width, 256)

    def _embed_packets(self, batch: dict[str, Tensor]) -> Tensor:
        slots = batch["slots"]
        slot_features = self.byte_table(slots) + self.slot_position(
            torch.arange(self.config.capacity, device=slots.device)
        )
        packed = self.packer(slot_features.flatten(start_dim=-2))
        packed = packed + self.kind_table(batch["kind"])
        packed = packed + self.length_table(batch["length"] - 1)
        packed = packed + self.continuation_table(batch["continuation"])
        return packed

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        """Return (logits, targets, valid) over predicted packet byte slots."""
        conditioning = {key: value[:, :-1] for key, value in batch.items()}
        residual = self._embed_packets(conditioning)
        residual = residual + self.packet_positions[: residual.shape[1]]
        for block in self.blocks:
            residual = block(residual)
        states = self.bridge(rms_normalize(residual))

        target_slots = batch["slots"][:, 1:]
        target_length = batch["length"][:, 1:]
        capacity = self.config.capacity
        prefix = torch.cat(
            (
                torch.full_like(target_slots[..., :1], ABSENT_OR_BEGIN),
                target_slots[..., :-1],
            ),
            dim=-1,
        )
        prefix_features = self.micro_byte_in(self.byte_table(prefix))
        micro = torch.cat((states.unsqueeze(-2), prefix_features), dim=-2)
        micro = micro + self.micro_positions[: capacity + 1]
        merged = micro.flatten(0, 1)
        merged = self.micro_block(merged)
        outputs = merged.view(micro.shape)[..., 1:, :]
        logits = self.head(rms_normalize(outputs))
        valid = (
            torch.arange(capacity, device=target_slots.device)[None, None, :]
            < target_length[..., None]
        )
        return logits, target_slots, valid


def cross_entropy_bits_per_byte(
    logits: Tensor, targets: Tensor, valid: Tensor
) -> tuple[Tensor, int]:
    flat_logits = logits[valid]
    flat_targets = targets[valid]
    loss = F.cross_entropy(flat_logits, flat_targets.clamp_max(255))
    return loss / math.log(2.0), int(valid.sum())


@torch.no_grad()
def evaluate(model: ClassRunPacketModel, corpus: PacketCorpus, config: PacketConfig) -> float:
    model.eval()
    total = torch.zeros(())
    weight = 0
    for _ in range(config.evaluation_batches):
        batch = corpus.validation_batch(config.batch_size)
        logits, targets, valid = model(batch)
        bpb, count = cross_entropy_bits_per_byte(logits, targets, valid)
        total = total + bpb * count
        weight += count
    model.train()
    return (total / weight).item()


def run(config: PacketConfig, output: Path) -> None:
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed + 1)
    corpus = PacketCorpus(config, generator)
    model = ClassRunPacketModel(config)
    if config.variant == "packet_box":
        assert_all_parameters_compact(model)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=0.0
    )
    schedule_config = BackboneConfig(
        variant="vanilla_full",
        corpus="unused",
        steps=config.steps,
        warmup_steps=config.warmup_steps,
        learning_rate=config.learning_rate,
        minimum_learning_rate=config.minimum_learning_rate,
    )
    records: list[dict[str, object]] = [
        {
            "kind": "header",
            "config": config.__dict__,
            "trainable_parameters": parameter_count,
            "training_packets": int(corpus.training_indices.size),
            "validation_packets": int(corpus.validation_indices.size),
            "mean_bytes_per_packet": round(corpus.mean_bytes_per_packet, 4),
            "torch_version": torch.__version__,
        }
    ]
    started = time.monotonic()
    running = 0.0
    cumulative_targets = 0
    for step in range(config.steps):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(schedule_config, step)
        batch = corpus.training_batch(config.batch_size)
        logits, targets, valid = model(batch)
        bpb, count = cross_entropy_bits_per_byte(logits, targets, valid)
        loss = bpb * math.log(2.0)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        optimizer.step()
        project_compact_parameters_(model)
        running += bpb.item()
        cumulative_targets += count
        if (step + 1) % config.evaluate_every == 0:
            heartbeat: dict[str, object] = {
                "kind": "heartbeat",
                "step": step + 1,
                "byte_targets": cumulative_targets,
                "train_bpb": round(running / config.evaluate_every, 4),
                "validation_bpb": round(evaluate(model, corpus, config), 4),
                "seconds": round(time.monotonic() - started, 2),
            }
            running = 0.0
            records.append(heartbeat)
            print(json.dumps(heartbeat), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as sink:
        for record in records:
            sink.write(json.dumps(record) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant", required=True, choices=["packet_vanilla", "packet_box"]
    )
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--steps", type=int, default=340)
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()
    config = PacketConfig(
        variant=arguments.variant, corpus=arguments.corpus, steps=arguments.steps
    )
    run(config, Path(arguments.output))


if __name__ == "__main__":
    main()
