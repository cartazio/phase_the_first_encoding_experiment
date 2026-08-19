"""Target-matched byte-LM harness: vanilla vs compact-support vs phase head.

Every variant trains the same backbone shape on the same corpus with the same
seed, batch geometry, schedule, and targets-per-update, so any BPB difference
is attributable to the varied mechanism alone.

Variants (--variant):
* ``vanilla_full``   ordinary nn.Linear / nn.Embedding, full 256-way head.
* ``box_full``       every parameter CompactBox (angles), full 256-way head.
* ``stiefel_full``   every linear CompactStiefel, embeddings CompactBox,
                     full 256-way head; 100% compact-support parameters.
* ``vanilla_phase8`` vanilla backbone, but the head maps width -> 8 angles and
                     scores all 256 byte arrangements by joint projective-ray
                     distance (the repo's readout), isolating the head cost.

Backbone: pre-RMSNorm (no affine) causal transformer, sinusoidal positions,
SwiGLU MLP, fixed depth-scale 1/sqrt(2L) applied to sublayer outputs so the
scale lives in the architecture rather than in out-of-support weights.

Data: raw bytes of a corpus file.  Validation is the terminal slice with a
guard gap; training windows are sampled uniformly from the training region.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F
from compact_support_linear import (
    CompactBoxEmbedding,
    CompactBoxLinear,
    CompactStiefelLinear,
    assert_all_parameters_compact,
    centered_orthogonal_bit_byte_codebook,
    project_compact_parameters_,
    projective_ray_distance,
)
from torch import Tensor, nn

BYTE_VOCABULARY = 256
BYTE_DISTANCE_LOGITS_PER_RADIAN = 4.0


@dataclass(frozen=True)
class Config:
    variant: str
    corpus: str
    seed: int = 20260810
    codebook_lr_multiplier: float = 1.0
    width: int = 64
    layers: int = 3
    heads: int = 4
    hidden: int = 192
    context: int = 128
    batch_size: int = 16
    steps: int = 400
    warmup_steps: int = 20
    learning_rate: float = 3.0e-3
    minimum_learning_rate: float = 3.0e-4
    gradient_clip: float = 1.0
    evaluate_every: int = 25
    evaluation_batches: int = 8
    validation_bytes: int = 524_288
    guard_bytes: int = 4_096

    @property
    def targets_per_update(self) -> int:
        return self.batch_size * self.context


def make_linear(flavor: str, in_features: int, out_features: int) -> nn.Module:
    if flavor == "vanilla":
        layer = nn.Linear(in_features, out_features, bias=False)
        nn.init.xavier_normal_(layer.weight, gain=math.sqrt(2.0))
        return layer
    if flavor == "box":
        return CompactBoxLinear(in_features, out_features)
    if flavor == "stiefel":
        return CompactStiefelLinear(in_features, out_features)
    raise ValueError(f"unknown linear flavor {flavor!r}")


def make_embedding(flavor: str, width: int) -> nn.Module:
    if flavor == "vanilla":
        table = nn.Embedding(BYTE_VOCABULARY, width)
        nn.init.normal_(table.weight, std=1.0)
        return table
    return CompactBoxEmbedding(BYTE_VOCABULARY, width)


def sinusoidal_positions(context: int, width: int) -> Tensor:
    position = torch.arange(context, dtype=torch.float32)[:, None]
    lane = torch.arange(0, width, 2, dtype=torch.float32)[None, :]
    angle = position / torch.pow(10_000.0, lane / width)
    table = torch.zeros(context, width)
    table[:, 0::2] = torch.sin(angle)
    table[:, 1::2] = torch.cos(angle)
    return table


def rms_normalize(features: Tensor) -> Tensor:
    return features * torch.rsqrt(
        features.float().square().mean(dim=-1, keepdim=True) + 1.0e-6
    )


class Block(nn.Module):
    def __init__(self, config: Config, flavor: str) -> None:
        super().__init__()
        self.heads = config.heads
        self.head_dimension = config.width // config.heads
        self.query = make_linear(flavor, config.width, config.width)
        self.key = make_linear(flavor, config.width, config.width)
        self.value = make_linear(flavor, config.width, config.width)
        self.output = make_linear(flavor, config.width, config.width)
        self.gate_value = make_linear(flavor, config.width, 2 * config.hidden)
        self.mlp_output = make_linear(flavor, config.hidden, config.width)
        self.residual_scale = 1.0 / math.sqrt(2.0 * config.layers)

    def _split(self, values: Tensor) -> Tensor:
        batch, length, _width = values.shape
        return values.view(batch, length, self.heads, self.head_dimension).transpose(
            1, 2
        )

    def forward(self, residual: Tensor) -> Tensor:
        normed = rms_normalize(residual)
        query = self._split(self.query(normed))
        key = self._split(self.key(normed))
        value = self._split(self.value(normed))
        attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        attended = attended.transpose(1, 2).flatten(start_dim=-2)
        residual = residual + self.residual_scale * self.output(attended)
        normed = rms_normalize(residual)
        gate, gated_value = self.gate_value(normed).chunk(2, dim=-1)
        mlp = self.mlp_output(F.silu(gate) * gated_value)
        return residual + self.residual_scale * mlp


class FullHead(nn.Module):
    def __init__(self, config: Config, flavor: str) -> None:
        super().__init__()
        self.readout = make_linear(flavor, config.width, BYTE_VOCABULARY)

    def forward(self, features: Tensor) -> Tensor:
        return self.readout(features)


class PhaseDistanceHead(nn.Module):
    """Width -> output angles -> negative joint projective-ray distance logits.

    Options isolate the suspected head-tax mechanisms one at a time:

    * ``learned_scale`` replaces the fixed 4.0 logits-per-radian constant with
      ``exp(log_scale)`` (a temperature-calibration probe; not compact).
    * ``learned_codebook`` promotes the byte arrangements from a fixed buffer
      to circle-valued parameters initialized at the centered-orthogonal code,
      retracted to (-pi, pi] after every step.
    * ``output_angles=16`` doubles the logit-manifold dimension; the codebook
      initializes as two copies of the bit code that learning may then
      differentiate (only meaningful together with ``learned_codebook``).
    """

    byte_arrangements: Tensor
    log_scale: nn.Parameter | None

    def __init__(
        self,
        config: Config,
        flavor: str,
        output_angles: int = 8,
        learned_codebook: bool = False,
        learned_scale: bool = False,
    ) -> None:
        super().__init__()
        if output_angles % 8 != 0:
            raise ValueError("output angles must tile the eight-bit code")
        self.readout = make_linear(flavor, config.width, output_angles)
        code = centered_orthogonal_bit_byte_codebook().repeat(1, output_angles // 8)
        if learned_codebook:
            self.byte_arrangements = nn.Parameter(code)
        else:
            self.register_buffer("byte_arrangements", code, persistent=True)
        if learned_scale:
            self.log_scale = nn.Parameter(
                torch.tensor(math.log(BYTE_DISTANCE_LOGITS_PER_RADIAN))
            )
        else:
            self.log_scale = None

    def compact_parameters(self) -> list[nn.Parameter]:
        """Direct parameters with compact support: the codebook angles only.

        ``log_scale`` is deliberately excluded — a log-parameterized positive
        gain is unbounded, so a learned-scale arm can never claim to be fully
        compact.
        """
        if isinstance(self.byte_arrangements, nn.Parameter):
            return [self.byte_arrangements]
        return []

    @torch.no_grad()
    def retract_parameters_(self) -> None:
        if isinstance(self.byte_arrangements, nn.Parameter):
            self.byte_arrangements.copy_(
                torch.remainder(self.byte_arrangements.float() + math.pi, math.tau)
                - math.pi
            )

    def forward(self, features: Tensor) -> Tensor:
        angles = self.readout(features)
        angles = torch.remainder(angles + math.pi, math.tau) - math.pi
        distance = projective_ray_distance(angles[..., None, :], self.byte_arrangements)
        joint = cast(Tensor, torch.linalg.vector_norm(distance, dim=-1))
        scale = (
            torch.exp(self.log_scale)
            if self.log_scale is not None
            else BYTE_DISTANCE_LOGITS_PER_RADIAN
        )
        return -scale * joint


class ByteLanguageModel(nn.Module):
    positions: Tensor

    def __init__(self, config: Config) -> None:
        super().__init__()
        backbone_flavor = {
            "vanilla_full": "vanilla",
            "box_full": "box",
            "box_full_matched_step": "box",
            "stiefel_full": "stiefel",
            "vanilla_phase8": "vanilla",
            "vanilla_phase8_learned_scale": "vanilla",
            "vanilla_phase8_learned_codebook": "vanilla",
            "vanilla_phase16_learned_codebook": "vanilla",
            "box_phase8": "box",
            "box_phase16_matched": "box",
            "vanilla_phase24_learned_codebook": "vanilla",
            "vanilla_phase32_learned_codebook": "vanilla",
            "box_full_matched_step_live": "box",
        }[config.variant]
        self.embedding = make_embedding(backbone_flavor, config.width)
        self.register_buffer(
            "positions",
            sinusoidal_positions(config.context, config.width),
            persistent=False,
        )
        self.blocks = nn.ModuleList(
            Block(config, backbone_flavor) for _ in range(config.layers)
        )
        if config.variant in ("vanilla_phase8", "box_phase8"):
            self.head: nn.Module = PhaseDistanceHead(config, backbone_flavor)
        elif config.variant == "vanilla_phase8_learned_scale":
            self.head = PhaseDistanceHead(config, backbone_flavor, learned_scale=True)
        elif config.variant == "vanilla_phase8_learned_codebook":
            self.head = PhaseDistanceHead(
                config, backbone_flavor, learned_codebook=True
            )
        elif (
            config.variant == "vanilla_phase16_learned_codebook"
            or config.variant == "box_phase16_matched"
        ):
            self.head = PhaseDistanceHead(
                config, backbone_flavor, output_angles=16, learned_codebook=True
            )
        elif config.variant == "vanilla_phase24_learned_codebook":
            self.head = PhaseDistanceHead(
                config, backbone_flavor, output_angles=24, learned_codebook=True
            )
        elif config.variant == "vanilla_phase32_learned_codebook":
            self.head = PhaseDistanceHead(
                config, backbone_flavor, output_angles=32, learned_codebook=True
            )
        else:
            self.head = FullHead(config, backbone_flavor)

    def forward(self, tokens: Tensor) -> Tensor:
        residual = self.embedding(tokens) + self.positions[: tokens.shape[1]]
        for block in self.blocks:
            residual = block(residual)
        return self.head(rms_normalize(residual))


class ByteWindows:
    def __init__(self, config: Config, generator: torch.Generator) -> None:
        raw = Path(config.corpus).read_bytes()
        data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(torch.int64)
        split = data.numel() - config.validation_bytes
        if split <= config.context + 1:
            raise ValueError("corpus too small for requested validation slice")
        self.training = data[: split - config.guard_bytes]
        self.validation = data[split:]
        self.context = config.context
        self.generator = generator

    def _sample(self, source: Tensor, batch: int) -> tuple[Tensor, Tensor]:
        upper = source.numel() - self.context - 1
        starts = torch.randint(
            0, upper, (batch,), generator=self.generator, dtype=torch.int64
        )
        offsets = torch.arange(self.context + 1, dtype=torch.int64)
        windows = source[starts[:, None] + offsets[None, :]]
        return windows[:, :-1], windows[:, 1:]

    def training_batch(self, batch: int) -> tuple[Tensor, Tensor]:
        return self._sample(self.training, batch)

    def validation_batch(self, batch: int) -> tuple[Tensor, Tensor]:
        return self._sample(self.validation, batch)


def learning_rate(config: Config, step: int) -> float:
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    progress = (step - config.warmup_steps) / max(1, config.steps - config.warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.minimum_learning_rate + cosine * (
        config.learning_rate - config.minimum_learning_rate
    )


@torch.no_grad()
def evaluate_bpb(model: nn.Module, windows: ByteWindows, config: Config) -> float:
    model.eval()
    total = torch.zeros(())
    for _ in range(config.evaluation_batches):
        inputs, targets = windows.validation_batch(config.batch_size)
        logits = model(inputs)
        total = total + F.cross_entropy(logits.flatten(0, 1), targets.flatten(0, 1))
    model.train()
    return (total / config.evaluation_batches / math.log(2.0)).item()


def parameter_groups(model: nn.Module, config: Config) -> list[dict[str, object]]:
    """One optimizer group per update-scale family.

    Under ``box_full_matched_step`` every stored angle receives the learning
    rate multiplier that equalizes the REALIZED weight step with the vanilla
    parameterization: Adam's per-parameter step is ~lr on theta, but the
    realized weight moves by d(r*sin(theta)/sqrt(fan))/d(theta) ~ r/sqrt(fan)
    of that, so linear angles get sqrt(fan_in)/r and embedding angles 1/r.
    Every other variant keeps the single default group.
    """
    codebook_params: list[nn.Parameter] = [
        module.byte_arrangements
        for module in model.modules()
        if isinstance(module, PhaseDistanceHead)
        and isinstance(module.byte_arrangements, nn.Parameter)
    ]
    codebook_ids = {id(parameter) for parameter in codebook_params}
    if config.variant not in (
        "box_full_matched_step",
        "box_full_matched_step_live",
        "box_phase16_matched",
    ):
        if not codebook_params or config.codebook_lr_multiplier == 1.0:
            return [{"params": list(model.parameters())}]
        rest = [
            parameter
            for parameter in model.parameters()
            if id(parameter) not in codebook_ids
        ]
        return [
            {"params": codebook_params, "lr_multiplier": config.codebook_lr_multiplier},
            {"params": rest},
        ]
    groups: list[dict[str, object]] = []
    grouped: set[int] = set(codebook_ids)
    if codebook_params:
        groups.append(
            {"params": codebook_params, "lr_multiplier": config.codebook_lr_multiplier}
        )
    for module in model.modules():
        if isinstance(module, CompactBoxLinear):
            multiplier = math.sqrt(module.in_features) / module.radius
        elif isinstance(module, CompactBoxEmbedding):
            multiplier = 1.0 / module.radius
        else:
            continue
        direct = list(module.parameters(recurse=False))
        grouped.update(id(parameter) for parameter in direct)
        groups.append(
            {
                "params": direct,
                "lr_multiplier": multiplier,
                "base_multiplier": multiplier,
                "box_module": module,
            }
        )
    remaining = [
        parameter for parameter in model.parameters() if id(parameter) not in grouped
    ]
    if remaining:
        groups.append({"params": remaining})
    return groups


def run(config: Config, output: Path) -> None:
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed + 1)
    windows = ByteWindows(config, generator)
    model = ByteLanguageModel(config)
    if config.variant in (
        "stiefel_full",
        "box_full",
        "box_full_matched_step",
        "box_full_matched_step_live",
        "box_phase8",
        "box_phase16_matched",
    ):
        assert_all_parameters_compact(model)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(
        parameter_groups(model, config), lr=config.learning_rate, weight_decay=0.0
    )
    records: list[dict[str, object]] = []
    header: dict[str, object] = {
        "kind": "header",
        "config": asdict(config),
        "trainable_parameters": parameter_count,
        "training_bytes": int(windows.training.numel()),
        "validation_bytes": int(windows.validation.numel()),
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
    }
    records.append(header)
    started = time.monotonic()
    running_loss = 0.0
    live_step_matching = config.variant == "box_full_matched_step_live"
    for step in range(config.steps):
        if live_step_matching and step % config.evaluate_every == 0:
            # The static sqrt(fan)/r compensation assumes cos(theta) ~ 1; as
            # angles drift toward saturation the realized weight step shrinks
            # by the tensor's mean |cos(theta)|. Track it live and divide.
            with torch.no_grad():
                for group in optimizer.param_groups:
                    module = group.get("box_module")
                    if module is None:
                        continue
                    angles = next(iter(group["params"]))
                    cosine_bar = float(angles.cos().abs().mean())
                    group["lr_multiplier"] = group["base_multiplier"] / max(
                        cosine_bar, 0.1
                    )
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(config, step) * group.get("lr_multiplier", 1.0)
        inputs, targets = windows.training_batch(config.batch_size)
        logits = model(inputs)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(0, 1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        optimizer.step()
        project_compact_parameters_(model)
        running_loss += loss.item()
        if (step + 1) % config.evaluate_every == 0:
            train_bpb = running_loss / config.evaluate_every / math.log(2.0)
            running_loss = 0.0
            validation_bpb = evaluate_bpb(model, windows, config)
            records.append(
                {
                    "kind": "heartbeat",
                    "step": step + 1,
                    "targets": (step + 1) * config.targets_per_update,
                    "train_bpb": round(train_bpb, 4),
                    "validation_bpb": round(validation_bpb, 4),
                    "seconds": round(time.monotonic() - started, 2),
                }
            )
            print(json.dumps(records[-1]), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as sink:
        for record in records:
            sink.write(json.dumps(record) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--codebook-lr-multiplier",
        type=float,
        default=1.0,
        help="learning-rate multiplier for learned codebook angles",
    )
    parser.add_argument(
        "--variant",
        required=True,
        choices=[
            "vanilla_full",
            "box_full",
            "box_full_matched_step",
            "stiefel_full",
            "vanilla_phase8",
            "vanilla_phase8_learned_scale",
            "vanilla_phase8_learned_codebook",
            "vanilla_phase16_learned_codebook",
            "vanilla_phase24_learned_codebook",
            "vanilla_phase32_learned_codebook",
            "box_phase8",
            "box_phase16_matched",
            "box_full_matched_step_live",
        ],
    )
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()
    config = Config(
        variant=arguments.variant,
        corpus=arguments.corpus,
        steps=arguments.steps,
        codebook_lr_multiplier=arguments.codebook_lr_multiplier,
    )
    run(config, Path(arguments.output))


if __name__ == "__main__":
    main()
