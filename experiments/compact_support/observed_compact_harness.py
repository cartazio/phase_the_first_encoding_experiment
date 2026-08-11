"""Paired byte-LM harness for compact support and optimizer geometry.

This harness removes three confounds from the archived compact-support screen:

* effective operators are initialized by stable module names, not constructor
  RNG consumption order;
* training and validation windows use independent named random streams;
* compact angles can be optimized by ordinary AdamW in the coefficients they
  emit, with every support collision attributed to a named operator.

It also names support allocation as an independent treatment.  The legacy
``fan_in_radius`` law uses ``scale/sqrt(fan_in)`` per coefficient.  The
``xavier_sigma`` law gives every linear coefficient the same number of its
Xavier target standard deviations, ``scale * 2/sqrt(fan_in+fan_out)``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from compact_support_linear import (
    CompactBoxEmbedding,
    CompactBoxLinear,
    project_compact_parameters_,
)
from observed_space_adam import SineObservedAdamW, SineObservedParameter
from torch import Tensor, nn

BYTE_VOCABULARY = 256
FAN_IN_RADIUS_SUPPORT = "fan_in_radius"
XAVIER_SIGMA_SUPPORT = "xavier_sigma"
NAMED_SIGMA_INITIALIZATION = "named_sigma_truncated_effective_operator"
NAMED_SPLIT_WINDOW_STREAMS = "named_split_window_streams"


@dataclass(frozen=True)
class Config:
    variant: str
    corpus: str
    support_law: str = FAN_IN_RADIUS_SUPPORT
    support_scale: float = 3.0
    initial_sigma_limit: float = 1.5
    observed_coefficient_bound_ratio: float = 1.0
    seed: int = 20260811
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


def linear_target_std(in_features: int, out_features: int) -> float:
    return 2.0 / math.sqrt(in_features + out_features)


def linear_coefficient_bound(config: Config, in_features: int, out_features: int) -> float:
    if config.support_law == FAN_IN_RADIUS_SUPPORT:
        return config.support_scale / math.sqrt(in_features)
    if config.support_law == XAVIER_SIGMA_SUPPORT:
        return config.support_scale * linear_target_std(in_features, out_features)
    raise ValueError(f"unknown support law {config.support_law!r}")


def _linear_operator_shapes(config: Config) -> list[tuple[str, int, int]]:
    shapes: list[tuple[str, int, int]] = []
    for layer in range(config.layers):
        prefix = f"blocks.{layer}"
        shapes.extend(
            [
                (f"{prefix}.query", config.width, config.width),
                (f"{prefix}.key", config.width, config.width),
                (f"{prefix}.value", config.width, config.width),
                (f"{prefix}.output", config.width, config.width),
                (f"{prefix}.gate_value", config.width, 2 * config.hidden),
                (f"{prefix}.mlp_output", config.hidden, config.width),
            ]
        )
    shapes.append(("head", config.width, BYTE_VOCABULARY))
    return shapes


def support_budget_summary(config: Config) -> dict[str, float | int]:
    """Summarize interval volume after standardizing by target scale.

    Each scalar coefficient has normalized support ``[-s_i, s_i]`` where
    ``s_i = bound_i / target_std_i``.  The sum of ``log(2*s_i)`` is the
    log-volume of the product box in target-standard-deviation coordinates.
    Its coefficient-weighted geometric mean is therefore the constant sigma
    support with the same normalized product volume.
    """

    entries: list[tuple[int, float]] = [
        (BYTE_VOCABULARY * config.width, config.support_scale)
    ]
    for _name, in_features, out_features in _linear_operator_shapes(config):
        target_std = linear_target_std(in_features, out_features)
        support_sigma = (
            linear_coefficient_bound(config, in_features, out_features)
            / target_std
        )
        entries.append((in_features * out_features, support_sigma))
    total_scalars = sum(count for count, _support_sigma in entries)
    normalized_log_volume = sum(
        count * math.log(2.0 * support_sigma)
        for count, support_sigma in entries
    )
    mean_log_support_sigma = sum(
        count * math.log(support_sigma) for count, support_sigma in entries
    ) / total_scalars
    return {
        "coefficient_scalars": total_scalars,
        "standardized_log_volume_nats": normalized_log_volume,
        "standardized_log_volume_nats_per_scalar": (
            normalized_log_volume / total_scalars
        ),
        "geometric_mean_support_standard_deviations": math.exp(
            mean_log_support_sigma
        ),
        "minimum_support_standard_deviations": min(
            support_sigma for _count, support_sigma in entries
        ),
        "maximum_support_standard_deviations": max(
            support_sigma for _count, support_sigma in entries
        ),
    }


def volume_matched_xavier_sigma_scale(config: Config) -> float:
    """Constant sigma support matching a fan-in law's normalized box volume."""

    if config.support_law != FAN_IN_RADIUS_SUPPORT:
        raise ValueError("volume matching requires a fan-in-radius source law")
    summary = support_budget_summary(config)
    return float(summary["geometric_mean_support_standard_deviations"])


def _named_generator(root_seed: int, name: str, device: torch.device) -> torch.Generator:
    identity = f"{root_seed}\0{name}".encode()
    seed = int.from_bytes(hashlib.sha3_256(identity).digest()[:8], "little")
    return torch.Generator(device=device).manual_seed(seed & ((1 << 63) - 1))


def make_linear(config: Config, in_features: int, out_features: int) -> nn.Module:
    if config.variant == "vanilla":
        return nn.Linear(in_features, out_features, bias=False)
    if config.variant == "compact":
        return CompactBoxLinear(
            in_features,
            out_features,
            radius=config.support_scale,
            coefficient_bound=linear_coefficient_bound(
                config, in_features, out_features
            ),
        )
    raise ValueError(f"unknown variant {config.variant!r}")


def make_embedding(config: Config) -> nn.Module:
    if config.variant == "vanilla":
        return nn.Embedding(BYTE_VOCABULARY, config.width)
    if config.variant == "compact":
        return CompactBoxEmbedding(
            BYTE_VOCABULARY,
            config.width,
            radius=config.support_scale,
            coefficient_bound=config.support_scale,
        )
    raise ValueError(f"unknown variant {config.variant!r}")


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
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.heads = config.heads
        self.head_dimension = config.width // config.heads
        self.query = make_linear(config, config.width, config.width)
        self.key = make_linear(config, config.width, config.width)
        self.value = make_linear(config, config.width, config.width)
        self.output = make_linear(config, config.width, config.width)
        self.gate_value = make_linear(config, config.width, 2 * config.hidden)
        self.mlp_output = make_linear(config, config.hidden, config.width)
        self.residual_scale = 1.0 / math.sqrt(2.0 * config.layers)

    def _split(self, values: Tensor) -> Tensor:
        batch, length, _ = values.shape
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


class ByteLanguageModel(nn.Module):
    positions: Tensor

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.embedding = make_embedding(config)
        self.register_buffer(
            "positions",
            sinusoidal_positions(config.context, config.width),
            persistent=False,
        )
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.head = make_linear(config, config.width, BYTE_VOCABULARY)

    def forward(self, tokens: Tensor) -> Tensor:
        residual = self.embedding(tokens) + self.positions[: tokens.shape[1]]
        for block in self.blocks:
            residual = block(residual)
        return self.head(rms_normalize(residual))


@torch.no_grad()
def initialize_named_effective_operators_(
    model: nn.Module, config: Config
) -> dict[str, object]:
    """Initialize by module path from one target normal truncated in sigma units.

    For a compact module the canonical draw is lifted through its declared
    observation and materialized again.  The paired vanilla module receives
    that materialized value, so each vanilla/compact pair can begin at the
    exact same floating operator.  Across different support laws, the named
    canonical draws are identical and round-trip differences are reported.
    """

    if not math.isfinite(config.initial_sigma_limit) or config.initial_sigma_limit <= 0:
        raise ValueError("initial_sigma_limit must be finite and positive")
    records: dict[str, dict[str, float | int]] = {}
    canonical_digest = hashlib.sha3_256()
    effective_digest = hashlib.sha3_256()
    initialized = 0
    for path, module in model.named_modules():
        parameter: nn.Parameter
        target_std: float
        bound: float
        if isinstance(module, nn.Linear):
            parameter = module.weight
            target_std = linear_target_std(module.in_features, module.out_features)
            bound = linear_coefficient_bound(
                config, module.in_features, module.out_features
            )
        elif isinstance(module, CompactBoxLinear):
            parameter = module.theta
            target_std = linear_target_std(module.in_features, module.out_features)
            bound = module.coefficient_bound
        elif isinstance(module, nn.Embedding):
            parameter = module.weight
            target_std = 1.0
            bound = config.support_scale
        elif isinstance(module, CompactBoxEmbedding):
            parameter = module.theta
            target_std = 1.0
            bound = module.coefficient_bound
        else:
            continue
        absolute_limit = config.initial_sigma_limit * target_std
        if absolute_limit >= bound:
            raise ValueError(
                f"initial sigma limit reaches compact support for {path!r}: "
                f"limit={absolute_limit:.9g}, bound={bound:.9g}"
            )
        generator = _named_generator(config.seed, f"operator/{path}", parameter.device)
        canonical = torch.empty_like(parameter)
        nn.init.trunc_normal_(
            canonical,
            mean=0.0,
            std=target_std,
            a=-absolute_limit,
            b=absolute_limit,
            generator=generator,
        )
        angle = torch.asin(canonical / bound)
        materialized = bound * torch.sin(angle)
        identity = f"{path}\0{tuple(parameter.shape)}\0".encode()
        canonical_digest.update(identity)
        canonical_digest.update(canonical.detach().cpu().contiguous().numpy().tobytes())
        effective_digest.update(identity)
        effective_digest.update(
            materialized.detach().cpu().contiguous().numpy().tobytes()
        )
        if isinstance(module, (CompactBoxLinear, CompactBoxEmbedding)):
            parameter.copy_(angle)
        else:
            parameter.copy_(materialized)
        records[path] = {
            "scalars": parameter.numel(),
            "target_std": target_std,
            "coefficient_bound": bound,
            "support_standard_deviations": bound / target_std,
            "initial_max_abs_over_bound": float(materialized.abs().max()) / bound,
            "canonical_roundtrip_max_abs": float((materialized - canonical).abs().max()),
        }
        initialized += parameter.numel()
    torch.manual_seed(config.seed + 2)
    return {
        "law": NAMED_SIGMA_INITIALIZATION,
        "initialized_scalars": initialized,
        "initial_sigma_limit": config.initial_sigma_limit,
        "canonical_operator_sha3_256": canonical_digest.hexdigest(),
        "effective_operator_sha3_256": effective_digest.hexdigest(),
        "support_budget": support_budget_summary(config),
        "operators": records,
    }


def sine_observations(model: nn.Module) -> list[SineObservedParameter]:
    observations: list[SineObservedParameter] = []
    covered: set[int] = set()
    for name, module in model.named_modules():
        if isinstance(module, CompactBoxLinear):
            observations.append(
                SineObservedParameter(
                    f"{name}.theta", module.theta, module.coefficient_bound
                )
            )
            covered.add(id(module.theta))
        elif isinstance(module, CompactBoxEmbedding):
            observations.append(
                SineObservedParameter(
                    f"{name}.theta", module.theta, module.coefficient_bound
                )
            )
            covered.add(id(module.theta))
    trainable = {
        id(parameter) for parameter in model.parameters() if parameter.requires_grad
    }
    if covered != trainable:
        raise ValueError("observed AdamW requires complete compact-parameter coverage")
    return observations


def make_window_generators(config: Config) -> tuple[torch.Generator, torch.Generator]:
    device = torch.device("cpu")
    return (
        _named_generator(config.seed, "window/training", device),
        _named_generator(config.seed, "window/validation", device),
    )


class ByteWindows:
    def __init__(
        self,
        config: Config,
        training_generator: torch.Generator,
        validation_generator: torch.Generator,
    ) -> None:
        raw = Path(config.corpus).read_bytes()
        data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(torch.int64)
        split = data.numel() - config.validation_bytes
        if split <= config.context + 1:
            raise ValueError("corpus too small for requested validation slice")
        self.training = data[: split - config.guard_bytes]
        self.validation = data[split:]
        self.context = config.context
        self.training_generator = training_generator
        self.validation_generator = validation_generator

    def _sample(
        self, source: Tensor, batch: int, generator: torch.Generator
    ) -> tuple[Tensor, Tensor]:
        upper = source.numel() - self.context - 1
        starts = torch.randint(
            0, upper, (batch,), generator=generator, dtype=torch.int64
        )
        offsets = torch.arange(self.context + 1, dtype=torch.int64)
        windows = source[starts[:, None] + offsets[None, :]]
        return windows[:, :-1], windows[:, 1:]

    def training_batch(self, batch: int) -> tuple[Tensor, Tensor]:
        return self._sample(self.training, batch, self.training_generator)

    def validation_batch(self, batch: int) -> tuple[Tensor, Tensor]:
        return self._sample(self.validation, batch, self.validation_generator)


def learning_rate(config: Config, step: int) -> float:
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    progress = (step - config.warmup_steps) / max(
        1, config.steps - config.warmup_steps
    )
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
        total += F.cross_entropy(logits.flatten(0, 1), targets.flatten(0, 1))
    model.train()
    return float(total / config.evaluation_batches / math.log(2.0))


def _merge_observation_window(
    aggregate: dict[str, dict[str, float | int]],
    current: dict[str, dict[str, float | int]],
) -> None:
    for name, local in current.items():
        target = aggregate.setdefault(
            name,
            {
                "hard_stop_hits": 0,
                "proposal_scalars": 0,
                "maximum_proposed_abs_over_bound": 0.0,
                "maximum_realized_abs_over_bound": 0.0,
                "minimum_poststep_observation_jacobian": math.inf,
                "coefficient_amplitude": local["coefficient_amplitude"],
                "active_coefficient_bound": local["active_coefficient_bound"],
            },
        )
        target["hard_stop_hits"] = int(target["hard_stop_hits"]) + int(
            local["hard_stop_hits"]
        )
        target["proposal_scalars"] = int(target["proposal_scalars"]) + int(
            local["proposal_scalars"]
        )
        target["maximum_proposed_abs_over_bound"] = max(
            float(target["maximum_proposed_abs_over_bound"]),
            float(local["maximum_proposed_abs_over_bound"]),
        )
        target["maximum_realized_abs_over_bound"] = max(
            float(target["maximum_realized_abs_over_bound"]),
            float(local["maximum_realized_abs_over_bound"]),
        )
        target["minimum_poststep_observation_jacobian"] = min(
            float(target["minimum_poststep_observation_jacobian"]),
            float(local["minimum_poststep_observation_jacobian"]),
        )


def run(config: Config, output: Path) -> None:
    if config.variant not in {"vanilla", "compact"}:
        raise ValueError("variant must be vanilla or compact")
    torch.manual_seed(config.seed)
    training_generator, validation_generator = make_window_generators(config)
    windows = ByteWindows(config, training_generator, validation_generator)
    model = ByteLanguageModel(config)
    initialization = initialize_named_effective_operators_(model, config)
    if config.variant == "compact":
        optimizer: torch.optim.AdamW | SineObservedAdamW = SineObservedAdamW(
            sine_observations(model),
            lr=config.learning_rate,
            weight_decay=0.0,
            coefficient_bound_ratio=config.observed_coefficient_bound_ratio,
        )
        optimizer_law = "adamw_in_emitted_coefficients_nearest_sine_hard_stop"
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=0.0,
            foreach=False,
        )
        optimizer_law = "adamw_in_emitted_coefficients_native_storage"

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as sink:
        def record(entry: dict[str, object]) -> None:
            sink.write(json.dumps(entry) + "\n")
            sink.flush()

        record(
            {
                "kind": "header",
                "config": asdict(config),
                "initialization": initialization,
                "sampling_law": NAMED_SPLIT_WINDOW_STREAMS,
                "optimizer_law": optimizer_law,
                "support_budget": support_budget_summary(config),
                "trainable_parameters": sum(
                    parameter.numel()
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ),
                "training_bytes": int(windows.training.numel()),
                "validation_bytes": int(windows.validation.numel()),
                "torch_version": torch.__version__,
                "torch_threads": torch.get_num_threads(),
            }
        )
        started = time.monotonic()
        running_loss = 0.0
        window_hits = 0
        window_proposals = 0
        window_by_parameter: dict[str, dict[str, float | int]] = {}
        window_minimum_jacobian = math.inf
        window_maximum_sync_error = 0.0
        for step in range(config.steps):
            scheduled_lr = learning_rate(config, step)
            if isinstance(optimizer, SineObservedAdamW):
                optimizer.set_learning_rate(scheduled_lr)
            else:
                for group in optimizer.param_groups:
                    group["lr"] = scheduled_lr
            inputs, targets = windows.training_batch(config.batch_size)
            loss = F.cross_entropy(
                model(inputs).flatten(0, 1), targets.flatten(0, 1)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if isinstance(optimizer, SineObservedAdamW):
                optimizer.clip_observed_grad_norm_(config.gradient_clip)
            else:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config.gradient_clip
                )
            optimizer.step()
            project_compact_parameters_(model)
            if isinstance(optimizer, SineObservedAdamW):
                stats = optimizer.last_statistics
                window_hits += int(stats["hard_stop_hits"])
                window_proposals += int(stats["proposal_scalars"])
                window_minimum_jacobian = min(
                    window_minimum_jacobian,
                    float(stats["minimum_poststep_observation_jacobian"]),
                )
                window_maximum_sync_error = max(
                    window_maximum_sync_error,
                    float(stats["prestep_shadow_sync_max_abs"]),
                )
                _merge_observation_window(
                    window_by_parameter, optimizer.last_observation_statistics
                )
            running_loss += loss.detach().item()
            if (step + 1) % config.evaluate_every != 0:
                continue
            heartbeat: dict[str, object] = {
                "kind": "heartbeat",
                "step": step + 1,
                "targets": (step + 1) * config.targets_per_update,
                "train_bpb": round(
                    running_loss / config.evaluate_every / math.log(2.0), 4
                ),
                "validation_bpb": round(evaluate_bpb(model, windows, config), 4),
                "seconds": round(time.monotonic() - started, 2),
            }
            running_loss = 0.0
            if isinstance(optimizer, SineObservedAdamW):
                for local in window_by_parameter.values():
                    local["hard_stop_fraction"] = int(
                        local["hard_stop_hits"]
                    ) / int(local["proposal_scalars"])
                heartbeat["observed_optimizer"] = {
                    "hard_stop_hits": window_hits,
                    "proposal_scalars": window_proposals,
                    "hard_stop_fraction": window_hits / window_proposals,
                    "minimum_poststep_observation_jacobian": (
                        window_minimum_jacobian
                    ),
                    "maximum_prestep_shadow_sync_abs": window_maximum_sync_error,
                    "by_parameter": window_by_parameter,
                }
                window_hits = 0
                window_proposals = 0
                window_by_parameter = {}
                window_minimum_jacobian = math.inf
                window_maximum_sync_error = 0.0
            record(heartbeat)
            console = dict(heartbeat)
            if "observed_optimizer" in console:
                compact = dict(console["observed_optimizer"])
                compact.pop("by_parameter", None)
                console["observed_optimizer"] = compact
            print(json.dumps(console), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["vanilla", "compact"], required=True)
    parser.add_argument(
        "--support-law",
        choices=[FAN_IN_RADIUS_SUPPORT, XAVIER_SIGMA_SUPPORT],
        default=FAN_IN_RADIUS_SUPPORT,
    )
    parser.add_argument("--support-scale", type=float, default=3.0)
    parser.add_argument("--initial-sigma-limit", type=float, default=1.5)
    parser.add_argument("--observed-coefficient-bound-ratio", type=float, default=1.0)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()
    run(
        Config(
            variant=arguments.variant,
            corpus=arguments.corpus,
            support_law=arguments.support_law,
            support_scale=arguments.support_scale,
            initial_sigma_limit=arguments.initial_sigma_limit,
            observed_coefficient_bound_ratio=(
                arguments.observed_coefficient_bound_ratio
            ),
            steps=arguments.steps,
        ),
        Path(arguments.output),
    )


if __name__ == "__main__":
    main()
