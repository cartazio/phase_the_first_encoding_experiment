#!/usr/bin/env python3
"""Matched tiny byte-LM screen for circle state plus circle-valued weights.

The treatment ladder isolates the intersection that the earlier repositories had
measured only one axis at a time:

* ``qwen_micro_matched``: small Qwen3-law real-state control;
* ``qwen_micro_compact``: the same Qwen cell with embedding, RMSNorm, and
  dense coefficients lifted exactly into circles;
* ``phase_realqk_euclidean``: toroidal residual and coherent phase values with
  real Q/K + RoPE, but ordinary Euclidean affine parameters;
* ``phase_realqk_compact``: the exact same phase-state model after every learned
  affine coefficient and bias is lifted into a circle and observed through
  ``A*sin(theta)``.

The compact lift preserves the initial effective affine operators.  Its Adam
learning-rate groups are adjusted by the live mean absolute observation
Jacobian, so the treatment does not silently turn a coordinate step into a much
smaller realized coefficient step as angles move away from zero.

After fitting, the all-compact arm is snapped to uniform roots-of-unity grids
without retraining.  These post-training measurements are the first direct
bridge from compact optimization to modular discretization in this microbench.

Author: Carter Schonwald + OpenAI GPT-5.6 Pro research helper
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal, cast

import torch
import torch.nn.functional as F
from attention_ablation_lab import (
    MicroConfig,
    MicroPhaseLM,
    QwenConfig,
    QwenMicroLM,
    parameter_count,
)
from torch import Tensor, nn

from phase_the_first.circle_grid_optimizer import (
    ErrorFeedbackGridAdamW,
    GridOffsetStrategy,
)
from phase_the_first.circle_grid_plan import (
    CircleGridRule,
    CompactKind,
    CompiledCircleGridPlan,
    compile_circle_grid_plan,
    compact_module_kind,
)
from phase_the_first.compact_circle_linear import (
    CompactificationReport,
    SupportBoundPolicy,
    assert_all_trainable_parameters_are_compact,
    compact_angle_parameters,
    compact_sine_modules,
    quantize_compact_parameters_,
    replace_linear_maps_with_compact_sine_,
    replace_supported_parameter_modules_with_compact_sine_,
    retract_compact_parameters_,
)
from phase_the_first.observed_space_adam import (
    SineObservedAdamW,
    SineObservedParameter,
)

Variant = Literal[
    "qwen_micro_matched",
    "qwen_micro_compact",
    "phase_realqk_euclidean",
    "phase_realqk_compact",
]

CompactOptimizerTreatment = Literal["live_cosine", "observed"]


def is_compact_variant(variant: Variant) -> bool:
    return variant in {"qwen_micro_compact", "phase_realqk_compact"}


@dataclass(frozen=True)
class ScreenConfig:
    corpus: str
    steps: int = 500
    batch: int = 16
    length: int = 64
    seed: int = 20260810
    threads: int = 1
    learning_rate: float = 2.0e-3
    beta1: float = 0.9
    beta2: float = 0.95
    gradient_clip: float = 1.0
    evaluation_batches: int = 24
    live_jacobian_floor: float = 0.1
    live_jacobian_every: int = 10
    compact_optimizer: CompactOptimizerTreatment = "live_cosine"
    support_plan: str | None = None
    phase_rules: tuple[str, ...] = ()
    phase_grid_bits: tuple[int, ...] = (4, 6, 8, 10, 12)
    training_grid_bits: int | None = None
    training_grid_linear_bits: int | None = None
    training_grid_embedding_bits: int | None = None
    training_grid_rms_norm_bits: int | None = None
    training_grid_rules: tuple[str, ...] = ()
    training_grid_start_step: int = 1
    training_grid_offset_strategy: GridOffsetStrategy = "zero"

    @property
    def targets_per_update(self) -> int:
        return self.batch * self.length


@dataclass(frozen=True)
class PreparedData:
    training: Tensor
    validation: Tensor
    evaluation_starts: Tensor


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


def prepare_data(config: ScreenConfig) -> PreparedData:
    corpus = torch.tensor(list(Path(config.corpus).read_bytes()), dtype=torch.long)
    split = int(0.95 * corpus.numel())
    training = corpus[:split]
    validation = corpus[split:]
    if min(training.numel(), validation.numel()) <= config.length + 1:
        raise ValueError("corpus split is too small for the requested context")
    generator = torch.Generator().manual_seed(config.seed + 2)
    starts = torch.randint(
        0,
        validation.numel() - config.length - 1,
        (config.evaluation_batches, config.batch),
        generator=generator,
    )
    return PreparedData(training, validation, starts)


def batch_from(data: Tensor, starts: Tensor, length: int) -> tuple[Tensor, Tensor]:
    offsets = torch.arange(length + 1)
    windows = data[starts[:, None] + offsets[None, :]]
    return windows[:, :-1], windows[:, 1:]


PHASE_RULE_PARSERS = {
    "observation": str,
    "first_layer_observation": str,
    "position": str,
    "values": str,
    "qk_carrier": str,
    "score_mode": str,
    "receiver_position": lambda text: text.lower() == "true",
    "score_concentration": lambda text: text.lower() == "true",
    "first_carrier_fanout": lambda text: text.lower() == "true",
    "carrier_round_robin": lambda text: text.lower() == "true",
}


def phase_config(seed: int, rules: tuple[str, ...] = ()) -> MicroConfig:
    overrides: dict[str, object] = {}
    for rule in rules:
        key, _, raw = rule.partition("=")
        if key not in PHASE_RULE_PARSERS or not raw:
            raise ValueError(
                f"unknown phase rule override {rule!r}; "
                f"known keys: {sorted(PHASE_RULE_PARSERS)}"
            )
        overrides[key] = PHASE_RULE_PARSERS[key](raw)
    return replace(
        MicroConfig(vocab=256, seed=seed, score_mode="real_rope"), **overrides
    )


def freeze_structurally_unused_parameters(model: MicroPhaseLM) -> tuple[str, ...]:
    """Remove dead treatment coordinates from the trainable point.

    ``MicroAttention`` historically allocated ``position_gain`` for every
    position law.  The real-QK+RoPE treatment never reads it.  Leaving an
    unobserved Euclidean parameter trainable would break the all-compact claim
    while adding no function-space direction.
    """
    frozen: list[str] = []
    for layer, block in enumerate(model.blocks):
        if block.attn.config.position == "gated_broadcast":
            continue
        gain = block.attn.position_gain
        gain.requires_grad_(False)
        frozen.append(f"blocks.{layer}.attn.position_gain")
    return tuple(frozen)


ROLE_SUFFIXES = {
    "weight_angles": ("linear_weight", "embedding_weight", "rms_norm_weight"),
    "bias_angles": ("linear_bias",),
}


def attach_plan_audit(
    mechanism: dict[str, object], plan_audit: dict[str, object] | None
) -> None:
    """Record the consumed plan and refuse silently unmatched families."""

    if plan_audit is None:
        return
    consumed = plan_audit.pop("consumed")
    declared = plan_audit.pop("declared")
    assert isinstance(consumed, set) and isinstance(declared, set)
    unmatched = {f"{path}:{role}" for path, role in declared} - {
        f"{path}:{role}" for path, role in consumed
    }
    # Every planned family must resolve to exactly one lifted module family in
    # its correct role; the two spurious roles per weight suffix never match.
    matched_paths = {path for path, _ in consumed}
    declared_paths = {path for path, _ in declared}
    if matched_paths != declared_paths:
        raise ValueError(
            "support plan families missing from the lifted model: "
            f"{sorted(declared_paths - matched_paths)}"
        )
    mechanism["support_plan"] = {
        **plan_audit,
        "consumed_families": len(matched_paths),
        "unconsumed_role_slots": len(unmatched),
    }


def support_plan_policy(
    plan_path: str, variant: Variant
) -> tuple[SupportBoundPolicy, dict[str, object]]:
    """Turn a support-plan JSON into a lift bound policy for one variant."""

    document = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    plan = document["plans"][variant]
    bounds: dict[tuple[str, str], float] = {}
    for family, entry in plan["families"].items():
        module_path, _, suffix = family.rpartition(".")
        for role in ROLE_SUFFIXES[suffix]:
            bounds[(module_path, role)] = float(entry["bound"])
    consumed: set[tuple[str, str]] = set()

    def policy(path: str, role: str) -> float | None:
        key = (path, role)
        if key in bounds:
            consumed.add(key)
            return bounds[key]
        return None

    audit: dict[str, object] = {
        "plan_path": plan_path,
        "plan_law": plan["law"],
        "log_volume_error": plan["log_volume_error"],
        "families": len(plan["families"]),
        "consumed": consumed,
        "declared": set(bounds),
    }
    return policy, audit


def build_model(
    variant: Variant,
    *,
    seed: int,
    probe_tokens: Tensor,
    support_plan: str | None = None,
    phase_rules: tuple[str, ...] = (),
) -> tuple[nn.Module, dict[str, object]]:
    torch.manual_seed(seed)
    bound_policy: SupportBoundPolicy | None = None
    plan_audit: dict[str, object] | None = None
    if support_plan is not None:
        if not is_compact_variant(variant):
            raise ValueError("support plans only apply to compact variants")
        bound_policy, plan_audit = support_plan_policy(support_plan, variant)
    if variant in {"qwen_micro_matched", "qwen_micro_compact"}:
        qwen_model = QwenMicroLM(
            vocab=256,
            config=QwenConfig(
                layers=3,
                model_width=48,
                query_heads=4,
                key_value_heads=1,
                vanilla_intermediate_size=128,
            ),
        )
        if variant == "qwen_micro_matched":
            return qwen_model, {
                "state_domain": "real",
                "learned_parameter_domain": "euclidean",
                "frozen_unobserved_parameters": [],
            }

        qwen_model.eval()
        with torch.no_grad():
            before_logits, _ = qwen_model(probe_tokens)
        report = replace_supported_parameter_modules_with_compact_sine_(
            qwen_model, bound_policy=bound_policy
        )
        with torch.no_grad():
            after_logits, _ = qwen_model(probe_tokens)
        initial_logit_discrepancy = float((before_logits - after_logits).abs().max())
        qwen_model.train()
        assert_all_trainable_parameters_are_compact(qwen_model)
        mechanism = {
            "state_domain": "real",
            "learned_parameter_domain": "product_of_circles",
            "frozen_unobserved_parameters": [],
            "compactification": asdict(report),
            "initial_logit_max_abs_discrepancy": initial_logit_discrepancy,
        }
        attach_plan_audit(mechanism, plan_audit)
        return qwen_model, mechanism

    resolved_phase_config = phase_config(seed, phase_rules)
    phase_model = MicroPhaseLM(resolved_phase_config)
    frozen = freeze_structurally_unused_parameters(phase_model)
    if variant == "phase_realqk_euclidean":
        return phase_model, {
            "state_domain": "torus_S1^31",
            "learned_parameter_domain": "euclidean",
            "frozen_unobserved_parameters": list(frozen),
            "phase_config": asdict(resolved_phase_config),
        }

    phase_model.eval()
    with torch.no_grad():
        before_logits, _ = phase_model(probe_tokens)
    report = replace_linear_maps_with_compact_sine_(
        phase_model, bound_policy=bound_policy
    )
    with torch.no_grad():
        after_logits, _ = phase_model(probe_tokens)
    initial_logit_discrepancy = float((before_logits - after_logits).abs().max())
    phase_model.train()
    assert_all_trainable_parameters_are_compact(phase_model)
    mechanism = {
        "state_domain": "torus_S1^31",
        "learned_parameter_domain": "product_of_circles",
        "frozen_unobserved_parameters": list(frozen),
        "compactification": asdict(report),
        "initial_logit_max_abs_discrepancy": initial_logit_discrepancy,
        "phase_config": asdict(resolved_phase_config),
    }
    attach_plan_audit(mechanism, plan_audit)
    return phase_model, mechanism


def training_grid_bits_by_kind(config: ScreenConfig) -> dict[CompactKind, int]:
    overrides: tuple[tuple[CompactKind, int | None], ...] = (
        ("linear", config.training_grid_linear_bits),
        ("embedding", config.training_grid_embedding_bits),
        ("rms_norm", config.training_grid_rms_norm_bits),
    )
    return {kind: bits for kind, bits in overrides if bits is not None}


def parsed_training_grid_rules(config: ScreenConfig) -> tuple[CircleGridRule, ...]:
    return tuple(CircleGridRule.parse(text) for text in config.training_grid_rules)


def training_grid_is_enabled(config: ScreenConfig) -> bool:
    return (
        config.training_grid_bits is not None
        or bool(training_grid_bits_by_kind(config))
        or bool(config.training_grid_rules)
    )


def compact_parameter_groups(
    model: nn.Module,
    *,
    grid_plan: CompiledCircleGridPlan | None = None,
) -> list[dict[str, object]]:
    groups: list[dict[str, object]] = []
    owned: set[int] = set()
    for module in compact_sine_modules(model):
        kind = compact_module_kind(module)
        for parameter, derivative_scale in module.realized_step_families():
            owned.add(id(parameter))
            base_multiplier = 1.0 / derivative_scale
            group: dict[str, object] = {
                "params": [parameter],
                "base_multiplier": base_multiplier,
                "lr_multiplier": base_multiplier,
                "angle_parameter": parameter,
                "compact_kind": kind,
            }
            if grid_plan is not None:
                group["grid_bits"] = grid_plan.bits_for_parameter(parameter)
            groups.append(group)
    remaining = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in owned
    ]
    if remaining:
        names = {
            id(parameter): name
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        raise AssertionError(
            "compact optimizer found undeclared trainable parameters: "
            f"{[names[id(parameter)] for parameter in remaining]}"
        )
    return groups


def sine_observations(model: nn.Module) -> list[SineObservedParameter]:
    """Name every compact angle family for emitted-coefficient AdamW.

    Completeness is enforced: the observed treatment refuses models with any
    trainable parameter outside a compact sine observation, so optimizer state
    provably lives in emitted coefficient space for the whole model.
    """

    parameter_names = {
        id(parameter): name for name, parameter in model.named_parameters()
    }
    observations: list[SineObservedParameter] = []
    covered: set[int] = set()
    for module in compact_sine_modules(model):
        for parameter, derivative_scale in module.realized_step_families():
            observations.append(
                SineObservedParameter(
                    parameter_names[id(parameter)], parameter, derivative_scale
                )
            )
            covered.add(id(parameter))
    trainable = {
        id(parameter) for parameter in model.parameters() if parameter.requires_grad
    }
    if covered != trainable:
        missing = [
            name
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and id(parameter) not in covered
        ]
        raise ValueError(
            f"observed AdamW requires complete compact coverage; missing {missing}"
        )
    return observations


@torch.no_grad()
def update_live_jacobian_multipliers(
    optimizer: torch.optim.Optimizer,
    *,
    floor: float,
) -> dict[str, float]:
    means: list[float] = []
    multipliers: list[float] = []
    for group in optimizer.param_groups:
        angle = cast(nn.Parameter | None, group.get("angle_parameter"))
        if angle is None:
            continue
        mean_absolute_cosine = float(angle.cos().abs().mean())
        base = float(group["base_multiplier"])
        multiplier = base / max(mean_absolute_cosine, floor)
        group["lr_multiplier"] = multiplier
        means.append(mean_absolute_cosine)
        multipliers.append(multiplier)
    return {
        "jacobian_mean_min": min(means, default=float("nan")),
        "jacobian_mean_mean": sum(means) / len(means) if means else float("nan"),
        "jacobian_mean_max": max(means, default=float("nan")),
        "lr_multiplier_min": min(multipliers, default=float("nan")),
        "lr_multiplier_mean": (
            sum(multipliers) / len(multipliers) if multipliers else float("nan")
        ),
        "lr_multiplier_max": max(multipliers, default=float("nan")),
    }


@torch.no_grad()
def evaluate_bpb(model: nn.Module, data: PreparedData, config: ScreenConfig) -> float:
    model.eval()
    total_loss = 0.0
    total_targets = 0
    for starts in data.evaluation_starts:
        inputs, targets = batch_from(data.validation, starts, config.length)
        logits, _ = model(inputs)
        total_loss += F.cross_entropy(
            logits.flatten(0, 1), targets.flatten(), reduction="sum"
        ).item()
        total_targets += targets.numel()
    model.train()
    return total_loss / total_targets / math.log(2.0)


@torch.no_grad()
def phase_grid_measurements(
    model: nn.Module,
    data: PreparedData,
    config: ScreenConfig,
    *,
    unquantized_bpb: float,
) -> list[dict[str, float | int]]:
    parameters = compact_angle_parameters(model)
    saved = [parameter.detach().clone() for parameter in parameters]
    records: list[dict[str, float | int]] = []
    try:
        for bits in config.phase_grid_bits:
            for parameter, original in zip(parameters, saved, strict=True):
                parameter.copy_(original)
            quantize_compact_parameters_(model, bits=bits)
            maximum_error = 0.0
            mean_error_numerator = 0.0
            scalar_count = 0
            for parameter, original in zip(parameters, saved, strict=True):
                delta = torch.remainder(
                    (parameter.float() - original.float()).abs(), math.tau
                )
                delta = torch.minimum(delta, math.tau - delta)
                maximum_error = max(maximum_error, float(delta.max()))
                mean_error_numerator += float(delta.sum())
                scalar_count += delta.numel()
            bpb = evaluate_bpb(model, data, config)
            records.append(
                {
                    "bits": bits,
                    "roots": 1 << bits,
                    "validation_bpb": bpb,
                    "delta_bpb": bpb - unquantized_bpb,
                    "maximum_angular_error": maximum_error,
                    "mean_angular_error": mean_error_numerator / scalar_count,
                }
            )
    finally:
        for parameter, original in zip(parameters, saved, strict=True):
            parameter.copy_(original)
    return records


def train_variant(
    variant: Variant,
    config: ScreenConfig,
    data: PreparedData,
    *,
    trained_model_sink: list[nn.Module] | None = None,
) -> dict[str, object]:
    probe_starts = torch.arange(config.batch) % (
        data.training.numel() - config.length - 1
    )
    probe_tokens, _ = batch_from(data.training, probe_starts, config.length)
    model, mechanism = build_model(
        variant,
        seed=config.seed,
        probe_tokens=probe_tokens,
        support_plan=config.support_plan if is_compact_variant(variant) else None,
        phase_rules=config.phase_rules,
    )

    if training_grid_is_enabled(config) and not (
        1 <= config.training_grid_start_step <= config.steps
    ):
        raise ValueError(
            "training grid start step must lie inside the requested run: "
            f"got {config.training_grid_start_step} for {config.steps} steps"
        )

    grid_plan: CompiledCircleGridPlan | None = None
    if training_grid_is_enabled(config):
        if not is_compact_variant(variant):
            raise ValueError("finite-grid training requires a compact variant")
        grid_plan = compile_circle_grid_plan(
            model,
            default_bits=config.training_grid_bits,
            bits_by_kind=training_grid_bits_by_kind(config),
            rules=parsed_training_grid_rules(config),
        )
        mechanism["training_grid"] = {
            "start_step": config.training_grid_start_step,
            "offset_strategy": config.training_grid_offset_strategy,
            "update_law": "adamw_proposal_plus_sigma_delta_integer_modular_jumps",
            "optimizer_state_domain": "real_moments_and_error_feedback",
            "compiled_plan": grid_plan.summary(),
        }

    observed_treatment = (
        is_compact_variant(variant) and config.compact_optimizer == "observed"
    )
    if observed_treatment and training_grid_is_enabled(config):
        raise ValueError(
            "the observed treatment and finite-grid training are separate "
            "optimizer laws; request exactly one"
        )
    if observed_treatment:
        optimizer: (
            torch.optim.Optimizer | ErrorFeedbackGridAdamW | SineObservedAdamW
        ) = SineObservedAdamW(
            sine_observations(model),
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
            weight_decay=0.0,
        )
        mechanism["compact_optimizer"] = {
            "treatment": "observed",
            "optimizer_state_domain": "emitted_coefficient",
            "gradient_clip_domain": "emitted_coefficient",
            "update_law": "shadow_adamw_bounded_proposal_nearest_sine_lift",
        }
    elif is_compact_variant(variant):
        optimizer = torch.optim.AdamW(
            compact_parameter_groups(model),
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
            weight_decay=0.0,
        )
        mechanism["compact_optimizer"] = {
            "treatment": "live_cosine",
            "optimizer_state_domain": "angle_representative",
            "gradient_clip_domain": "angle_representative",
            "update_law": "angle_adamw_with_live_mean_cosine_lr_multiplier",
        }
    else:
        optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
            weight_decay=0.0,
        )

    training_generator = torch.Generator().manual_seed(config.seed + 1)
    checkpoints: list[dict[str, float | int]] = []
    checkpoint_steps = {
        1,
        10,
        25,
        50,
        100,
        200,
        300,
        500,
        1000,
        config.steps,
    }
    started = time.perf_counter()
    jacobian_record: dict[str, float] = {}
    observed_hard_stop_hits = 0
    observed_proposal_scalars = 0
    for step in range(1, config.steps + 1):
        if (
            is_compact_variant(variant)
            and training_grid_is_enabled(config)
            and step == config.training_grid_start_step
        ):
            if not isinstance(optimizer, torch.optim.Optimizer):
                raise AssertionError("training grid was activated more than once")
            with torch.no_grad():
                before_grid_logits, _ = model(probe_tokens)
            previous_state = optimizer.state_dict()
            if grid_plan is None:
                raise AssertionError("finite-grid training has no compiled support plan")
            grid_optimizer = ErrorFeedbackGridAdamW(
                compact_parameter_groups(model, grid_plan=grid_plan),
                bits=None,
                lr=config.learning_rate,
                betas=(config.beta1, config.beta2),
                weight_decay=0.0,
                offset_strategy=config.training_grid_offset_strategy,
            )
            grid_optimizer.inner.load_state_dict(previous_state)
            optimizer = grid_optimizer
            with torch.no_grad():
                after_grid_logits, _ = model(probe_tokens)
            training_grid = mechanism["training_grid"]
            assert isinstance(training_grid, dict)
            training_grid["switch_logit_max_abs_discrepancy"] = float(
                (before_grid_logits - after_grid_logits).abs().max()
            )

        if (
            is_compact_variant(variant)
            and not observed_treatment
            and (step == 1 or (step - 1) % config.live_jacobian_every == 0)
        ):
            jacobian_record = update_live_jacobian_multipliers(
                optimizer, floor=config.live_jacobian_floor
            )
        if isinstance(optimizer, SineObservedAdamW):
            optimizer.set_learning_rate(config.learning_rate)
        else:
            for group in optimizer.param_groups:
                group["lr"] = config.learning_rate * float(
                    group.get("lr_multiplier", 1.0)
                )

        starts = torch.randint(
            0,
            data.training.numel() - config.length - 1,
            (config.batch,),
            generator=training_generator,
        )
        inputs, targets = batch_from(data.training, starts, config.length)
        logits, _ = model(inputs)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if isinstance(optimizer, SineObservedAdamW):
            gradient_norm = optimizer.clip_observed_grad_norm_(config.gradient_clip)
        else:
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                [
                    parameter
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ],
                config.gradient_clip,
            )
        optimizer.step()
        if isinstance(optimizer, SineObservedAdamW):
            observed_stats = optimizer.last_statistics
            observed_hard_stop_hits += int(observed_stats["hard_stop_hits"])
            observed_proposal_scalars += int(observed_stats["proposal_scalars"])
        if is_compact_variant(variant):
            retract_compact_parameters_(model)
        if step in checkpoint_steps:
            checkpoints.append(
                {
                    "step": step,
                    "train_bpb": float(loss.detach()) / math.log(2.0),
                    "gradient_norm": float(gradient_norm.detach()),
                }
            )

    elapsed = time.perf_counter() - started
    validation_bpb = evaluate_bpb(model, data, config)
    result: dict[str, object] = {
        "variant": variant,
        "mechanism": mechanism,
        "trainable_parameters": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
        "stored_parameters_total": parameter_count(model),
        "steps": config.steps,
        "targets_seen": config.steps * config.targets_per_update,
        "validation_bpb": validation_bpb,
        "seconds": elapsed,
        "steps_per_second": config.steps / elapsed,
        "checkpoints": checkpoints,
    }
    if is_compact_variant(variant):
        if observed_treatment:
            assert isinstance(optimizer, SineObservedAdamW)
            result["observed_optimizer"] = {
                "hard_stop_hits": observed_hard_stop_hits,
                "proposal_scalars": observed_proposal_scalars,
                "hard_stop_fraction": (
                    observed_hard_stop_hits / observed_proposal_scalars
                    if observed_proposal_scalars
                    else 0.0
                ),
                "terminal": dict(optimizer.last_statistics),
                "terminal_by_parameter": {
                    name: dict(stats)
                    for name, stats in optimizer.last_observation_statistics.items()
                },
            }
        else:
            result["live_jacobian_terminal"] = jacobian_record
        if isinstance(optimizer, ErrorFeedbackGridAdamW):
            result["training_grid_optimizer_terminal"] = dict(
                optimizer.last_statistics
            )
        result["phase_grid"] = phase_grid_measurements(
            model,
            data,
            config,
            unquantized_bpb=validation_bpb,
        )
    if trained_model_sink is not None:
        trained_model_sink.append(model)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--evaluation-batches", type=int, default=24)
    parser.add_argument(
        "--variant",
        action="append",
        choices=(
            "qwen_micro_matched",
            "qwen_micro_compact",
            "phase_realqk_euclidean",
            "phase_realqk_compact",
        ),
        required=True,
    )
    parser.add_argument(
        "--phase-grid-bits",
        type=int,
        action="append",
        default=None,
        help="post-training roots-of-unity grid precision; repeat for a ladder",
    )
    parser.add_argument(
        "--train-grid-bits",
        type=int,
        default=None,
        help=(
            "keep compact learned points on a roots-of-unity grid after every "
            "update using sigma-delta error feedback"
        ),
    )
    parser.add_argument(
        "--train-grid-linear-bits",
        type=int,
        default=None,
        help="override the finite phase grid for compact dense-map parameters",
    )
    parser.add_argument(
        "--train-grid-embedding-bits",
        type=int,
        default=None,
        help="override the finite phase grid for compact embedding parameters",
    )
    parser.add_argument(
        "--train-grid-rms-norm-bits",
        type=int,
        default=None,
        help="override the finite phase grid for compact affine RMSNorm scales",
    )
    parser.add_argument(
        "--train-grid-rule",
        action="append",
        default=None,
        help=(
            "ordered module-path precision override in glob=bits form; "
            "later rules win"
        ),
    )
    parser.add_argument(
        "--train-grid-start-step",
        type=int,
        default=1,
        help="first update performed on the finite phase grid",
    )
    parser.add_argument(
        "--train-grid-offset-strategy",
        choices=("zero", "harmonic_mean"),
        default="zero",
        help=(
            "orientation of each parameter tensor's finite cyclic support; "
            "harmonic_mean chooses the least-disruptive fixed coset at the switch"
        ),
    )
    parser.add_argument(
        "--phase-rule",
        action="append",
        default=None,
        help=(
            "override one MicroConfig rule for the phase arms, key=value; "
            "repeatable, e.g. observation=chord_rms or carrier_round_robin=true"
        ),
    )
    parser.add_argument(
        "--support-plan",
        type=Path,
        default=None,
        help=(
            "support-plan JSON from build_support_plan.py; overrides the "
            "per-family compact lift bounds for compact variants"
        ),
    )
    parser.add_argument(
        "--compact-optimizer",
        choices=("live_cosine", "observed"),
        default="live_cosine",
        help=(
            "compact-arm optimizer treatment: live_cosine keeps angle-space "
            "AdamW with a mean-|cos| learning-rate multiplier; observed stores "
            "AdamW state in the emitted coefficient and lifts bounded "
            "proposals to the nearest sine sheet"
        ),
    )
    arguments = parser.parse_args()
    grid_requested = any(
        value is not None
        for value in (
            arguments.train_grid_bits,
            arguments.train_grid_linear_bits,
            arguments.train_grid_embedding_bits,
            arguments.train_grid_rms_norm_bits,
            arguments.train_grid_rule,
        )
    )
    if grid_requested and arguments.compact_optimizer == "observed":
        parser.error(
            "--compact-optimizer observed and finite-grid training are "
            "separate optimizer laws; request exactly one"
        )
    if grid_requested:
        noncompact = [
            variant
            for variant in arguments.variant
            if not is_compact_variant(cast(Variant, variant))
        ]
        if noncompact:
            parser.error(
                "finite-grid training requires compact variants only; got "
                f"{noncompact}"
            )
    torch.set_num_threads(max(1, arguments.threads))
    config = ScreenConfig(
        corpus=str(arguments.corpus),
        steps=arguments.steps,
        batch=arguments.batch,
        length=arguments.length,
        seed=arguments.seed,
        threads=arguments.threads,
        evaluation_batches=arguments.evaluation_batches,
        compact_optimizer=cast(
            CompactOptimizerTreatment, arguments.compact_optimizer
        ),
        support_plan=(
            str(arguments.support_plan)
            if arguments.support_plan is not None
            else None
        ),
        phase_rules=tuple(arguments.phase_rule or ()),
        phase_grid_bits=tuple(arguments.phase_grid_bits or (4, 6, 8, 10, 12)),
        training_grid_bits=arguments.train_grid_bits,
        training_grid_linear_bits=arguments.train_grid_linear_bits,
        training_grid_embedding_bits=arguments.train_grid_embedding_bits,
        training_grid_rms_norm_bits=arguments.train_grid_rms_norm_bits,
        training_grid_rules=tuple(arguments.train_grid_rule or ()),
        training_grid_start_step=arguments.train_grid_start_step,
        training_grid_offset_strategy=cast(
            GridOffsetStrategy, arguments.train_grid_offset_strategy
        ),
    )
    data = prepare_data(config)
    header = {
        "kind": "header",
        "config": asdict(config),
        "corpus_sha3_12": corpus_sha3_12(arguments.corpus),
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "git_commit": git_commit(),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("w", encoding="utf-8") as sink:
        sink.write(json.dumps(header, sort_keys=True) + "\n")
        print(json.dumps(header, sort_keys=True), flush=True)
        for raw_variant in arguments.variant:
            variant = cast(Variant, raw_variant)
            result = train_variant(variant, config, data)
            record = {"kind": "result", **result}
            sink.write(json.dumps(record, sort_keys=True) + "\n")
            sink.flush()
            print(json.dumps(record, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
