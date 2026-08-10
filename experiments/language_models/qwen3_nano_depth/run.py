#!/usr/bin/env python3
"""Run vanilla-byte Qwen3-nano depth screens.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.tensorboard.writer import SummaryWriter

from phase_the_first.contribution_adjusted_l1 import (
    ContributionAdjustedL1,
    GradientNormRatioController,
    InfluenceDampedL2,
    MatrixL2,
)
from phase_the_first.line_search import select_sgd_line_search_candidate
from phase_the_first.perturbation import select_gaussian_update_candidate
from phase_the_first.phase_scalar_hybrid import (
    CheckpointProvenance,
    DocumentSampler,
    checkpoint_provenance,
    file_sha3_256,
    parse_spans,
    partition_corpus,
)
from phase_the_first.qwen3_nano import (
    ARCHITECTURE_KEY,
    ARCHITECTURE_SCHEMA_VERSION,
    EmbeddingFlavor,
    Qwen3NanoByteLanguageModel,
    parameter_count,
)
from phase_the_first.qwen3_nano import (
    Config as ModelConfig,
)

ROOT = Path(__file__).resolve().parents[3]
MODEL_SOURCE = ROOT / "src" / "phase_the_first" / "qwen3_nano.py"
DEFAULT_CORPUS = ROOT / "data/phase_prose_corpus_v2_20260804T235352NYC_23e139d6c69c.txt"
DEFAULT_SPANS = ROOT / "data/phase_prose_spans_v2_20260804T235352NYC_27e4e4c6bc5d.tsv"

ADAMW_OPTIMIZER_KINDS = frozenset(
    {
        "adamw",
        "adamw_contribution_adjusted_l1",
        "adamw_contribution_adjusted_l1_plus_l2",
        "adamw_influence_damped_l2",
    }
)
CONTRIBUTION_L1_OPTIMIZER_KINDS = frozenset(
    {
        "adamw_contribution_adjusted_l1",
        "adamw_contribution_adjusted_l1_plus_l2",
    }
)
CUSTOM_REGULARIZER_OPTIMIZER_KINDS = CONTRIBUTION_L1_OPTIMIZER_KINDS | {
    "adamw_influence_damped_l2"
}
OPTIMIZER_KINDS = ADAMW_OPTIMIZER_KINDS | {"sgd_line_search"}


@dataclass(frozen=True)
class DepthShape:
    layers: int
    width: int
    intermediate: int


DEPTH_SHAPES = {
    "matched_l4": DepthShape(4, 352, 1179),
    "matched_l8": DepthShape(8, 256, 807),
    "matched_l12": DepthShape(12, 208, 667),
    "fixed_width_l12": DepthShape(12, 256, 807),
}


@dataclass(frozen=True)
class TrainConfig:
    preset: str
    optimizer_kind: str = "adamw"
    seed: int = 5_024_853_525_237_355_514
    steps: int = 5_000
    batch_size: int = 256
    sequence_length: int = 64
    learning_rate: float = 3.0e-4
    minimum_learning_rate: float = 3.0e-5
    warmup_steps: int = 500
    weight_decay: float = 0.1
    gradient_clip: float = 1.0
    evaluation_interval: int = 250
    evaluation_batches: int = 64
    checkpoint_interval: int = 1_000
    compile_model: bool = True
    dtype: str = "bfloat16"
    perturbation_interval: int = 0
    perturbation_sigma: float = 0.0
    perturbation_evaluation_batches: int = 4
    perturbation_minimum_improvement_bpb: float = 0.001
    perturbation_candidate_count: int = 4
    line_search_initial_step: float = 0.1
    line_search_minimum_center_step: float = 1.0e-6
    line_search_maximum_center_step: float = 1.0
    contribution_microbatches: int = 4
    regularizer_gradient_ratio_target: float = 0.1
    regularization_warmup_steps: int = 500
    regularization_ramp_steps: int = 500
    contribution_history_length: int = 64
    controller_history_length: int = 64

    @property
    def targets_per_update(self) -> int:
        return self.batch_size * self.sequence_length


def model_config(train: TrainConfig) -> ModelConfig:
    shape = DEPTH_SHAPES[train.preset]
    return ModelConfig(
        seed=train.seed,
        layers=shape.layers,
        model_width=shape.width,
        query_heads=8,
        key_value_heads=2,
        vanilla_intermediate_size=shape.intermediate,
        phase_intermediate_size=shape.intermediate,
        embedding_flavor=EmbeddingFlavor.VANILLA.value,
    )


def learning_rate(config: TrainConfig, step: int) -> float:
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    progress = min(
        1.0,
        (step - config.warmup_steps) / max(1, config.steps - config.warmup_steps),
    )
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.minimum_learning_rate + cosine * (
        config.learning_rate - config.minimum_learning_rate
    )


def optimizer_groups(model: nn.Module, weight_decay: float) -> list[dict[str, object]]:
    matrices: list[nn.Parameter] = []
    gains: list[nn.Parameter] = []
    for parameter in model.parameters():
        (matrices if parameter.ndim >= 2 else gains).append(parameter)
    return [
        {"params": matrices, "weight_decay": weight_decay},
        {"params": gains, "weight_decay": 0.0},
    ]


@torch.no_grad()
def gradient_l2_norm(parameters: Sequence[nn.Parameter]) -> float:
    gradients = tuple(
        parameter.grad.detach()
        for parameter in parameters
        if parameter.grad is not None
    )
    if not gradients:
        return 0.0
    square_sum = torch.zeros((), device=gradients[0].device, dtype=torch.float64)
    for gradient in gradients:
        square_sum += gradient.double().square().sum()
    return math.sqrt(float(square_sum.item()))


@torch.no_grad()
def evaluate(
    model: nn.Module,
    sampler: DocumentSampler,
    config: TrainConfig,
    device: torch.device,
) -> float:
    model.eval()
    state = sampler.generator.get_state()
    sampler.generator.manual_seed(sampler.seed)
    total = torch.zeros((), device=device)
    for _ in range(config.evaluation_batches):
        x, y, position, document = sampler.sample(config.batch_size)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logits = model(x, position, document).total
            total += F.cross_entropy(logits.flatten(0, 1), y.flatten()).float()
    sampler.generator.set_state(state)
    model.train()
    return (total / config.evaluation_batches / math.log(2.0)).item()


@torch.no_grad()
def probe_bpb(
    model: nn.Module,
    batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    total = torch.zeros((), device=batches[0][0].device)
    for x, y, position, document in batches:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, position, document).total
            total += F.cross_entropy(logits.flatten(0, 1), y.flatten()).float()
    return total / len(batches) / math.log(2.0)


def save_checkpoint(
    path: Path,
    model: Qwen3NanoByteLanguageModel,
    optimizer: torch.optim.Optimizer,
    config: TrainConfig,
    model_configuration: ModelConfig,
    sampler: DocumentSampler,
    contribution_regularizer: ContributionAdjustedL1 | None,
    influence_damped_l2_regularizer: InfluenceDampedL2 | None,
    gradient_ratio_controller: GradientNormRatioController | None,
    l2_gradient_ratio_controller: GradientNormRatioController | None,
    completed_step: int,
    provenance: CheckpointProvenance,
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "architecture_key": ARCHITECTURE_KEY,
            "architecture_schema_version": ARCHITECTURE_SCHEMA_VERSION,
            **provenance.payload(),
            "train_config": asdict(config),
            "model_config": asdict(model_configuration),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": completed_step,
            "sampler_rng": sampler.generator.get_state(),
            "contribution_adjusted_l1": (
                None
                if contribution_regularizer is None
                else contribution_regularizer.state_dict()
            ),
            "influence_damped_l2": (
                None
                if influence_damped_l2_regularizer is None
                else influence_damped_l2_regularizer.state_dict()
            ),
            "gradient_norm_ratio_controller": (
                None
                if gradient_ratio_controller is None
                else gradient_ratio_controller.state_dict()
            ),
            "l2_gradient_norm_ratio_controller": (
                None
                if l2_gradient_ratio_controller is None
                else l2_gradient_ratio_controller.state_dict()
            ),
        },
        temporary,
    )
    temporary.replace(path)


def run(
    config: TrainConfig,
    corpus_path: Path,
    spans_path: Path,
    output_path: Path,
    dashboard_path: Path,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("the wall-clock depth screen requires CUDA")
    perturbations_enabled = config.perturbation_interval > 0
    if perturbations_enabled != (config.perturbation_sigma > 0.0):
        raise ValueError(
            "perturbation interval and sigma must either both be positive or both be zero"
        )
    if config.optimizer_kind not in OPTIMIZER_KINDS:
        raise ValueError(f"unknown optimizer kind: {config.optimizer_kind}")
    if config.optimizer_kind == "sgd_line_search" and perturbations_enabled:
        raise ValueError("SGD line search and Gaussian perturbations are separate arms")
    contribution_l1_enabled = config.optimizer_kind in CONTRIBUTION_L1_OPTIMIZER_KINDS
    influence_damped_l2_enabled = config.optimizer_kind == "adamw_influence_damped_l2"
    custom_regularization_enabled = (
        config.optimizer_kind in CUSTOM_REGULARIZER_OPTIMIZER_KINDS
    )
    l2_regularization_enabled = (
        config.optimizer_kind == "adamw_contribution_adjusted_l1_plus_l2"
    )
    if custom_regularization_enabled and perturbations_enabled:
        raise ValueError(
            "adaptive regularization and Gaussian perturbations are separate arms"
        )
    if (
        custom_regularization_enabled
        and config.batch_size % config.contribution_microbatches != 0
    ):
        raise ValueError("batch size must divide evenly into contribution microbatches")
    if config.checkpoint_interval <= 0:
        raise ValueError("checkpoint interval must be positive")
    if output_path.exists():
        raise FileExistsError(output_path)
    if dashboard_path.exists() and any(dashboard_path.iterdir()):
        raise FileExistsError(dashboard_path)

    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)

    corpus = corpus_path.read_bytes()
    spans = parse_spans(spans_path)
    partitions = partition_corpus(spans, config.sequence_length, 0.05, 4)
    train = DocumentSampler(
        corpus,
        partitions.train,
        "train",
        config.sequence_length,
        device,
        config.seed + 1,
    )
    perturbation_probe = DocumentSampler(
        corpus,
        partitions.train,
        "perturbation probe",
        config.sequence_length,
        device,
        config.seed + 4,
    )
    iid = DocumentSampler(
        corpus,
        partitions.iid_validation,
        "IID validation",
        config.sequence_length,
        device,
        config.seed + 2,
    )
    ood = DocumentSampler(
        corpus,
        partitions.ood_validation,
        "OOD validation",
        config.sequence_length,
        device,
        config.seed + 3,
    )

    architecture = model_config(config)
    raw_model = Qwen3NanoByteLanguageModel(architecture, len(spans)).to(device)
    if config.optimizer_kind in ADAMW_OPTIMIZER_KINDS:
        optimizer: torch.optim.Optimizer = torch.optim.AdamW(
            optimizer_groups(
                raw_model,
                0.0 if custom_regularization_enabled else config.weight_decay,
            ),
            lr=config.learning_rate,
            betas=(0.9, 0.95),
            fused=True,
        )
    else:
        optimizer = torch.optim.SGD(raw_model.parameters(), lr=1.0)
    perturbation_generator = torch.Generator(device=device).manual_seed(config.seed + 5)
    parameters = [parameter for parameter in raw_model.parameters()]
    contribution_regularizer = (
        ContributionAdjustedL1(
            parameters,
            history_length=config.contribution_history_length,
        )
        if contribution_l1_enabled
        else None
    )
    influence_damped_l2_regularizer = (
        InfluenceDampedL2(
            parameters,
            history_length=config.contribution_history_length,
        )
        if influence_damped_l2_enabled
        else None
    )
    microbatch_regularizer = (
        contribution_regularizer
        if contribution_regularizer is not None
        else influence_damped_l2_regularizer
    )
    gradient_ratio_controller = (
        GradientNormRatioController(
            target_ratio=config.regularizer_gradient_ratio_target,
            history_length=config.controller_history_length,
        )
        if custom_regularization_enabled
        else None
    )
    l2_regularizer = MatrixL2(parameters) if l2_regularization_enabled else None
    l2_gradient_ratio_controller = (
        GradientNormRatioController(
            target_ratio=config.regularizer_gradient_ratio_target,
            history_length=config.controller_history_length,
        )
        if l2_regularization_enabled
        else None
    )
    model: nn.Module = raw_model
    if config.compile_model:
        model = cast(
            nn.Module,
            torch.compile(
                raw_model, fullgraph=True, dynamic=False, mode="reduce-overhead"
            ),
        )
    if custom_regularization_enabled:
        # CUDAGraph-backed compiled backwards require stable destination buffers
        # when several microbatch gradients accumulate into one optimizer update.
        for parameter in parameters:
            parameter.grad = torch.zeros_like(parameter)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dashboard_path.mkdir(parents=True, exist_ok=True)
    provenance = checkpoint_provenance(ROOT, MODEL_SOURCE)
    metadata = {
        "event": "start",
        "architecture_key": ARCHITECTURE_KEY,
        "architecture_schema_version": ARCHITECTURE_SCHEMA_VERSION,
        "train_config": asdict(config),
        "model_config": asdict(architecture),
        "parameters": parameter_count(raw_model),
        "targets_per_update": config.targets_per_update,
        "corpus_content_hash": file_sha3_256(corpus_path),
        "split_content_hash": file_sha3_256(spans_path),
        **provenance.payload(),
        "device": torch.cuda.get_device_name(),
        "perturbation_probe_seed": config.seed + 4,
        "perturbation_noise_seed": config.seed + 5,
    }

    training_seconds = 0.0
    perturbation_seconds = 0.0
    perturbation_trials = 0
    perturbation_accepts = 0
    line_search_center_step = config.line_search_initial_step
    line_search_zero_steps = 0
    latest_regularizer_measurement = None
    latest_influence_damped_l2_measurement = None
    latest_influence_motion_measurement = None
    latest_regularizer_gradient_ratio = 0.0
    regularization_scale = 0.0
    latest_applied_regularization_coefficient = 0.0
    latest_task_gradient_norm = 0.0
    latest_l2_measurement = None
    latest_l2_gradient_ratio = 0.0
    latest_applied_l2_coefficient = 0.0
    started = time.perf_counter()
    with (
        output_path.open("x", encoding="utf-8") as log,
        SummaryWriter(log_dir=str(dashboard_path)) as dashboard,
    ):
        log.write(json.dumps(metadata, sort_keys=True) + "\n")
        dashboard.add_text(
            "run/metadata", f"```json\n{json.dumps(metadata, indent=2)}\n```", 0
        )
        dashboard.add_scalar("model/parameters", metadata["parameters"], 0)
        for step in range(config.steps):
            completed = step + 1
            latest_influence_motion_measurement = None
            perturb_this_step = (
                perturbations_enabled and completed % config.perturbation_interval == 0
            )
            rate = (
                learning_rate(config, step)
                if config.optimizer_kind in ADAMW_OPTIMIZER_KINDS
                else line_search_center_step
            )
            if config.optimizer_kind in ADAMW_OPTIMIZER_KINDS:
                for group in optimizer.param_groups:
                    group["lr"] = rate
            x, y, position, document = train.sample(config.batch_size)
            optimizer.zero_grad(set_to_none=not custom_regularization_enabled)
            torch.cuda.synchronize()
            update_started = time.perf_counter()
            if microbatch_regularizer is None:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x, position, document).total
                    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
                loss.backward()
            else:
                microbatch_regularizer.begin_step(config.contribution_microbatches)
                loss = torch.zeros((), device=device)
                microbatch_size = config.batch_size // config.contribution_microbatches
                for start in range(0, config.batch_size, microbatch_size):
                    stop = start + microbatch_size
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        microbatch_logits = model(
                            x[start:stop],
                            position[start:stop],
                            document[start:stop],
                        ).total
                        microbatch_loss = F.cross_entropy(
                            microbatch_logits.flatten(0, 1),
                            y[start:stop].flatten(),
                        )
                    (microbatch_loss / config.contribution_microbatches).backward()
                    microbatch_regularizer.observe_after_backward()
                    loss += microbatch_loss.detach() / config.contribution_microbatches
                microbatch_regularizer.finish_step()
                if gradient_ratio_controller is None:
                    raise AssertionError(
                        "gradient-ratio controller is required for this arm"
                    )
                latest_task_gradient_norm = gradient_l2_norm(parameters)
                prepared_regularizer = (
                    None
                    if contribution_regularizer is None
                    else contribution_regularizer.prepare_penalty()
                )
                prepared_influence_damped_l2 = (
                    None
                    if influence_damped_l2_regularizer is None
                    else influence_damped_l2_regularizer.prepare_penalty()
                )
                if prepared_regularizer is not None:
                    latest_regularizer_measurement = prepared_regularizer.measurement
                    raw_penalty_gradient_norm = (
                        latest_regularizer_measurement.raw_gradient_norm
                    )
                elif prepared_influence_damped_l2 is not None:
                    latest_influence_damped_l2_measurement = (
                        prepared_influence_damped_l2.measurement
                    )
                    raw_penalty_gradient_norm = (
                        latest_influence_damped_l2_measurement.raw_gradient_norm
                    )
                else:
                    raise AssertionError("microbatch regularizer has no penalty")
                gradient_ratio_controller.update(
                    raw_penalty_gradient_norm,
                    latest_task_gradient_norm,
                )
                regularization_scale = (
                    0.0
                    if completed <= config.regularization_warmup_steps
                    else min(
                        1.0,
                        (completed - config.regularization_warmup_steps)
                        / config.regularization_ramp_steps,
                    )
                )
                latest_applied_regularization_coefficient = (
                    regularization_scale * gradient_ratio_controller.lambda_value
                )
                latest_regularizer_gradient_ratio = (
                    latest_applied_regularization_coefficient
                    * raw_penalty_gradient_norm
                    / max(latest_task_gradient_norm, 1.0e-30)
                )
                if l2_regularizer is not None:
                    if l2_gradient_ratio_controller is None:
                        raise AssertionError("matrix L2 requires its controller")
                    latest_l2_measurement = l2_regularizer.measure()
                    l2_gradient_ratio_controller.update(
                        latest_l2_measurement.raw_gradient_norm,
                        latest_task_gradient_norm,
                    )
                    latest_applied_l2_coefficient = (
                        regularization_scale * l2_gradient_ratio_controller.lambda_value
                    )
                    latest_l2_gradient_ratio = (
                        latest_applied_l2_coefficient
                        * latest_l2_measurement.raw_gradient_norm
                        / max(latest_task_gradient_norm, 1.0e-30)
                    )
                if prepared_regularizer is not None:
                    if contribution_regularizer is None:
                        raise AssertionError("prepared L1 has no regularizer")
                    contribution_regularizer.apply_penalty_gradient(
                        prepared_regularizer,
                        latest_applied_regularization_coefficient,
                    )
                elif prepared_influence_damped_l2 is not None:
                    if influence_damped_l2_regularizer is None:
                        raise AssertionError("prepared influence L2 has no regularizer")
                    influence_damped_l2_regularizer.apply_penalty_gradient(
                        prepared_influence_damped_l2,
                        latest_applied_regularization_coefficient,
                    )
                if l2_regularizer is not None:
                    l2_regularizer.apply_penalty_gradient(latest_applied_l2_coefficient)
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                raw_model.parameters(), config.gradient_clip
            )
            pre_update_parameters = (
                [parameter.detach().clone() for parameter in parameters]
                if perturb_this_step or config.optimizer_kind == "sgd_line_search"
                else []
            )
            influence_motion_snapshot = (
                tuple(
                    parameter.detach().clone()
                    for parameter in influence_damped_l2_regularizer.parameters
                )
                if influence_damped_l2_regularizer is not None
                and (completed == 1 or completed % config.evaluation_interval == 0)
                else None
            )
            if config.optimizer_kind in ADAMW_OPTIMIZER_KINDS:
                optimizer.step()
            else:
                model.eval()
                line_search = select_sgd_line_search_candidate(
                    parameters,
                    pre_update_parameters,
                    partial(probe_bpb, model, ((x, y, position, document),)),
                    line_search_center_step,
                    config.weight_decay,
                )
                model.train()
                line_search_zero_steps += int(line_search.selected_step == 0.0)
                if line_search.selected_step == 0.0:
                    line_search_center_step = max(
                        config.line_search_minimum_center_step,
                        0.5 * line_search_center_step,
                    )
                else:
                    line_search_center_step = min(
                        config.line_search_maximum_center_step,
                        max(
                            config.line_search_minimum_center_step,
                            line_search.selected_step,
                        ),
                    )
                line_search_record = {
                    "event": "line_search",
                    "step": completed,
                    "candidate_steps": line_search.candidate_steps,
                    "candidate_bpb": line_search.candidate_losses,
                    "selected_candidate": line_search.selected_candidate,
                    "selected_step": line_search.selected_step,
                    "next_center_step": line_search_center_step,
                    "zero_step_rate": line_search_zero_steps / completed,
                }
                log.write(json.dumps(line_search_record, sort_keys=True) + "\n")
                for tag, value in {
                    "line_search/selected_step": line_search.selected_step,
                    "line_search/next_center_step": line_search_center_step,
                    "line_search/selected_candidate": line_search.selected_candidate,
                    "line_search/zero_step_rate": line_search_record["zero_step_rate"],
                }.items():
                    dashboard.add_scalar(tag, value, completed)

            if (
                influence_damped_l2_regularizer is not None
                and influence_motion_snapshot is not None
            ):
                latest_influence_motion_measurement = (
                    influence_damped_l2_regularizer.measure_motion(
                        influence_motion_snapshot
                    )
                )

            if latest_l2_measurement is not None:
                if l2_gradient_ratio_controller is None:
                    raise AssertionError(
                        "matrix L2 measurement requires its controller"
                    )
                l2_record = {
                    "event": "matrix_l2",
                    "step": completed,
                    "base_coefficient": l2_gradient_ratio_controller.lambda_value,
                    "applied_coefficient": latest_applied_l2_coefficient,
                    "regularization_scale": regularization_scale,
                    "measured_penalty_gradient_ratio": latest_l2_gradient_ratio,
                    "target_penalty_gradient_ratio": (
                        regularization_scale * l2_gradient_ratio_controller.target_ratio
                    ),
                    "raw_penalty": latest_l2_measurement.raw_penalty,
                    "raw_penalty_gradient_norm": (
                        latest_l2_measurement.raw_gradient_norm
                    ),
                    "task_gradient_norm": latest_task_gradient_norm,
                }
                log.write(json.dumps(l2_record, sort_keys=True) + "\n")
                for tag, value in {
                    "matrix_l2/base_coefficient": (
                        l2_gradient_ratio_controller.lambda_value
                    ),
                    "matrix_l2/applied_coefficient": latest_applied_l2_coefficient,
                    "matrix_l2/penalty_gradient_ratio": latest_l2_gradient_ratio,
                    "matrix_l2/target_penalty_gradient_ratio": (
                        regularization_scale * l2_gradient_ratio_controller.target_ratio
                    ),
                    "matrix_l2/raw_penalty": latest_l2_measurement.raw_penalty,
                    "matrix_l2/raw_penalty_gradient_norm": (
                        latest_l2_measurement.raw_gradient_norm
                    ),
                }.items():
                    dashboard.add_scalar(tag, value, completed)
            torch.cuda.synchronize()
            training_seconds += time.perf_counter() - update_started

            if latest_regularizer_measurement is not None:
                if gradient_ratio_controller is None:
                    raise AssertionError(
                        "regularizer measurement requires its controller"
                    )
                regularizer_record = {
                    "event": "contribution_adjusted_l1",
                    "step": completed,
                    "base_coefficient": gradient_ratio_controller.lambda_value,
                    "applied_coefficient": (latest_applied_regularization_coefficient),
                    "regularization_scale": regularization_scale,
                    "measured_penalty_gradient_ratio": (
                        latest_regularizer_gradient_ratio
                    ),
                    "target_penalty_gradient_ratio": (
                        regularization_scale * gradient_ratio_controller.target_ratio
                    ),
                    "raw_penalty": latest_regularizer_measurement.raw_penalty,
                    "raw_penalty_gradient_norm": (
                        latest_regularizer_measurement.raw_gradient_norm
                    ),
                    "task_gradient_norm": latest_task_gradient_norm,
                    "mean_sqrt_contribution": (
                        latest_regularizer_measurement.mean_sqrt_contribution
                    ),
                    "mean_inverse_contribution": (
                        latest_regularizer_measurement.mean_inverse_contribution
                    ),
                }
                log.write(json.dumps(regularizer_record, sort_keys=True) + "\n")
                for tag, value in {
                    "contribution_adjusted_l1/base_coefficient": (
                        gradient_ratio_controller.lambda_value
                    ),
                    "contribution_adjusted_l1/applied_coefficient": (
                        latest_applied_regularization_coefficient
                    ),
                    "contribution_adjusted_l1/penalty_gradient_ratio": (
                        latest_regularizer_gradient_ratio
                    ),
                    "contribution_adjusted_l1/target_penalty_gradient_ratio": (
                        regularization_scale * gradient_ratio_controller.target_ratio
                    ),
                    "contribution_adjusted_l1/raw_penalty": (
                        latest_regularizer_measurement.raw_penalty
                    ),
                    "contribution_adjusted_l1/raw_penalty_gradient_norm": (
                        latest_regularizer_measurement.raw_gradient_norm
                    ),
                    "contribution_adjusted_l1/task_gradient_norm": (
                        latest_task_gradient_norm
                    ),
                    "contribution_adjusted_l1/mean_sqrt_contribution": (
                        latest_regularizer_measurement.mean_sqrt_contribution
                    ),
                    "contribution_adjusted_l1/mean_inverse_contribution": (
                        latest_regularizer_measurement.mean_inverse_contribution
                    ),
                }.items():
                    dashboard.add_scalar(tag, value, completed)

            if latest_influence_damped_l2_measurement is not None:
                if gradient_ratio_controller is None:
                    raise AssertionError(
                        "influence-damped L2 measurement requires its controller"
                    )
                influence_record = {
                    "event": "influence_damped_l2",
                    "step": completed,
                    "base_coefficient": gradient_ratio_controller.lambda_value,
                    "applied_coefficient": (latest_applied_regularization_coefficient),
                    "regularization_scale": regularization_scale,
                    "measured_penalty_gradient_ratio": (
                        latest_regularizer_gradient_ratio
                    ),
                    "target_penalty_gradient_ratio": (
                        regularization_scale * gradient_ratio_controller.target_ratio
                    ),
                    "raw_penalty": (latest_influence_damped_l2_measurement.raw_penalty),
                    "raw_penalty_gradient_norm": (
                        latest_influence_damped_l2_measurement.raw_gradient_norm
                    ),
                    "task_gradient_norm": latest_task_gradient_norm,
                    "mean_influence": (
                        latest_influence_damped_l2_measurement.mean_influence
                    ),
                    "mean_pressure_multiplier": (
                        latest_influence_damped_l2_measurement.mean_pressure_multiplier
                    ),
                    "minimum_pressure_multiplier": (
                        latest_influence_damped_l2_measurement.minimum_pressure_multiplier
                    ),
                    "maximum_pressure_multiplier": (
                        latest_influence_damped_l2_measurement.maximum_pressure_multiplier
                    ),
                }
                log.write(json.dumps(influence_record, sort_keys=True) + "\n")
                for tag, value in {
                    "influence_damped_l2/base_coefficient": (
                        gradient_ratio_controller.lambda_value
                    ),
                    "influence_damped_l2/applied_coefficient": (
                        latest_applied_regularization_coefficient
                    ),
                    "influence_damped_l2/penalty_gradient_ratio": (
                        latest_regularizer_gradient_ratio
                    ),
                    "influence_damped_l2/target_penalty_gradient_ratio": (
                        regularization_scale * gradient_ratio_controller.target_ratio
                    ),
                    "influence_damped_l2/raw_penalty": (
                        latest_influence_damped_l2_measurement.raw_penalty
                    ),
                    "influence_damped_l2/raw_penalty_gradient_norm": (
                        latest_influence_damped_l2_measurement.raw_gradient_norm
                    ),
                    "influence_damped_l2/task_gradient_norm": (
                        latest_task_gradient_norm
                    ),
                    "influence_damped_l2/mean_influence": (
                        latest_influence_damped_l2_measurement.mean_influence
                    ),
                    "influence_damped_l2/mean_pressure_multiplier": (
                        latest_influence_damped_l2_measurement.mean_pressure_multiplier
                    ),
                    "influence_damped_l2/minimum_pressure_multiplier": (
                        latest_influence_damped_l2_measurement.minimum_pressure_multiplier
                    ),
                    "influence_damped_l2/maximum_pressure_multiplier": (
                        latest_influence_damped_l2_measurement.maximum_pressure_multiplier
                    ),
                }.items():
                    dashboard.add_scalar(tag, value, completed)

            if latest_influence_motion_measurement is not None:
                motion_record = {
                    "event": "influence_motion",
                    "step": completed,
                    "update_rms": latest_influence_motion_measurement.update_rms,
                    "nonzero_update_fraction": (
                        latest_influence_motion_measurement.nonzero_update_fraction
                    ),
                    "log_energy_correlation": (
                        latest_influence_motion_measurement.log_energy_correlation
                    ),
                }
                log.write(json.dumps(motion_record, sort_keys=True) + "\n")
                dashboard.add_scalar(
                    "influence_motion/update_rms",
                    latest_influence_motion_measurement.update_rms,
                    completed,
                )
                dashboard.add_scalar(
                    "influence_motion/nonzero_update_fraction",
                    latest_influence_motion_measurement.nonzero_update_fraction,
                    completed,
                )
                if (
                    latest_influence_motion_measurement.log_energy_correlation
                    is not None
                ):
                    dashboard.add_scalar(
                        "influence_motion/log_energy_correlation",
                        latest_influence_motion_measurement.log_energy_correlation,
                        completed,
                    )

            if perturb_this_step:
                perturbation_started = time.perf_counter()
                probe_batches = tuple(
                    perturbation_probe.sample(config.batch_size)
                    for _ in range(config.perturbation_evaluation_batches)
                )
                model.eval()
                perturbation = select_gaussian_update_candidate(
                    parameters,
                    pre_update_parameters,
                    partial(probe_bpb, model, probe_batches),
                    config.perturbation_sigma,
                    perturbation_generator,
                    config.perturbation_minimum_improvement_bpb,
                    config.perturbation_candidate_count,
                )
                model.train()
                torch.cuda.synchronize()
                perturbation_seconds += time.perf_counter() - perturbation_started
                perturbation_trials += 1
                perturbation_accepts += int(perturbation.accepted)
                perturbation_record = {
                    "event": "perturbation",
                    "step": completed,
                    "accepted": perturbation.accepted,
                    "selected_candidate": perturbation.selected_candidate,
                    "candidate_probe_bpb": perturbation.candidate_losses,
                    "ordinary_probe_bpb": perturbation.ordinary_loss,
                    "selected_probe_bpb": perturbation.selected_loss,
                    "probe_bpb_delta": perturbation.selected_loss
                    - perturbation.ordinary_loss,
                    "update_rms": perturbation.update_rms,
                    "candidate_noise_rms": perturbation.candidate_noise_rms,
                    "selected_noise_rms": perturbation.selected_noise_rms,
                    "acceptance_rate": perturbation_accepts / perturbation_trials,
                }
                log.write(json.dumps(perturbation_record, sort_keys=True) + "\n")
                for tag, value in {
                    "perturbation/accepted": int(perturbation.accepted),
                    "perturbation/probe_bpb_delta": perturbation_record[
                        "probe_bpb_delta"
                    ],
                    "perturbation/update_rms": perturbation.update_rms,
                    "perturbation/selected_noise_rms": (
                        perturbation.selected_noise_rms
                    ),
                    "perturbation/selected_candidate": (
                        perturbation.selected_candidate
                    ),
                    "perturbation/acceptance_rate": perturbation_record[
                        "acceptance_rate"
                    ],
                }.items():
                    dashboard.add_scalar(tag, value, completed)

            if completed == 1 or completed % config.evaluation_interval == 0:
                train_bpb = loss.float().item() / math.log(2.0)
                iid_bpb = evaluate(model, iid, config, device)
                ood_bpb = evaluate(model, ood, config, device)
                elapsed = time.perf_counter() - started
                record = {
                    "event": "measurement",
                    "step": completed,
                    "train_bpb": train_bpb,
                    "validation_bpb": iid_bpb,
                    "ood_validation_bpb": ood_bpb,
                    "gradient_norm": float(gradient_norm),
                    "learning_rate": rate,
                    "line_search_center_step": line_search_center_step,
                    "line_search_zero_steps": line_search_zero_steps,
                    "regularizer_base_coefficient": (
                        0.0
                        if gradient_ratio_controller is None
                        else gradient_ratio_controller.lambda_value
                    ),
                    "regularizer_penalty_gradient_ratio": (
                        latest_regularizer_gradient_ratio
                    ),
                    "l2_base_coefficient": (
                        0.0
                        if l2_gradient_ratio_controller is None
                        else l2_gradient_ratio_controller.lambda_value
                    ),
                    "l2_penalty_gradient_ratio": latest_l2_gradient_ratio,
                    "training_seconds": training_seconds,
                    "perturbation_seconds": perturbation_seconds,
                    "perturbation_trials": perturbation_trials,
                    "perturbation_accepts": perturbation_accepts,
                    "experiment_seconds": elapsed,
                    "targets_seen": completed * config.targets_per_update,
                    "targets_per_training_second": (
                        completed * config.targets_per_update / training_seconds
                    ),
                }
                log.write(json.dumps(record, sort_keys=True) + "\n")
                log.flush()
                for tag, value in {
                    "bpb/train": train_bpb,
                    "bpb/validation_iid": iid_bpb,
                    "bpb/validation_ood": ood_bpb,
                    "optimization/gradient_norm": float(gradient_norm),
                    "optimization/learning_rate": rate,
                    "performance/targets_per_training_second": record[
                        "targets_per_training_second"
                    ],
                    "progress/targets_seen": record["targets_seen"],
                }.items():
                    dashboard.add_scalar(tag, value, completed)
                dashboard.flush()
                print(json.dumps(record, sort_keys=True), flush=True)

            if completed % config.checkpoint_interval == 0 or completed == config.steps:
                checkpoint_path = output_path.with_suffix(f".step-{completed:05d}.pt")
                save_checkpoint(
                    checkpoint_path,
                    raw_model,
                    optimizer,
                    config,
                    architecture,
                    train,
                    contribution_regularizer,
                    influence_damped_l2_regularizer,
                    gradient_ratio_controller,
                    l2_gradient_ratio_controller,
                    completed,
                    provenance,
                )
                checkpoint_record = {
                    "event": "checkpoint",
                    "step": completed,
                    "path": str(checkpoint_path),
                }
                log.write(json.dumps(checkpoint_record, sort_keys=True) + "\n")
                log.flush()


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=tuple(DEPTH_SHAPES), required=True)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--spans", type=Path, default=DEFAULT_SPANS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dashboard", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=5_000)
    parser.add_argument("--checkpoint-every", type=int, default=1_000)
    parser.add_argument(
        "--optimizer",
        choices=tuple(sorted(OPTIMIZER_KINDS)),
        default="adamw",
    )
    parser.add_argument("--perturb-every", type=int, default=0)
    parser.add_argument("--perturb-sigma", type=float, default=0.0)
    parser.add_argument("--perturb-eval-batches", type=int, default=4)
    parser.add_argument("--perturb-min-improvement-bpb", type=float, default=0.001)
    parser.add_argument("--perturb-candidates", type=int, default=4)
    parser.add_argument("--contribution-microbatches", type=int, default=4)
    parser.add_argument("--regularizer-gradient-ratio-target", type=float, default=0.1)
    parser.add_argument("--regularization-warmup", type=int, default=500)
    parser.add_argument("--regularization-ramp", type=int, default=500)
    parser.add_argument("--contribution-history", type=int, default=64)
    parser.add_argument("--controller-history", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    run(
        TrainConfig(
            preset=args.preset,
            optimizer_kind=args.optimizer,
            steps=args.steps,
            checkpoint_interval=args.checkpoint_every,
            perturbation_interval=args.perturb_every,
            perturbation_sigma=args.perturb_sigma,
            perturbation_evaluation_batches=args.perturb_eval_batches,
            perturbation_minimum_improvement_bpb=args.perturb_min_improvement_bpb,
            perturbation_candidate_count=args.perturb_candidates,
            contribution_microbatches=args.contribution_microbatches,
            regularizer_gradient_ratio_target=(args.regularizer_gradient_ratio_target),
            regularization_warmup_steps=args.regularization_warmup,
            regularization_ramp_steps=args.regularization_ramp,
            contribution_history_length=args.contribution_history,
            controller_history_length=args.controller_history,
        ),
        args.corpus,
        args.spans,
        args.output,
        args.dashboard,
    )


if __name__ == "__main__":
    main()
