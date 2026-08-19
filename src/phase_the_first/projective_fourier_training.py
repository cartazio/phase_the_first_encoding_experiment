"""Reproducible real-corpus training for the half-prime C257 language model.

The optimized objective is byte cross-entropy plus an explicit radial group-L1
penalty over the 128 informative complex bins.  The one-dimensional real DC
sink is excluded from that regularizer and from terminal readout by the model.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import queue
import random
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple, TextIO, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch._inductor.runtime.cache_dir_utils import cache_dir as inductor_cache_dir

from .corpus_sampling import (
    DocumentRunSampler,
    DocumentSampler,
    PackedByteCorpus,
    Segment,
    exposure_budget,
    map_corpus,
)
from .packing import tensor_content_hash
from .perturbation import (
    UpdateConeDistribution,
    UpdateConeResult,
    select_update_cone_candidate,
)
from .phase_scalar_hybrid import (
    checkpoint_provenance,
    file_sha3_256,
    parse_spans,
    partition_corpus,
)
from .prime_phase_pipeline import (
    ProducerFailure,
    ReadyMessage,
    ReadySlot,
    chunk_ranges,
)
from .projective_fourier_language_model import (
    ARCHITECTURE_KEY,
    ARCHITECTURE_SCHEMA_VERSION,
    DEFAULT_PROJECTIVE_FOURIER_CONFIG,
    PROJECTIVE_FOURIER_BINS,
    PROJECTIVE_FOURIER_REAL_DIMENSIONS,
    ProjectiveFourierConfig,
    ProjectiveFourierLanguageModel,
)
from .training_schedule import logarithmic_event_steps, periodic_event_steps

REQUIRED_TORCH_VERSION = "2.14.0a0+gitb1b3de0"
REQUIRED_TORCH_GIT_COMMIT = "b1b3de07761d51bdaedde6ecb192761e40712cff"
REQUIRED_TORCH_CUDA_VERSION = "13.3"
REQUIRED_CPU_INTRAOP_THREADS = 1


def configure_patched_torch_runtime() -> dict[str, object]:
    """Enforce Carter's patched GPU build and single-threaded CPU contract."""

    if torch.__version__ != REQUIRED_TORCH_VERSION:
        raise RuntimeError(
            f"Torch {torch.__version__!r} is not required build {REQUIRED_TORCH_VERSION!r}"
        )
    if torch.version.git_version != REQUIRED_TORCH_GIT_COMMIT:
        raise RuntimeError("Torch Git commit lacks the mandatory Inductor patch")
    if torch.version.cuda != REQUIRED_TORCH_CUDA_VERSION:
        raise RuntimeError("Torch CUDA build differs from the mandatory patched wheel")
    if not torch.cuda.is_available():
        raise RuntimeError("patched Torch cannot access CUDA")
    torch.set_num_threads(REQUIRED_CPU_INTRAOP_THREADS)
    if torch.get_num_threads() != REQUIRED_CPU_INTRAOP_THREADS:
        raise RuntimeError("Torch failed to enter the required single CPU thread mode")
    return {
        "version": torch.__version__,
        "git_commit": torch.version.git_version,
        "cuda_version": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "cpu_intraop_threads": torch.get_num_threads(),
    }


@dataclass(frozen=True)
class ProjectiveFourierTrainingConfig:
    """Source-matched 1K screen at the exact approximately-20M tier."""

    seed: int = 1_847_293_651
    steps: int = 1_000
    logical_batch_size: int = 41
    sequence_length: int = 257
    physical_cap: int = 8
    host_slots: int = 2
    learning_rate: float = 3.0e-4
    weight_decay: float = 0.1
    radial_l1_coefficient: float = 1.0e-4
    depth_query_l1_coefficient: float = 1.0e-5
    grad_clip: float = 1.0
    validation_interval: int = 250
    eval_batches: int = 4
    compile_model: bool = True
    dtype: str = "float32"
    two_back_skip: bool = False
    initial_two_back_mass: float = 0.05
    block_attn_res: bool = False
    attn_res_block_size: int = 4
    update_cone_interval: int = 0
    update_cone_distribution: str = "none"
    update_cone_radial_sigma: float = 0.1
    update_cone_angular_sigma: float = 0.05
    update_cone_angular_aperture: float = 0.25
    update_cone_candidate_count: int = 2
    update_cone_eval_batches: int = 1
    update_cone_minimum_improvement_bpb: float = 0.0
    update_cone_gaussian_clip: float = 2.0
    update_cone_binomial_trials: int = 8

    @property
    def targets_per_update(self) -> int:
        return self.logical_batch_size * self.sequence_length

    def model_config(self) -> ProjectiveFourierConfig:
        base = DEFAULT_PROJECTIVE_FOURIER_CONFIG
        return ProjectiveFourierConfig(
            real_dimensions=base.real_dimensions,
            attention_bins=base.attention_bins,
            attention_heads=base.attention_heads,
            hidden_bins=base.hidden_bins,
            layers=base.layers,
            two_back_skip=self.two_back_skip,
            initial_two_back_mass=self.initial_two_back_mass,
            block_attn_res=self.block_attn_res,
            attn_res_block_size=self.attn_res_block_size,
        )


class ProjectiveFourierObjectiveMeasurement(NamedTuple):
    loss: Tensor
    cross_entropy: Tensor
    radial_group_l1: Tensor
    depth_query_l1: Tensor
    resultant_magnitude: Tensor
    normalized_coherence: Tensor
    effective_concentration: Tensor
    logit_rms: Tensor
    entropy: Tensor
    logit_scale: Tensor


class ProjectiveFourierTrainingObjective(nn.Module):
    """Keep both likelihood and radial pressure inside the compiled graph."""

    def __init__(
        self,
        model: ProjectiveFourierLanguageModel,
        radial_l1_coefficient: float,
        depth_query_l1_coefficient: float,
    ) -> None:
        super().__init__()
        if not math.isfinite(radial_l1_coefficient) or radial_l1_coefficient < 0.0:
            raise ValueError("radial L1 coefficient must be finite and nonnegative")
        if (
            not math.isfinite(depth_query_l1_coefficient)
            or depth_query_l1_coefficient < 0.0
        ):
            raise ValueError("depth-query L1 coefficient must be finite and nonnegative")
        self.model = model
        self.radial_l1_coefficient = radial_l1_coefficient
        self.depth_query_l1_coefficient = depth_query_l1_coefficient

    def forward(
        self, tokens: Tensor, targets: Tensor
    ) -> ProjectiveFourierObjectiveMeasurement:
        prediction = self.model.forward_bytes(tokens)
        cross_entropy = F.cross_entropy(
            prediction.byte.values.flatten(0, 1), targets.flatten()
        )
        radial = prediction.radial_group_l1
        depth_query = prediction.depth_query_l1
        loss = (
            cross_entropy
            + self.radial_l1_coefficient * radial
            + self.depth_query_l1_coefficient * depth_query
        )
        telemetry = prediction.readout
        return ProjectiveFourierObjectiveMeasurement(
            loss,
            cross_entropy,
            radial,
            depth_query,
            telemetry.resultant_magnitude,
            telemetry.normalized_coherence,
            telemetry.effective_concentration,
            telemetry.logit_rms,
            telemetry.entropy,
            telemetry.logit_scale,
        )


class PinnedByteBatchSlot:
    """One reusable pinned byte-only logical batch."""

    def __init__(self, logical_batch_size: int, sequence_length: int) -> None:
        if logical_batch_size < 1 or sequence_length < 1:
            raise ValueError("batch and sequence lengths must be positive")
        shape = (logical_batch_size, sequence_length)
        self.tokens = torch.empty(shape, dtype=torch.int64, pin_memory=True)
        self.targets = torch.empty(shape, dtype=torch.int64, pin_memory=True)

    def fill(self, tokens: Tensor, targets: Tensor) -> None:
        if tokens.device.type != "cpu" or targets.device.type != "cpu":
            raise ValueError("pipeline producer requires host corpus samples")
        if tokens.shape != self.tokens.shape or targets.shape != self.targets.shape:
            raise ValueError("sample shape differs from pinned batch slot")
        self.tokens.copy_(tokens)
        self.targets.copy_(targets)

    def device_chunk(
        self, start: int, stop: int, device: torch.device
    ) -> tuple[Tensor, Tensor]:
        section = slice(start, stop)
        return (
            self.tokens[section].to(device=device, non_blocking=True),
            self.targets[section].to(device=device, non_blocking=True),
        )


def validate_training_config(config: ProjectiveFourierTrainingConfig) -> None:
    if config.steps < 1:
        raise ValueError("training steps must be positive")
    if config.logical_batch_size < 1 or config.sequence_length < 1:
        raise ValueError("batch and sequence lengths must be positive")
    if config.sequence_length > 257:
        raise ValueError("exact C257 position characters support at most 257 tokens")
    if not 1 <= config.physical_cap <= config.logical_batch_size:
        raise ValueError("physical cap must lie inside the logical batch")
    if not 1 <= config.host_slots <= 8:
        raise ValueError("host slots must lie in 1..8")
    if config.validation_interval < 1 or config.eval_batches < 1:
        raise ValueError("validation settings must be positive")
    if config.dtype not in {"float16", "bfloat16", "float32"}:
        raise ValueError("dtype must be float16, bfloat16, or float32")
    for value, label, allow_zero in (
        (config.learning_rate, "learning rate", False),
        (config.weight_decay, "weight decay", True),
        (config.radial_l1_coefficient, "radial L1 coefficient", True),
        (config.depth_query_l1_coefficient, "depth-query L1 coefficient", True),
        (config.grad_clip, "gradient clip", False),
    ):
        if not math.isfinite(value) or value < 0.0 or (not allow_zero and value == 0.0):
            raise ValueError(f"{label} must be finite and {'nonnegative' if allow_zero else 'positive'}")
    cone_enabled = config.update_cone_distribution != "none"
    if config.update_cone_interval < 0:
        raise ValueError("update-cone interval must be nonnegative")
    if cone_enabled != (config.update_cone_interval > 0):
        raise ValueError("update-cone distribution and interval must be enabled together")
    if config.update_cone_distribution not in {
        "none",
        "clipped_gaussian",
        "centered_binomial",
    }:
        raise ValueError("unknown update-cone distribution")
    if config.update_cone_candidate_count < 2:
        raise ValueError("update-cone candidates must include Adam plus a neighbor")
    if config.update_cone_eval_batches < 1:
        raise ValueError("update-cone evaluation batches must be positive")
    if config.update_cone_binomial_trials < 1:
        raise ValueError("update-cone binomial trials must be positive")
    for value, label in (
        (config.update_cone_radial_sigma, "update-cone radial sigma"),
        (config.update_cone_angular_sigma, "update-cone angular sigma"),
        (config.update_cone_minimum_improvement_bpb, "update-cone improvement"),
    ):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{label} must be finite and nonnegative")
    if cone_enabled and (
        config.update_cone_radial_sigma == 0.0
        and config.update_cone_angular_sigma == 0.0
    ):
        raise ValueError("enabled update cone needs radial or angular noise")
    if (
        not math.isfinite(config.update_cone_angular_aperture)
        or not 0.0 < config.update_cone_angular_aperture <= math.pi
    ):
        raise ValueError("update-cone aperture must lie in (0, pi]")
    if (
        not math.isfinite(config.update_cone_gaussian_clip)
        or config.update_cone_gaussian_clip <= 0.0
    ):
        raise ValueError("update-cone Gaussian clip must be finite and positive")
    config.model_config()


def _torch_dtype(name: str) -> torch.dtype:
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


def checkpoint_config_record(
    config: ProjectiveFourierTrainingConfig,
) -> dict[str, object]:
    """Return a restricted-loader-safe primitive configuration mapping."""

    return cast(dict[str, object], asdict(config))


def model_config_record(config: ProjectiveFourierConfig) -> dict[str, object]:
    return cast(dict[str, object], asdict(config))


def projective_optimizer_parameter_groups(
    model: nn.Module, weight_decay: float
) -> list[dict[str, object]]:
    """Decay matrix weights, not scalar/vector gains or simplex logits."""

    if not math.isfinite(weight_decay) or weight_decay < 0.0:
        raise ValueError("weight decay must be finite and nonnegative")
    decay = [parameter for parameter in model.parameters() if parameter.ndim >= 2]
    no_decay = [parameter for parameter in model.parameters() if parameter.ndim < 2]
    covered = [*decay, *no_decay]
    if len({id(parameter) for parameter in covered}) != len(covered):
        raise AssertionError("optimizer parameter groups overlap")
    if {id(parameter) for parameter in covered} != {
        id(parameter) for parameter in model.parameters()
    }:
        raise AssertionError("optimizer parameter groups do not cover the model")
    return [
        {
            "params": decay,
            "weight_decay": weight_decay,
            "optimizer_role": "matrix_weights",
        },
        {
            "params": no_decay,
            "weight_decay": 0.0,
            "optimizer_role": "gains_biases_and_simplex_logits",
        },
    ]


def optimizer_group_record(
    model: nn.Module, weight_decay: float
) -> list[dict[str, object]]:
    groups = projective_optimizer_parameter_groups(model, weight_decay)
    return [
        {
            "optimizer_role": cast(str, group["optimizer_role"]),
            "parameter_tensors": len(cast(list[nn.Parameter], group["params"])),
            "parameters": sum(
                parameter.numel()
                for parameter in cast(list[nn.Parameter], group["params"])
            ),
            "weight_decay": cast(float, group["weight_decay"]),
        }
        for group in groups
    ]


def source_hash_manifest(root: Path) -> dict[str, str]:
    """Hash candidate-specific and training-critical local source files."""

    relative_paths = (
        "src/phase_the_first/corpus_sampling.py",
        "src/phase_the_first/packing.py",
        "src/phase_the_first/perturbation.py",
        "src/phase_the_first/phase_scalar_hybrid.py",
        "src/phase_the_first/prime_phase_pipeline.py",
        "src/phase_the_first/prime_phase_language_model.py",
        "src/phase_the_first/projective_fourier_basis.py",
        "src/phase_the_first/projective_fourier_language_model.py",
        "src/phase_the_first/projective_fourier_training.py",
        "src/phase_the_first/semantic_coordinates.py",
        "src/phase_the_first/training_schedule.py",
        "experiments/language_models/projective_fourier_c257/run.py",
        "experiments/language_models/projective_fourier_c257/windows/launch_detached.ps1",
        "experiments/language_models/projective_fourier_c257/windows/run_detached_worker.ps1",
        "scripts/verify_patched_torch.py",
        "toolchains/pytorch/patched_torch.toml",
        "toolchains/pytorch/sync_native_windows.ps1",
    )
    return {
        relative: file_sha3_256(root / relative) for relative in relative_paths
    }


def _build_cache_snapshot(root: Path) -> dict[Path, tuple[int, int]]:
    snapshot: dict[Path, tuple[int, int]] = {}
    for path in root.rglob("*"):
        try:
            stat = path.stat()
        except OSError:
            continue
        if path.is_file():
            snapshot[path] = (stat.st_mtime_ns, stat.st_size)
    return snapshot


def _publish_build_activity(
    log: TextIO,
    stop: threading.Event,
    started: float,
    cpu_started: float,
    cache_root: Path,
    baseline: dict[Path, tuple[int, int]],
) -> None:
    while not stop.wait(5.0):
        current = _build_cache_snapshot(cache_root)
        materialized = {
            path: signature
            for path, signature in current.items()
            if baseline.get(path) != signature
        }
        record = {
            "event": "build_activity",
            "step": 0,
            "build/artifacts_materialized": len(materialized),
            "build/artifact_bytes": sum(size for _, size in materialized.values()),
            "time/build_cpu_seconds": time.process_time() - cpu_started,
            "time/build_seconds": time.perf_counter() - started,
        }
        try:
            log.write(json.dumps(record, sort_keys=True) + "\n")
            log.flush()
            print(json.dumps(record, sort_keys=True), flush=True)
        except (OSError, ValueError):
            return


class EvaluationMeasurement(NamedTuple):
    cross_entropy_bpb: float
    radial_group_l1: float
    depth_query_l1: float


@torch.no_grad()
def _evaluate(
    model: ProjectiveFourierLanguageModel,
    objective: ProjectiveFourierTrainingObjective,
    sampler: DocumentSampler,
    config: ProjectiveFourierTrainingConfig,
    device: torch.device,
) -> EvaluationMeasurement:
    was_training = model.training
    model.eval()
    sampler_state = sampler.state_dict()
    sampler.reset()
    slot = PinnedByteBatchSlot(config.logical_batch_size, config.sequence_length)
    chunks = chunk_ranges(config.logical_batch_size, config.physical_cap)
    total_cross_entropy = 0.0
    total_radial = 0.0
    total_depth_query = 0.0
    for _ in range(config.eval_batches):
        tokens, targets, _, _ = sampler.sample_source(config.logical_batch_size)
        slot.fill(tokens, targets)
        for start, stop in chunks:
            weight = (stop - start) / config.logical_batch_size
            measurement = objective(*slot.device_chunk(start, stop, device))
            total_cross_entropy += weight * float(measurement.cross_entropy.detach())
            total_radial += weight * float(measurement.radial_group_l1.detach())
            total_depth_query += weight * float(measurement.depth_query_l1.detach())
    sampler.load_state_dict(sampler_state)
    model.train(was_training)
    return EvaluationMeasurement(
        total_cross_entropy / config.eval_batches / math.log(2.0),
        total_radial / config.eval_batches,
        total_depth_query / config.eval_batches,
    )


@torch.no_grad()
def _fixed_probe_bpb(
    objective: ProjectiveFourierTrainingObjective,
    batches: tuple[tuple[Tensor, Tensor], ...],
    chunks: tuple[tuple[int, int], ...],
) -> Tensor:
    total = torch.zeros((), device=batches[0][0].device, dtype=torch.float32)
    logical_batch_size = batches[0][0].shape[0]
    for tokens, targets in batches:
        if tokens.shape[0] != logical_batch_size or targets.shape != tokens.shape:
            raise ValueError("update-cone probe batches must have one fixed shape")
        for start, stop in chunks:
            measurement = objective(tokens[start:stop], targets[start:stop])
            total += (
                (stop - start)
                / logical_batch_size
                * measurement.cross_entropy.float()
            )
    return total / len(batches) / math.log(2.0)


PythonRandomState = tuple[int, tuple[int, ...], float | None]


def save_checkpoint(
    path: Path,
    model: ProjectiveFourierLanguageModel,
    optimizer: torch.optim.Optimizer,
    sampler_state: dict[str, Tensor],
    completed_step: int,
    config: ProjectiveFourierTrainingConfig,
    metadata: dict[str, object],
    update_cone_state: dict[str, Tensor] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "architecture_key": ARCHITECTURE_KEY,
            "architecture_schema_version": ARCHITECTURE_SCHEMA_VERSION,
            "config": checkpoint_config_record(config),
            "model_config": model_config_record(model.config),
            "metadata": metadata,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "sampler": sampler_state,
            "step": completed_step,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "python_rng": random.getstate(),
            "update_cone": {} if update_cone_state is None else update_cone_state,
        },
        temporary,
    )
    os.replace(temporary, path)


def restore_checkpoint(
    path: Path,
    model: ProjectiveFourierLanguageModel,
    optimizer: torch.optim.Optimizer,
    train_sampler: DocumentRunSampler,
    config: ProjectiveFourierTrainingConfig,
    update_cone_probe: DocumentSampler | None = None,
    update_cone_generator: torch.Generator | None = None,
) -> tuple[int, dict[str, object]]:
    payload = cast(
        dict[str, object], torch.load(path, map_location="cpu", weights_only=True)
    )
    if payload.get("architecture_key") != ARCHITECTURE_KEY:
        raise ValueError("resume checkpoint architecture differs")
    if payload.get("architecture_schema_version") != ARCHITECTURE_SCHEMA_VERSION:
        raise ValueError("resume checkpoint architecture schema differs")
    if payload.get("model_config") != model_config_record(model.config):
        raise ValueError("resume checkpoint model configuration differs")
    saved_config = cast(dict[str, object], payload["config"])
    default_config = checkpoint_config_record(ProjectiveFourierTrainingConfig())
    for key, value in checkpoint_config_record(config).items():
        saved_value = saved_config.get(key, default_config[key])
        if key != "steps" and saved_value != value:
            raise ValueError(f"resume configuration differs at {key}")
    start_step = cast(int, payload["step"])
    if config.steps <= start_step:
        raise ValueError("target steps must exceed the resume checkpoint step")
    model.load_state_dict(cast(dict[str, Tensor], payload["model"]), strict=True)
    optimizer.load_state_dict(cast(dict[str, object], payload["optimizer"]))
    train_sampler.load_state_dict(cast(dict[str, Tensor], payload["sampler"]))
    torch.set_rng_state(cast(Tensor, payload["torch_rng"]))
    torch.cuda.set_rng_state_all(cast(list[Tensor], payload["cuda_rng"]))
    random.setstate(cast(PythonRandomState, payload["python_rng"]))
    update_cone_state = cast(dict[str, Tensor], payload.get("update_cone", {}))
    if config.update_cone_distribution != "none":
        if update_cone_probe is None or update_cone_generator is None:
            raise ValueError("enabled update cone requires resumable probe state")
        if set(update_cone_state) != {"probe_generator", "proposal_generator"}:
            raise ValueError("checkpoint lacks exact update-cone stochastic state")
        update_cone_probe.load_state_dict(
            {"generator": update_cone_state["probe_generator"]}
        )
        update_cone_generator.set_state(update_cone_state["proposal_generator"])
    elif update_cone_state:
        raise ValueError("disabled update cone cannot restore active cone state")
    return start_step, cast(dict[str, object], payload["metadata"])


def _build_samplers(
    packed: PackedByteCorpus,
    spans_path: Path,
    config: ProjectiveFourierTrainingConfig,
    device: torch.device,
) -> tuple[
    DocumentRunSampler,
    DocumentSampler,
    DocumentSampler,
    DocumentSampler,
    list[Segment],
]:
    partitions = partition_corpus(parse_spans(spans_path), config.sequence_length, 0.05, 4)
    train = DocumentRunSampler(
        packed,
        partitions.train,
        "real training documents",
        config.sequence_length,
        device,
        config.seed + 1,
    )
    iid = DocumentSampler(
        packed,
        partitions.iid_validation,
        "IID validation",
        config.sequence_length,
        device,
        config.seed + 2,
    )
    ood = DocumentSampler(
        packed,
        partitions.ood_validation,
        "held-book validation",
        config.sequence_length,
        device,
        config.seed + 3,
    )
    update_cone_probe = DocumentSampler(
        packed,
        partitions.iid_validation,
        "update-cone probe",
        config.sequence_length,
        device,
        config.seed + 4,
    )
    return train, iid, ood, update_cone_probe, partitions.train


def run(
    config: ProjectiveFourierTrainingConfig,
    corpus_path: Path,
    spans_path: Path,
    output_path: Path,
    checkpoint_path: Path,
    resume_path: Path | None = None,
) -> None:
    """Train from scratch or resume exact sampler/optimizer/RNG state."""

    validate_training_config(config)
    torch_runtime = configure_patched_torch_runtime()
    if output_path.exists() or checkpoint_path.exists():
        raise FileExistsError("a new run requires new output and checkpoint paths")
    if resume_path is not None and not resume_path.is_file():
        raise FileNotFoundError(resume_path)

    device = torch.device("cuda")
    dtype = _torch_dtype(config.dtype)
    if dtype is torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("bfloat16 training requires CUDA BF16 support")
    torch.set_float32_matmul_precision("high")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)

    packed = map_corpus(corpus_path, device, force_host=True)
    (
        train,
        iid_validation,
        ood_validation,
        update_cone_probe,
        train_segments,
    ) = _build_samplers(packed, spans_path, config, device)
    slots = tuple(
        PinnedByteBatchSlot(config.logical_batch_size, config.sequence_length)
        for _ in range(config.host_slots)
    )
    free_slots: queue.Queue[int] = queue.Queue()
    ready_slots: queue.Queue[ReadyMessage] = queue.Queue(maxsize=config.host_slots)
    for slot_index in range(config.host_slots):
        free_slots.put(slot_index)

    model = ProjectiveFourierLanguageModel(config.model_config()).to(
        device=device, dtype=dtype
    )
    eager_objective = ProjectiveFourierTrainingObjective(
        model, config.radial_l1_coefficient, config.depth_query_l1_coefficient
    )
    training_objective: nn.Module = eager_objective
    if config.compile_model:
        training_objective = cast(
            nn.Module,
            torch.compile(
                eager_objective,
                fullgraph=True,
                dynamic=False,
                mode="default",
            ),
        )
    optimizer = torch.optim.AdamW(
        projective_optimizer_parameter_groups(model, config.weight_decay),
        lr=config.learning_rate,
        betas=(0.9, 0.95),
        fused=True,
    )
    parameters = tuple(model.parameters())
    update_cone_generator = torch.Generator(device=device).manual_seed(config.seed + 5)
    start_step = 0
    resumed_metadata: dict[str, object] | None = None
    if resume_path is not None:
        start_step, resumed_metadata = restore_checkpoint(
            resume_path,
            model,
            optimizer,
            train,
            config,
            update_cone_probe,
            update_cone_generator,
        )
    updates_to_run = config.steps - start_step

    def produce() -> None:
        try:
            for _ in range(updates_to_run):
                slot_index = free_slots.get()
                started = time.perf_counter()
                tokens, targets, _, _ = train.sample_source(config.logical_batch_size)
                slots[slot_index].fill(tokens, targets)
                ready_slots.put(
                    ReadySlot(
                        slot_index,
                        time.perf_counter() - started,
                        train.state_dict(),
                    )
                )
        except Exception as error:  # noqa: BLE001 - ferry failures to consumer
            ready_slots.put(ProducerFailure(error))

    producer = threading.Thread(
        target=produce, name="projective-fourier-batch-producer", daemon=True
    )
    producer.start()

    root = Path(__file__).resolve().parents[2]
    model_source = root / "src" / "phase_the_first" / "projective_fourier_language_model.py"
    provenance = checkpoint_provenance(root, model_source)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    attn_res_parameters = (
        (2 * config.model_config().layers + 1)
        * (PROJECTIVE_FOURIER_REAL_DIMENSIONS + PROJECTIVE_FOURIER_BINS)
        if config.block_attn_res
        else 0
    )
    expected_parameters = (
        20_026_903 + (2 if config.two_back_skip else 0) + attn_res_parameters
    )
    if parameter_count != expected_parameters:
        raise AssertionError(
            f"exact candidate parameter count changed: {parameter_count} != {expected_parameters}"
        )
    exposure = exposure_budget(train_segments, config.sequence_length)
    metadata: dict[str, object] = {
        "event": "start",
        "architecture_key": ARCHITECTURE_KEY,
        "architecture_schema_version": ARCHITECTURE_SCHEMA_VERSION,
        "config": checkpoint_config_record(config),
        "model_config": model_config_record(model.config),
        "corpus_path": str(corpus_path.resolve()),
        "corpus_content_hash": packed.sha3_256,
        "corpus_content_hash_source": packed.sha3_256_source,
        "spans_path": str(spans_path.resolve()),
        "spans_content_hash": file_sha3_256(spans_path),
        "parameters": parameter_count,
        "parameter_groups": optimizer_group_record(model, config.weight_decay),
        "activation_regularizer": {
            "name": "mean_informative_complex_bin_radius_l1",
            "coefficient": config.radial_l1_coefficient,
            "included_bins": list(range(1, 129)),
            "excluded_coordinates": ["dc_k0"],
        },
        "depth_query_regularizer": {
            "name": "mean_absolute_real_depth_covector",
            "coefficient": config.depth_query_l1_coefficient,
            "applies_to": "block_attn_res_pseudo_queries",
        },
        "optimizer": {"name": "AdamW", "betas": [0.9, 0.95], "fused": True},
        "update_cone": {
            "enabled": config.update_cone_distribution != "none",
            "distribution": config.update_cone_distribution,
            "axis": "exact_adamw_parameter_displacement",
            "candidate_zero": "exact_adamw_update",
            "acceptance": "greedy_fixed_probe_rejection_not_hastings",
            "probe_objective": "iid_byte_cross_entropy_bpb",
            "proposal_seed": config.seed + 5,
            "probe_seed": config.seed + 4,
        },
        "schedule": "fixed",
        "precision": f"{config.dtype}_parameters_compute_and_loss",
        "compile": {
            "enabled": config.compile_model,
            "fullgraph": True,
            "dynamic": False,
            "mode": "default",
        },
        "input_byte_codebook": {
            "sha3_256": tensor_content_hash(model.token_codebook),
            "shape": list(model.token_codebook.shape),
            "dtype": str(model.token_codebook.dtype),
        },
        "output_byte_codebook": {
            "sha3_256": tensor_content_hash(model.output.prototype_codebook),
            "shape": list(model.output.prototype_codebook.shape),
            "dtype": str(model.output.prototype_codebook.dtype),
        },
        "chunks": chunk_ranges(config.logical_batch_size, config.physical_cap),
        "training_exposure": exposure._asdict(),
        "device": torch.cuda.get_device_name(),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "mandatory_patched_torch": torch_runtime,
            "platform": platform.platform(),
        },
        "command": sys.argv,
        "critical_source_sha3_256": source_hash_manifest(root),
        **provenance.payload(),
    }
    if resume_path is not None:
        assert resumed_metadata is not None
        metadata["resume"] = {
            "checkpoint": str(resume_path.resolve()),
            "checkpoint_sha3_256": file_sha3_256(resume_path),
            "step": start_step,
            "source_git_commit": resumed_metadata.get("git_commit", "unavailable"),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_events = frozenset(logarithmic_event_steps(config.steps, 3))
    validation_events = frozenset(
        {
            start_step + 1,
            *periodic_event_steps(config.steps, config.validation_interval),
        }
    )
    chunks = chunk_ranges(config.logical_batch_size, config.physical_cap)
    training_seconds = 0.0
    steady_training_seconds = 0.0
    update_cone_seconds = 0.0
    update_cone_trials = 0
    update_cone_accepts = 0
    experiment_started = time.perf_counter()
    last_metrics_publish = experiment_started
    torch.cuda.reset_peak_memory_stats()
    consumed_sampler_state = train.state_dict()

    with output_path.open("x", encoding="utf-8", newline="\n") as log:
        log.write(json.dumps(metadata, sort_keys=True) + "\n")
        log.flush()
        build_activity_stop = threading.Event()
        build_activity_thread: threading.Thread | None = None
        if config.compile_model:
            cache_root = Path(inductor_cache_dir())
            build_activity_thread = threading.Thread(
                target=_publish_build_activity,
                args=(
                    log,
                    build_activity_stop,
                    time.perf_counter(),
                    time.process_time(),
                    cache_root,
                    _build_cache_snapshot(cache_root),
                ),
                name="projective-fourier-build-activity",
                daemon=True,
            )
            build_activity_thread.start()

        for step in range(start_step + 1, config.steps + 1):
            wait_started = time.perf_counter()
            message = ready_slots.get()
            ready_wait = time.perf_counter() - wait_started
            match message:
                case ProducerFailure(error):
                    raise RuntimeError("real batch producer failed") from error
                case ReadySlot():
                    pass
            slot = slots[message.index]
            torch.cuda.synchronize()
            update_started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            logical_loss = torch.zeros((), device=device, dtype=dtype)
            logical_cross_entropy = torch.zeros((), device=device, dtype=dtype)
            logical_radial = torch.zeros((), device=device, dtype=dtype)
            logical_depth_query = torch.zeros((), device=device, dtype=dtype)
            readout_metrics = torch.zeros(6, device=device, dtype=torch.float32)
            for start, stop in chunks:
                measurement = cast(
                    ProjectiveFourierObjectiveMeasurement,
                    training_objective(*slot.device_chunk(start, stop, device)),
                )
                weight = (stop - start) / config.logical_batch_size
                (weight * measurement.loss).backward()
                logical_loss += weight * measurement.loss.detach()
                logical_cross_entropy += weight * measurement.cross_entropy.detach()
                logical_radial += weight * measurement.radial_group_l1.detach()
                logical_depth_query += weight * measurement.depth_query_l1.detach()
                chunk_metrics = torch.stack(measurement[4:]).float()
                readout_metrics += weight * chunk_metrics.detach()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.grad_clip, error_if_nonfinite=True
            )
            update_cone_this_step = (
                config.update_cone_interval > 0
                and step % config.update_cone_interval == 0
            )
            pre_update_snapshots = (
                tuple(parameter.detach().clone() for parameter in parameters)
                if update_cone_this_step
                else ()
            )
            optimizer.step()
            torch.cuda.synchronize()
            update_seconds = time.perf_counter() - update_started
            training_seconds += update_seconds
            completed_updates = step - start_step
            if completed_updates > 1:
                steady_training_seconds += update_seconds
            consumed_sampler_state = message.sampler_state
            free_slots.put(message.index)

            latest_update_cone: UpdateConeResult | None = None
            if update_cone_this_step:
                cone_started = time.perf_counter()
                probe_batches = tuple(
                    update_cone_probe.sample(config.logical_batch_size)[:2]
                    for _ in range(config.update_cone_eval_batches)
                )
                model.eval()

                def probe_objective(
                    batches: tuple[tuple[Tensor, Tensor], ...] = probe_batches,
                ) -> Tensor:
                    return _fixed_probe_bpb(eager_objective, batches, chunks)

                try:
                    latest_update_cone = select_update_cone_candidate(
                        parameters,
                        pre_update_snapshots,
                        probe_objective,
                        distribution=cast(UpdateConeDistribution, config.update_cone_distribution),
                        radial_sigma=config.update_cone_radial_sigma,
                        angular_sigma=config.update_cone_angular_sigma,
                        angular_aperture=config.update_cone_angular_aperture,
                        generator=update_cone_generator,
                        minimum_improvement=(
                            config.update_cone_minimum_improvement_bpb
                        ),
                        candidate_count=config.update_cone_candidate_count,
                        gaussian_clip=config.update_cone_gaussian_clip,
                        binomial_trials=config.update_cone_binomial_trials,
                    )
                finally:
                    model.train()
                torch.cuda.synchronize()
                cone_seconds = time.perf_counter() - cone_started
                update_cone_seconds += cone_seconds
                update_cone_trials += 1
                update_cone_accepts += int(latest_update_cone.accepted)
                cone_record = {
                    "event": "update_cone",
                    "step": step,
                    "distribution": latest_update_cone.distribution,
                    "accepted": latest_update_cone.accepted,
                    "selected_candidate": latest_update_cone.selected_candidate,
                    "candidate_probe_bpb": latest_update_cone.candidate_losses,
                    "ordinary_probe_bpb": latest_update_cone.ordinary_loss,
                    "selected_probe_bpb": latest_update_cone.selected_loss,
                    "probe_bpb_delta": (
                        latest_update_cone.selected_loss
                        - latest_update_cone.ordinary_loss
                    ),
                    "update_rms": latest_update_cone.update_rms,
                    "candidate_noise_rms": (
                        latest_update_cone.candidate_noise_rms
                    ),
                    "candidate_radial_multipliers": (
                        latest_update_cone.candidate_radial_multipliers
                    ),
                    "candidate_angular_offsets": (
                        latest_update_cone.candidate_angular_offsets
                    ),
                    "selected_radial_multiplier": (
                        latest_update_cone.selected_radial_multiplier
                    ),
                    "selected_angular_offset": (
                        latest_update_cone.selected_angular_offset
                    ),
                    "acceptance_rate": update_cone_accepts / update_cone_trials,
                    "seconds": cone_seconds,
                }
                log.write(json.dumps(cone_record, sort_keys=True) + "\n")

            targets_seen = step * config.targets_per_update
            segment_targets_seen = completed_updates * config.targets_per_update
            record: dict[str, object] = {
                "event": "measurement",
                "step": step,
                "loss/total": float(logical_loss),
                "bpb/train": float(logical_cross_entropy) / math.log(2.0),
                "regularization/radial_group_l1": float(logical_radial),
                "regularization/weighted_radial_group_l1": (
                    config.radial_l1_coefficient * float(logical_radial)
                ),
                "regularization/depth_query_l1": float(logical_depth_query),
                "regularization/weighted_depth_query_l1": (
                    config.depth_query_l1_coefficient * float(logical_depth_query)
                ),
                "optimization/gradient_norm": float(gradient_norm),
                "optimization/learning_rate": config.learning_rate,
                "readout/resultant_magnitude": float(readout_metrics[0]),
                "readout/normalized_coherence": float(readout_metrics[1]),
                "readout/effective_concentration": float(readout_metrics[2]),
                "readout/logit_rms": float(readout_metrics[3]),
                "readout/entropy_nats": float(readout_metrics[4]),
                "readout/logit_scale": float(readout_metrics[5]),
                "data/targets_seen": targets_seen,
                "data/effective_passes": (
                    targets_seen / exposure.sampleable_targets_per_pass
                ),
                "data/target_bytes_per_parameter": targets_seen / parameter_count,
                "performance/update_seconds": update_seconds,
                "performance/targets_per_training_second": (
                    segment_targets_seen / training_seconds
                ),
                "performance/steady_targets_per_second": (
                    0.0
                    if completed_updates == 1
                    else (completed_updates - 1)
                    * config.targets_per_update
                    / steady_training_seconds
                ),
                "performance/cpu_preparation_seconds": message.preparation_seconds,
                "performance/ready_wait_seconds": ready_wait,
                "performance/peak_memory_reserved_gib": (
                    torch.cuda.max_memory_reserved() / (1024**3)
                ),
                "performance/update_cone_seconds": update_cone_seconds,
                "optimization/update_cone_trials": update_cone_trials,
                "optimization/update_cone_accepts": update_cone_accepts,
                "optimization/update_cone_acceptance_rate": (
                    0.0
                    if update_cone_trials == 0
                    else update_cone_accepts / update_cone_trials
                ),
                "time/training_seconds": training_seconds,
                "time/experiment_seconds": time.perf_counter() - experiment_started,
            }
            if model.two_back_skip is not None:
                skip_weights = model.two_back_skip.weights().detach().float().cpu()
                record["two_back/current_weight"] = float(skip_weights[0])
                record["two_back/one_back_weight"] = float(skip_weights[1])
                record["two_back/two_back_weight"] = float(skip_weights[2])
            if step in validation_events:
                iid = _evaluate(model, eager_objective, iid_validation, config, device)
                ood = _evaluate(model, eager_objective, ood_validation, config, device)
                record["bpb/validation_iid"] = iid.cross_entropy_bpb
                record["bpb/validation_ood"] = ood.cross_entropy_bpb
                record["regularization/validation_iid_radial_group_l1"] = (
                    iid.radial_group_l1
                )
                record["regularization/validation_ood_radial_group_l1"] = (
                    ood.radial_group_l1
                )
                record["regularization/validation_iid_depth_query_l1"] = (
                    iid.depth_query_l1
                )
                record["regularization/validation_ood_depth_query_l1"] = (
                    ood.depth_query_l1
                )
            if build_activity_thread is not None:
                build_activity_stop.set()
                build_activity_thread.join()
                build_activity_thread = None
            log.write(json.dumps(record, sort_keys=True) + "\n")
            publish_metrics = (
                time.perf_counter() - last_metrics_publish >= 2.0
                or step in validation_events
                or step in checkpoint_events
                or step == config.steps
            )
            if publish_metrics:
                log.flush()
                print(json.dumps(record, sort_keys=True), flush=True)
                last_metrics_publish = time.perf_counter()

            if step in checkpoint_events:
                scheduled_checkpoint = (
                    checkpoint_path
                    if step == config.steps
                    else checkpoint_path.with_name(
                        f"{checkpoint_path.stem}.step-{step:06d}{checkpoint_path.suffix}"
                    )
                )
                save_checkpoint(
                    scheduled_checkpoint,
                    model,
                    optimizer,
                    consumed_sampler_state,
                    step,
                    config,
                    metadata,
                    (
                        {
                            "probe_generator": update_cone_probe.state_dict()[
                                "generator"
                            ],
                            "proposal_generator": update_cone_generator.get_state(),
                        }
                        if config.update_cone_distribution != "none"
                        else None
                    ),
                )
                checkpoint_record = {
                    "event": "checkpoint",
                    "step": step,
                    "path": str(scheduled_checkpoint),
                    "sha3_256": file_sha3_256(scheduled_checkpoint),
                }
                log.write(json.dumps(checkpoint_record, sort_keys=True) + "\n")
                log.flush()

    producer.join(timeout=30.0)
    if producer.is_alive():
        raise RuntimeError("real batch producer did not finish")
    terminal = {
        "event": "complete",
        "step": config.steps,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha3_256": file_sha3_256(checkpoint_path),
        "experiment_seconds": time.perf_counter() - experiment_started,
    }
    with output_path.open("a", encoding="utf-8", newline="\n") as log:
        log.write(json.dumps(terminal, sort_keys=True) + "\n")
    print(json.dumps(terminal, sort_keys=True), flush=True)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--spans", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=1_847_293_651)
    parser.add_argument("--logical-batch-size", type=int, default=41)
    parser.add_argument("--sequence-length", type=int, default=257)
    parser.add_argument("--physical-cap", type=int, default=8)
    parser.add_argument("--host-slots", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--radial-l1", type=float, default=1.0e-4)
    parser.add_argument("--depth-query-l1", type=float, default=1.0e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--validation-interval", type=int, default=250)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument(
        "--dtype", choices=("float16", "bfloat16", "float32"), default="float32"
    )
    parser.add_argument("--two-back-skip", action="store_true")
    parser.add_argument("--initial-two-back-mass", type=float, default=0.05)
    parser.add_argument("--block-attn-res", action="store_true")
    parser.add_argument("--attn-res-block-size", type=int, default=4)
    parser.add_argument(
        "--update-cone-distribution",
        choices=("none", "clipped_gaussian", "centered_binomial"),
        default="none",
    )
    parser.add_argument("--update-cone-every", type=int, default=0)
    parser.add_argument("--update-cone-radial-sigma", type=float, default=0.1)
    parser.add_argument("--update-cone-angular-sigma", type=float, default=0.05)
    parser.add_argument("--update-cone-angular-aperture", type=float, default=0.25)
    parser.add_argument("--update-cone-candidates", type=int, default=2)
    parser.add_argument("--update-cone-eval-batches", type=int, default=1)
    parser.add_argument("--update-cone-min-improvement-bpb", type=float, default=0.0)
    parser.add_argument("--update-cone-gaussian-clip", type=float, default=2.0)
    parser.add_argument("--update-cone-binomial-trials", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    config = ProjectiveFourierTrainingConfig(
        seed=cast(int, args.seed),
        steps=cast(int, args.steps),
        logical_batch_size=cast(int, args.logical_batch_size),
        sequence_length=cast(int, args.sequence_length),
        physical_cap=cast(int, args.physical_cap),
        host_slots=cast(int, args.host_slots),
        learning_rate=cast(float, args.learning_rate),
        weight_decay=cast(float, args.weight_decay),
        radial_l1_coefficient=cast(float, args.radial_l1),
        depth_query_l1_coefficient=cast(float, args.depth_query_l1),
        grad_clip=cast(float, args.grad_clip),
        validation_interval=cast(int, args.validation_interval),
        eval_batches=cast(int, args.eval_batches),
        compile_model=not cast(bool, args.eager),
        dtype=cast(str, args.dtype),
        two_back_skip=cast(bool, args.two_back_skip),
        initial_two_back_mass=cast(float, args.initial_two_back_mass),
        block_attn_res=cast(bool, args.block_attn_res),
        attn_res_block_size=cast(int, args.attn_res_block_size),
        update_cone_interval=cast(int, args.update_cone_every),
        update_cone_distribution=cast(str, args.update_cone_distribution),
        update_cone_radial_sigma=cast(float, args.update_cone_radial_sigma),
        update_cone_angular_sigma=cast(float, args.update_cone_angular_sigma),
        update_cone_angular_aperture=cast(float, args.update_cone_angular_aperture),
        update_cone_candidate_count=cast(int, args.update_cone_candidates),
        update_cone_eval_batches=cast(int, args.update_cone_eval_batches),
        update_cone_minimum_improvement_bpb=cast(
            float, args.update_cone_min_improvement_bpb
        ),
        update_cone_gaussian_clip=cast(float, args.update_cone_gaussian_clip),
        update_cone_binomial_trials=cast(int, args.update_cone_binomial_trials),
    )
    run(
        config,
        cast(Path, args.corpus),
        cast(Path, args.spans),
        cast(Path, args.output),
        cast(Path, args.checkpoint),
        cast(Path | None, args.resume),
    )


if __name__ == "__main__":
    main()
