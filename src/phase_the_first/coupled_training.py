"""Experiment runner for ``coupled_phase_scalar_lm.v0``.

This deliberately reuses the established corpus partition, sampler, optimizer
geometry, evaluator, and dashboard vocabulary while giving the new model an
independent architecture/checkpoint identity.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import torch
from torch import Tensor, nn
from torch.utils.tensorboard import SummaryWriter

from .byte_language_model import (
    ByteLanguageModel,
    BytePrediction,
    ObjectiveMeasurement,
    measure_prediction,
)
from .corpus_sampling import (
    DocumentRunSampler,
    DocumentSampler,
    Segment,
    exposure_budget,
    map_corpus,
)
from .coupled_language_model import (
    ARCHITECTURE_KEY,
    ARCHITECTURE_SCHEMA_VERSION,
    CoupledConfig,
    CoupledPhaseScalarByteLanguageModel,
)
from .phase_scalar_hybrid import (
    CheckpointProvenance,
    InitializationFlavor,
    autocast_dtype,
    checkpoint_provenance,
    file_sha3_256,
    learning_rate,
    optimizer_parameter_groups,
    parameter_group_record,
    parse_spans,
    partition_corpus,
)
from .training_schedule import (
    logarithmic_event_steps,
    periodic_event_steps,
)

DEFAULT_TRAINING_HEARTBEAT_INTERVAL = 100
DEFAULT_VALIDATION_INTERVAL = 1_000
INITIAL_DENSE_DIAGNOSTIC_STEPS = 200


@dataclass(frozen=True)
class TrainingArchitecture:
    key: str
    schema_version: int
    model_factory: Callable[[CoupledConfig, int], ByteLanguageModel]
    attention: str
    nonlinearity: str
    decoder: str
    source_path: Path


COUPLED_ARCHITECTURE = TrainingArchitecture(
    ARCHITECTURE_KEY,
    ARCHITECTURE_SCHEMA_VERSION,
    CoupledPhaseScalarByteLanguageModel,
    "dual_router_four_typed_writes",
    "shared_observation_dual_typed_swiglu",
    "phase_prototype_plus_scalar_linear",
    Path(__file__).resolve().with_name("coupled_language_model.py"),
)


def _metric_tag(name: str, split: str) -> str:
    if name == "bpb":
        return f"bpb/{split}"
    if name.startswith("logits/") and split == "train":
        return name
    return f"{name}/{split}"


def _scalar_metrics(measurement: ObjectiveMeasurement) -> dict[str, float]:
    return {
        name: value.detach().float().item()
        for name, value in measurement.metrics.items()
    }


@torch.no_grad()
def evaluate_objective(
    model: nn.Module,
    sampler: DocumentSampler,
    config: CoupledConfig,
    device: torch.device,
) -> dict[str, float]:
    """Average every objective-native validation measurement."""
    model.eval()
    sampler_state = sampler.state_dict()
    sampler.reset()
    totals: dict[str, Tensor] = {}
    for _ in range(config.eval_batches):
        x, y, position, document = sampler.sample(config.batch_size)
        with torch.autocast(
            device.type,
            dtype=autocast_dtype(config.dtype),
            enabled=config.dtype != "float32",
        ):
            prediction = cast(BytePrediction, model(x, position, document))
            measurement = measure_prediction(prediction, y)
        for name, value in measurement.metrics.items():
            if name.startswith("logits/"):
                continue
            totals[name] = (
                totals.get(name, torch.zeros((), device=device)) + value.float()
            )
    sampler.load_state_dict(sampler_state)
    model.train()
    return {
        name: (total / config.eval_batches).item() for name, total in totals.items()
    }


def save_checkpoint(
    path: Path,
    model: ByteLanguageModel,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: CoupledConfig,
    sampler: DocumentRunSampler,
    architecture: TrainingArchitecture,
    provenance: CheckpointProvenance,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "architecture_key": architecture.key,
            "architecture_schema_version": architecture.schema_version,
            **provenance.payload(),
            "config": asdict(config),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "python_rng": random.getstate(),
            "sampler_state": sampler.state_dict(),
        },
        temporary,
    )
    os.replace(temporary, path)


def run(
    config: CoupledConfig,
    corpus_path: Path,
    spans_path: Path,
    output_path: Path,
    tensorboard_dir: Path | None,
    resume_path: Path | None = None,
    checkpoint_request_path: Path | None = None,
    training_heartbeat_interval: int = DEFAULT_TRAINING_HEARTBEAT_INTERVAL,
    validation_interval: int = DEFAULT_VALIDATION_INTERVAL,
    architecture: TrainingArchitecture = COUPLED_ARCHITECTURE,
) -> None:
    if training_heartbeat_interval < 1:
        raise ValueError("training heartbeat interval must be positive")
    if validation_interval < 1:
        raise ValueError("validation interval must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("the wall-clock experiment requires CUDA")
    if resume_path is None and output_path.exists():
        raise FileExistsError(f"new run requires a new JSONL path: {output_path}")
    if (
        resume_path is None
        and tensorboard_dir is not None
        and tensorboard_dir.exists()
        and any(tensorboard_dir.iterdir())
    ):
        raise FileExistsError("new run requires an empty TensorBoard directory")

    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)

    packed_corpus = map_corpus(corpus_path, device)
    spans = parse_spans(spans_path)
    partitions = partition_corpus(
        spans,
        config.sequence_length,
        config.iid_validation_fraction,
        config.iid_validation_segments_per_document,
    )
    training_exposure = exposure_budget(partitions.train, config.sequence_length)

    def sampler(
        segments: list[Segment], label: str, seed_offset: int
    ) -> DocumentSampler:
        # The segment type is deliberately owned by the corpus module; this local
        # constructor keeps the four policies visibly identical.
        return DocumentSampler(
            packed_corpus,
            segments,
            label,
            config.sequence_length,
            device,
            config.seed + seed_offset,
        )

    train = DocumentRunSampler(
        packed_corpus,
        partitions.train,
        "train",
        config.sequence_length,
        device,
        config.seed + 1,
    )
    iid_validation = sampler(partitions.iid_validation, "IID validation", 2)
    ood_validation = sampler(partitions.ood_validation, "OOD validation", 3)

    raw_model = architecture.model_factory(config, len(spans)).to(device)
    optimizer = torch.optim.AdamW(
        optimizer_parameter_groups(raw_model, config.weight_decay),
        lr=config.learning_rate,
        betas=(0.9, 0.95),
        fused=True,
    )
    first_step = 0
    if resume_path is not None:
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        if checkpoint.get("architecture_key") != architecture.key:
            raise ValueError("checkpoint belongs to a different architecture")
        if checkpoint.get("architecture_schema_version") != architecture.schema_version:
            raise ValueError("checkpoint architecture schema differs")
        if checkpoint.get("config") != asdict(config):
            raise ValueError("resume config differs from checkpoint config")
        raw_model.load_state_dict(checkpoint["model"])
        raw_model.project_parameters_()
        optimizer.load_state_dict(checkpoint["optimizer"])
        first_step = int(checkpoint["step"])
        torch.set_rng_state(checkpoint["torch_rng"])
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        random.setstate(checkpoint["python_rng"])
        train.load_state_dict(checkpoint["sampler_state"])
    model: nn.Module = raw_model
    if config.compile_model:
        model = cast(
            nn.Module,
            torch.compile(
                raw_model, fullgraph=True, dynamic=False, mode="reduce-overhead"
            ),
        )

    sampler_state = train.state_dict()
    warmup_started = time.perf_counter()
    for _ in range(config.timing_warmup_updates):
        x, y, position, document = train.sample(config.batch_size)
        with torch.autocast(
            "cuda",
            dtype=autocast_dtype(config.dtype),
            enabled=config.dtype != "float32",
        ):
            prediction = cast(BytePrediction, model(x, position, document))
            warmup_loss = measure_prediction(prediction, y).loss
        warmup_loss.backward()
        optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    warmup_seconds = time.perf_counter() - warmup_started
    train.load_state_dict(sampler_state)
    torch.cuda.reset_peak_memory_stats()

    root = Path(__file__).resolve().parents[2]
    provenance = checkpoint_provenance(root, architecture.source_path)
    parameter_count = sum(parameter.numel() for parameter in raw_model.parameters())
    metadata = {
        "event": "start",
        "architecture_key": architecture.key,
        "architecture_schema_version": architecture.schema_version,
        "config": asdict(config),
        "parameters": parameter_count,
        "phase_dimensions": raw_model.layout.phase_dimensions,
        "scalar_dimensions": raw_model.layout.scalar_dimensions,
        "input_bank_layout": asdict(raw_model.layout.banks),
        "attention": architecture.attention,
        "interference_ledger": [
            "payload_mass",
            "resultant",
            "canceled_mass",
            "coherence",
            "routing_entropy",
            "log_mean_exp_score",
        ],
        "nonlinearity": architecture.nonlinearity,
        "decoder": architecture.decoder,
        "parameter_groups_and_regularizers": parameter_group_record(
            raw_model, config.weight_decay
        ),
        **provenance.payload(),
        "corpus_content_hash": packed_corpus.sha3_256,
        "corpus_content_hash_source": packed_corpus.sha3_256_source,
        "split_content_hash": file_sha3_256(spans_path),
        "seed": config.seed,
        "targets_per_update": config.targets_per_update,
        "training_exposure": training_exposure._asdict(),
        "checkpoint_steps": logarithmic_event_steps(
            config.steps, config.intermediates_per_doubling
        ),
        "checkpoint_request_path": (
            None if checkpoint_request_path is None else str(checkpoint_request_path)
        ),
        "checkpoint_request_poll_interval": training_heartbeat_interval,
        "training_heartbeat_interval": training_heartbeat_interval,
        "validation_interval": validation_interval,
        "timing_warmup_seconds": warmup_seconds,
        "device": torch.cuda.get_device_name(),
        "tensorboard_log_dir": (
            None if tensorboard_dir is None else str(tensorboard_dir)
        ),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dashboard_context = (
        nullcontext(None)
        if tensorboard_dir is None
        else SummaryWriter(
            log_dir=str(tensorboard_dir),
            purge_step=first_step if first_step else None,
        )
    )
    training_seconds = 0.0
    started = time.perf_counter()
    log_mode = "a" if resume_path is not None else "x"
    checkpoint_steps = frozenset(
        logarithmic_event_steps(config.steps, config.intermediates_per_doubling)
    )
    validation_steps = frozenset(
        periodic_event_steps(config.steps, validation_interval)
    )
    with (
        output_path.open(log_mode, encoding="utf-8") as log,
        dashboard_context as dashboard,
    ):
        opening_record = (
            metadata
            if resume_path is None
            else {
                "event": "resume",
                "step": first_step,
                "checkpoint": str(resume_path),
            }
        )
        log.write(json.dumps(opening_record, sort_keys=True) + "\n")
        log.flush()
        if dashboard is not None:
            dashboard.add_text(
                "run/metadata",
                f"```json\n{json.dumps(metadata, indent=2, sort_keys=True)}\n```",
                0,
            )
            dashboard.add_scalar("model/parameters", parameter_count, 0)
            dashboard.flush()

        for step in range(first_step, config.steps):
            rate = learning_rate(config, step)
            for group in optimizer.param_groups:
                group["lr"] = rate
            x, y, position, document = train.sample(config.batch_size)
            torch.cuda.synchronize()
            update_started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                "cuda",
                dtype=autocast_dtype(config.dtype),
                enabled=config.dtype != "float32",
            ):
                prediction = cast(BytePrediction, model(x, position, document))
                measurement = measure_prediction(prediction, y)
                loss = measurement.loss
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                raw_model.parameters(),
                config.grad_clip,
                error_if_nonfinite=True,
            )
            optimizer.step()
            raw_model.project_parameters_()
            torch.cuda.synchronize()
            training_seconds += time.perf_counter() - update_started

            completed = step + 1
            training_heartbeat = (
                completed <= INITIAL_DENSE_DIAGNOSTIC_STEPS
                or completed % training_heartbeat_interval == 0
            )
            validation_due = completed in validation_steps
            if training_heartbeat or validation_due:
                objective_metrics = _scalar_metrics(measurement)
                targets_per_training_second = (
                    completed * config.targets_per_update / training_seconds
                )
                targets_seen = completed * config.targets_per_update
                training_record = {
                    "event": "training",
                    "step": completed,
                    "optimization/gradient_norm": float(gradient_norm),
                    "optimization/learning_rate": rate,
                    "data/targets_seen": targets_seen,
                    "data/effective_passes": (
                        targets_seen / training_exposure.sampleable_targets_per_pass
                    ),
                    "data/target_bytes_per_parameter": (targets_seen / parameter_count),
                    "performance/targets_per_training_second": (
                        targets_per_training_second
                    ),
                    "training_seconds": training_seconds,
                    "experiment_seconds": time.perf_counter() - started,
                }
                training_record.update(
                    {
                        _metric_tag(name, "train"): value
                        for name, value in objective_metrics.items()
                    }
                )
                training_record.update(raw_model.diagnostic_metrics())
                log.write(json.dumps(training_record, sort_keys=True) + "\n")
                log.flush()
                print(json.dumps(training_record, sort_keys=True), flush=True)
                if dashboard is not None:
                    dashboard_metrics = {
                        _metric_tag(name, "train"): value
                        for name, value in objective_metrics.items()
                    }
                    dashboard_metrics.update(raw_model.diagnostic_metrics())
                    for tag, value in {
                        **dashboard_metrics,
                        "optimization/gradient_norm": float(gradient_norm),
                        "optimization/learning_rate": rate,
                        "performance/targets_per_training_second": (
                            targets_per_training_second
                        ),
                        "data/targets_seen": float(targets_seen),
                        "data/effective_passes": (
                            targets_seen / training_exposure.sampleable_targets_per_pass
                        ),
                        "data/target_bytes_per_parameter": (
                            targets_seen / parameter_count
                        ),
                    }.items():
                        dashboard.add_scalar(tag, value, completed)
                    dashboard.flush()
            if validation_due:
                iid_metrics = evaluate_objective(model, iid_validation, config, device)
                ood_metrics = evaluate_objective(model, ood_validation, config, device)
                peak_memory_bytes = torch.cuda.max_memory_allocated()
                record = {
                    "event": "validation",
                    "step": completed,
                    "data/targets_seen": completed * config.targets_per_update,
                    "data/effective_passes": (
                        completed
                        * config.targets_per_update
                        / training_exposure.sampleable_targets_per_pass
                    ),
                    "data/target_bytes_per_parameter": (
                        completed * config.targets_per_update / parameter_count
                    ),
                    "training_seconds": training_seconds,
                    "experiment_seconds": time.perf_counter() - started,
                    "performance/peak_memory_gib": peak_memory_bytes / (1024**3),
                }
                record.update(
                    {
                        _metric_tag(name, "validation_iid"): value
                        for name, value in iid_metrics.items()
                    }
                )
                record.update(
                    {
                        _metric_tag(name, "validation_ood"): value
                        for name, value in ood_metrics.items()
                    }
                )
                log.write(json.dumps(record, sort_keys=True) + "\n")
                log.flush()
                print(json.dumps(record, sort_keys=True), flush=True)
                if dashboard is not None:
                    validation_dashboard_metrics = {
                        **{
                            _metric_tag(name, "validation_iid"): value
                            for name, value in iid_metrics.items()
                        },
                        **{
                            _metric_tag(name, "validation_ood"): value
                            for name, value in ood_metrics.items()
                        },
                        "performance/peak_memory_gib": peak_memory_bytes / (1024**3),
                    }
                    for tag, value in validation_dashboard_metrics.items():
                        dashboard.add_scalar(tag, value, completed)
                    dashboard.flush()
            scheduled_checkpoint = completed in checkpoint_steps
            requested_checkpoint = False
            if checkpoint_request_path is not None and (
                scheduled_checkpoint
                or completed % training_heartbeat_interval == 0
            ):
                requested_checkpoint = checkpoint_request_path.is_file()
            if scheduled_checkpoint or requested_checkpoint:
                checkpoint_path = output_path.with_name(
                    f"{output_path.stem}.step-{completed:05d}.pt"
                )
                save_checkpoint(
                    checkpoint_path,
                    raw_model,
                    optimizer,
                    completed,
                    config,
                    train,
                    architecture,
                    provenance,
                )
                if requested_checkpoint:
                    assert checkpoint_request_path is not None
                    checkpoint_request_path.unlink(missing_ok=True)
                trigger = (
                    "schedule+request"
                    if scheduled_checkpoint and requested_checkpoint
                    else "schedule"
                    if scheduled_checkpoint
                    else "request"
                )
                checkpoint_record = {
                    "event": "checkpoint",
                    "step": completed,
                    "path": str(checkpoint_path),
                    "trigger": trigger,
                }
                log.write(json.dumps(checkpoint_record, sort_keys=True) + "\n")
                log.flush()
                print(json.dumps(checkpoint_record, sort_keys=True), flush=True)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=947_381_529)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument(
        "--training-heartbeat-interval",
        type=int,
        default=DEFAULT_TRAINING_HEARTBEAT_INTERVAL,
    )
    parser.add_argument(
        "--validation-interval",
        type=int,
        default=DEFAULT_VALIDATION_INTERVAL,
    )
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument(
        "--intermediates-per-doubling", type=int, choices=(1, 2, 3), default=3
    )
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument(
        "--initialization",
        choices=tuple(flavor.value for flavor in InitializationFlavor),
        default=InitializationFlavor.WILD.value,
    )
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--spans", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tensorboard-dir", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--checkpoint-request",
        type=Path,
        help="checkpoint and consume this request file at the next heartbeat",
    )
    return parser.parse_args()


def main() -> None:
    args = arguments()
    root = Path(__file__).resolve().parents[2]
    config = CoupledConfig(
        seed=args.seed,
        steps=args.steps,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        eval_batches=args.eval_batches,
        warmup_steps=args.warmup_steps,
        intermediates_per_doubling=args.intermediates_per_doubling,
        compile_model=not args.no_compile,
        initialization=args.initialization,
    )
    corpus = args.corpus or (
        root / "data" / "phase_prose_corpus_v2_20260804T235352NYC_23e139d6c69c.txt"
    )
    spans = args.spans or (
        root / "data" / "phase_prose_spans_v2_20260804T235352NYC_27e4e4c6bc5d.tsv"
    )
    output = args.output or root / "logs" / "coupled_phase_scalar_lm_v0_smoke100.jsonl"
    tensorboard_dir = args.tensorboard_dir or root / "runs" / output.stem
    run(
        config,
        corpus,
        spans,
        output,
        tensorboard_dir,
        args.resume,
        checkpoint_request_path=args.checkpoint_request,
        training_heartbeat_interval=args.training_heartbeat_interval,
        validation_interval=args.validation_interval,
    )


if __name__ == "__main__":
    main()
