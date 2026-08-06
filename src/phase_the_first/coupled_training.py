"""Experiment runner for ``coupled_phase_scalar_lm.v0``.

This deliberately reuses the established corpus partition, sampler, optimizer
geometry, evaluator, and dashboard vocabulary while giving the new model an
independent architecture/checkpoint identity.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from .byte_language_model import ByteLanguageModel
from .corpus_sampling import (
    DocumentRunSampler,
    DocumentSampler,
    Segment,
    pack_corpus,
)
from .coupled_language_model import (
    ARCHITECTURE_KEY,
    ARCHITECTURE_SCHEMA_VERSION,
    CoupledConfig,
    CoupledPhaseScalarByteLanguageModel,
)
from .phase_scalar_hybrid import (
    InitializationFlavor,
    autocast_dtype,
    evaluate,
    file_sha3_256,
    git_identity,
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


def save_checkpoint(
    path: Path,
    model: ByteLanguageModel,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: CoupledConfig,
    sampler: DocumentRunSampler,
    architecture: TrainingArchitecture,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "architecture_key": architecture.key,
            "architecture_schema_version": architecture.schema_version,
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

    corpus = corpus_path.read_bytes()
    packed_corpus = pack_corpus(corpus, device)
    spans = parse_spans(spans_path)
    partitions = partition_corpus(
        spans,
        config.sequence_length,
        config.iid_validation_fraction,
        config.iid_validation_segments_per_document,
    )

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
        raw_model.retract_phase_parameters_()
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
            decoded = model(x, position, document)
            warmup_loss = F.cross_entropy(
                decoded.total.flatten(0, 1), y.flatten()
            )
        warmup_loss.backward()
        optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    warmup_seconds = time.perf_counter() - warmup_started
    train.load_state_dict(sampler_state)
    torch.cuda.reset_peak_memory_stats()

    root = Path(__file__).resolve().parents[2]
    git_commit, dirty_fingerprint = git_identity(root)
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
        "git_commit": git_commit,
        "dirty_worktree_fingerprint": dirty_fingerprint,
        "source_content_hash": file_sha3_256(architecture.source_path),
        "corpus_content_hash": file_sha3_256(corpus_path),
        "split_content_hash": file_sha3_256(spans_path),
        "seed": config.seed,
        "targets_per_update": config.targets_per_update,
        "checkpoint_steps": logarithmic_event_steps(
            config.steps, config.intermediates_per_doubling
        ),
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
    with output_path.open(log_mode, encoding="utf-8") as log, dashboard_context as dashboard:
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
                decoded = model(x, position, document)
                loss = F.cross_entropy(decoded.total.flatten(0, 1), y.flatten())
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                raw_model.parameters(),
                config.grad_clip,
                error_if_nonfinite=True,
            )
            optimizer.step()
            raw_model.retract_phase_parameters_()
            torch.cuda.synchronize()
            training_seconds += time.perf_counter() - update_started

            completed = step + 1
            training_heartbeat = completed % training_heartbeat_interval == 0
            validation_due = completed in validation_steps
            if training_heartbeat or validation_due:
                train_bpb = loss.float().item() / math.log(2.0)
                phase_logit_rms = decoded.phase.float().square().mean().sqrt().item()
                scalar_logit_rms = decoded.scalar.float().square().mean().sqrt().item()
                targets_per_training_second = (
                    completed * config.targets_per_update / training_seconds
                )
                training_record = {
                    "event": "training",
                    "step": completed,
                    "train_bpb": train_bpb,
                    "phase_logit_rms": phase_logit_rms,
                    "scalar_logit_rms": scalar_logit_rms,
                    "gradient_norm": float(gradient_norm),
                    "learning_rate": rate,
                    "targets_seen": completed * config.targets_per_update,
                    "targets_per_training_second": targets_per_training_second,
                    "training_seconds": training_seconds,
                    "experiment_seconds": time.perf_counter() - started,
                }
                log.write(json.dumps(training_record, sort_keys=True) + "\n")
                log.flush()
                print(json.dumps(training_record, sort_keys=True), flush=True)
                if dashboard is not None:
                    for tag, value in {
                        "bpb/train": train_bpb,
                        "logits/phase_rms": phase_logit_rms,
                        "logits/scalar_rms": scalar_logit_rms,
                        "optimization/gradient_norm": float(gradient_norm),
                        "optimization/learning_rate": rate,
                        "performance/targets_per_training_second": (
                            targets_per_training_second
                        ),
                    }.items():
                        dashboard.add_scalar(tag, value, completed)
                    dashboard.flush()
            if validation_due:
                iid_bpb = evaluate(model, iid_validation, config, device)
                ood_bpb = evaluate(model, ood_validation, config, device)
                peak_memory_bytes = torch.cuda.max_memory_allocated()
                record = {
                    "event": "validation",
                    "step": completed,
                    "validation_bpb": iid_bpb,
                    "ood_validation_bpb": ood_bpb,
                    "targets_seen": completed * config.targets_per_update,
                    "training_seconds": training_seconds,
                    "experiment_seconds": time.perf_counter() - started,
                    "peak_memory_bytes": peak_memory_bytes,
                }
                log.write(json.dumps(record, sort_keys=True) + "\n")
                log.flush()
                print(json.dumps(record, sort_keys=True), flush=True)
                if dashboard is not None:
                    for tag, value in {
                        "bpb/validation_iid": iid_bpb,
                        "bpb/validation_ood": ood_bpb,
                        "performance/peak_memory_gib": peak_memory_bytes / (1024**3),
                    }.items():
                        dashboard.add_scalar(tag, value, completed)
                    dashboard.flush()
            if completed in checkpoint_steps:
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
                )
                checkpoint_record = {
                    "event": "checkpoint",
                    "step": completed,
                    "path": str(checkpoint_path),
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
        training_heartbeat_interval=args.training_heartbeat_interval,
        validation_interval=args.validation_interval,
    )


if __name__ == "__main__":
    main()
