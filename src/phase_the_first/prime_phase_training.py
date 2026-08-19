"""Real-corpus training for the fresh PrimePhase coordinate language model.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import queue
import random
import threading
import time
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import TextIO, cast

import torch
from torch import Tensor, nn
from torch._inductor.runtime.cache_dir_utils import cache_dir as inductor_cache_dir

from .compact_matrix import CompactPhaseLinear, MatrixParameterization
from .corpus_sampling import (
    DocumentRunSampler,
    DocumentSampler,
    Segment,
    exposure_budget,
    map_corpus,
)
from .packing import tensor_content_hash
from .phase_scalar_hybrid import (
    checkpoint_provenance,
    file_sha3_256,
    optimizer_parameter_groups,
    parameter_group_record,
    parse_spans,
    partition_corpus,
)
from .prime_phase_language_model import (
    ARCHITECTURE_KEY,
    ARCHITECTURE_SCHEMA_VERSION,
    PrimePhaseByteInput,
    PrimePhaseByteOutput,
    PrimePhaseLanguageModel,
    PrimePhaseOutputHead,
    PrimePhaseProjectiveReadoutInitialization,
    PrimePhaseRoot257ScaleParameterization,
    Root257AccumulatedPositiveCircularVoteOutputHead,
    Root257SummedCircularOutputHead,
)
from .prime_phase_pipeline import (
    PinnedBatchSlot,
    PrimePhaseObjectiveMeasurement,
    PrimePhaseTrainingObjective,
    ProducerFailure,
    ReadyMessage,
    ReadySlot,
    chunk_ranges,
)
from .semantic_batches import SemanticTokenFactAdapter
from .semantic_index import SemanticCoordinateIndex
from .training_schedule import logarithmic_event_steps, periodic_event_steps


class PrimePhaseMatrixOptimizerTreatment(str, Enum):
    """Optimizer-coordinate parameterization for compact matrix angles."""

    SHARED_ANGLE_STEP = "shared_angle_step"
    MATRIX_LEARNING_RATE_PI = "matrix_learning_rate_pi"
    MATRIX_GRADIENT_PI = "matrix_gradient_pi"
    MATCHED_EFFECTIVE_STEP = "matched_effective_step"


@dataclass(frozen=True)
class PrimePhaseTrainingConfig:
    """The deliberately small first real PrimePhase treatment."""

    seed: int = 1_847_293_651
    steps: int = 1_000
    logical_batch_size: int = 41
    sequence_length: int = 257
    physical_cap: int = 18
    host_slots: int = 2
    learning_rate: float = 3.0e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    validation_interval: int = 250
    eval_batches: int = 4
    compile_model: bool = True
    matrix_parameterization: MatrixParameterization = MatrixParameterization.EUCLIDEAN
    matrix_optimizer_treatment: PrimePhaseMatrixOptimizerTreatment = (
        PrimePhaseMatrixOptimizerTreatment.SHARED_ANGLE_STEP
    )
    phase_dtype: str = "float32"
    byte_input: PrimePhaseByteInput = PrimePhaseByteInput.CENTERED_ORTHOGONAL_BITS
    byte_output: PrimePhaseByteOutput = PrimePhaseByteOutput.PROJECTIVE_BITS
    root257_scale_parameterization: PrimePhaseRoot257ScaleParameterization = (
        PrimePhaseRoot257ScaleParameterization.LEARNED_RAW_INVERSE_RESIDUAL
    )
    projective_readout_initialization: PrimePhaseProjectiveReadoutInitialization = (
        PrimePhaseProjectiveReadoutInitialization.HISTORICAL_XAVIER_NORMAL_SQRT2
    )

    @property
    def targets_per_update(self) -> int:
        return self.logical_batch_size * self.sequence_length


def _validate_config(config: PrimePhaseTrainingConfig) -> None:
    if config.steps < 1:
        raise ValueError("training steps must be positive")
    if config.logical_batch_size < 1 or config.sequence_length < 1:
        raise ValueError("batch and sequence lengths must be positive")
    if not 1 <= config.physical_cap <= config.logical_batch_size:
        raise ValueError("physical cap must lie inside the logical batch")
    if not 1 <= config.host_slots <= 8:
        raise ValueError("host slots must lie in 1..8")
    if config.validation_interval < 1 or config.eval_batches < 1:
        raise ValueError("validation settings must be positive")
    if config.phase_dtype not in {"float16", "bfloat16", "float32"}:
        raise ValueError("phase dtype must be float16, bfloat16, or float32")
    _validate_matrix_optimizer_treatment(config)
    if (
        config.byte_output is PrimePhaseByteOutput.SUMMED_ROOT257_CIRCULAR_LOGITS
        and config.root257_scale_parameterization
        is not PrimePhaseRoot257ScaleParameterization.LEARNED_RAW_INVERSE_RESIDUAL
    ):
        raise ValueError("summed root-257 logits require inverse-residual scale")
    if (
        config.byte_output
        is PrimePhaseByteOutput.ACCUMULATED_POSITIVE_ROOT257_CIRCULAR_VOTES
        and config.root257_scale_parameterization
        is not PrimePhaseRoot257ScaleParameterization.LEARNED_UNIT_CONCENTRATION
    ):
        raise ValueError("positive root-257 votes require unit concentration")
    if (
        config.byte_output is not PrimePhaseByteOutput.PROJECTIVE_BITS
        and config.projective_readout_initialization
        is not PrimePhaseProjectiveReadoutInitialization.UNIFORM_LOGITS_ZERO
    ):
        raise ValueError(
            "projective readout initialization only applies to projective byte"
            " output; set projective_readout_initialization=uniform_logits_zero"
            " explicitly for root-257 heads"
        )


def _validate_matrix_optimizer_treatment(config: PrimePhaseTrainingConfig) -> None:
    if (
        config.matrix_optimizer_treatment
        is not PrimePhaseMatrixOptimizerTreatment.SHARED_ANGLE_STEP
        and config.matrix_parameterization is not MatrixParameterization.WRAPPED_LINEAR
    ):
        raise ValueError(
            "nonshared matrix optimizer treatment requires wrapped_linear matrices"
        )


def _matrix_learning_rate_multiplier(
    treatment: PrimePhaseMatrixOptimizerTreatment,
) -> float:
    if treatment in {
        PrimePhaseMatrixOptimizerTreatment.MATRIX_LEARNING_RATE_PI,
        PrimePhaseMatrixOptimizerTreatment.MATCHED_EFFECTIVE_STEP,
    }:
        return math.pi
    return 1.0


def _matrix_gradient_multiplier(
    treatment: PrimePhaseMatrixOptimizerTreatment,
) -> float:
    if treatment in {
        PrimePhaseMatrixOptimizerTreatment.MATRIX_GRADIENT_PI,
        PrimePhaseMatrixOptimizerTreatment.MATCHED_EFFECTIVE_STEP,
    }:
        return math.pi
    return 1.0


def _matrix_angle_parameters(model: nn.Module) -> tuple[nn.Parameter, ...]:
    return tuple(
        module.angles
        for module in model.modules()
        if isinstance(module, CompactPhaseLinear)
    )


def prime_optimizer_parameter_groups(
    model: nn.Module,
    config: PrimePhaseTrainingConfig,
) -> list[dict[str, object]]:
    """Build groups while isolating the wrapped-matrix coordinate treatment."""

    _validate_matrix_optimizer_treatment(config)
    groups = optimizer_parameter_groups(model, config.weight_decay)
    if (
        config.matrix_optimizer_treatment
        is PrimePhaseMatrixOptimizerTreatment.SHARED_ANGLE_STEP
    ):
        return groups

    matrix_parameters = _matrix_angle_parameters(model)
    matrix_identities = {id(parameter) for parameter in matrix_parameters}
    if not matrix_parameters:
        raise ValueError("nonshared treatment requires compact matrix parameters")
    matrix_learning_rate_multiplier = _matrix_learning_rate_multiplier(
        config.matrix_optimizer_treatment
    )
    matrix_gradient_multiplier = _matrix_gradient_multiplier(
        config.matrix_optimizer_treatment
    )

    separated: list[dict[str, object]] = []
    found: set[int] = set()
    for group in groups:
        members = cast(list[nn.Parameter], group["params"])
        matrix_members = [
            parameter for parameter in members if id(parameter) in matrix_identities
        ]
        ordinary_members = [
            parameter for parameter in members if id(parameter) not in matrix_identities
        ]
        if ordinary_members:
            ordinary_group = dict(group)
            ordinary_group["params"] = ordinary_members
            ordinary_group["lr"] = config.learning_rate
            if group.get("geometry") == "phase_angle":
                ordinary_group["optimizer_role"] = "ordinary_phase_angles"
            separated.append(ordinary_group)
        if matrix_members:
            if group.get("geometry") != "phase_angle":
                raise AssertionError("compact matrix angles left the phase-angle group")
            found.update(id(parameter) for parameter in matrix_members)
            separated.append(
                {
                    **group,
                    "params": matrix_members,
                    "lr": config.learning_rate * matrix_learning_rate_multiplier,
                    "optimizer_role": "matrix_angles",
                    "gradient_multiplier": matrix_gradient_multiplier,
                }
            )
    if found != matrix_identities:
        raise AssertionError("optimizer grouping lost compact matrix angles")
    return separated


@torch.no_grad()
def transform_matrix_gradients_for_optimizer_(
    model: nn.Module,
    config: PrimePhaseTrainingConfig,
) -> None:
    """Recover wrapped-linear coefficient gradients before global clipping."""

    _validate_matrix_optimizer_treatment(config)
    multiplier = _matrix_gradient_multiplier(config.matrix_optimizer_treatment)
    if multiplier == 1.0:
        return
    for parameter in _matrix_angle_parameters(model):
        if parameter.grad is not None:
            parameter.grad.mul_(multiplier)


def _torch_dtype(name: str) -> torch.dtype:
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


def output_byte_codebook(output: nn.Module) -> Tensor:
    """Return the exact candidate table used by any PrimePhase byte head."""
    if isinstance(output, PrimePhaseOutputHead):
        return output.byte_arrangements
    if isinstance(
        output,
        (
            Root257SummedCircularOutputHead,
            Root257AccumulatedPositiveCircularVoteOutputHead,
        ),
    ):
        return output.candidate_angles
    raise TypeError(f"unsupported PrimePhase byte output head: {type(output)!r}")


def _file_sha3(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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
    cache_baseline: dict[Path, tuple[int, int]],
) -> None:
    while not stop.wait(5.0):
        current = _build_cache_snapshot(cache_root)
        materialized = {
            path: signature
            for path, signature in current.items()
            if cache_baseline.get(path) != signature
        }
        record = {
            "event": "build_activity",
            "step": 0,
            "build/artifacts_materialized": len(materialized),
            "build/artifact_bytes": sum(size for _, size in materialized.values()),
            "build/autotune_configs_materialized": sum(
                path.suffix == ".best_config" for path in materialized
            ),
            "time/build_cpu_seconds": time.process_time() - cpu_started,
            "time/build_seconds": time.perf_counter() - started,
        }
        try:
            log.write(json.dumps(record, sort_keys=True) + "\n")
            log.flush()
            print(json.dumps(record, sort_keys=True), flush=True)
        except (OSError, ValueError):
            return


@torch.no_grad()
def _evaluate(
    model: PrimePhaseLanguageModel,
    objective: PrimePhaseTrainingObjective,
    sampler: DocumentSampler,
    adapter: SemanticTokenFactAdapter,
    config: PrimePhaseTrainingConfig,
    device: torch.device,
) -> float:
    was_training = model.training
    model.eval()
    sampler_state = sampler.state_dict()
    sampler.reset()
    slot = PinnedBatchSlot(config.logical_batch_size, config.sequence_length)
    chunks = chunk_ranges(config.logical_batch_size, config.physical_cap)
    total = 0.0
    for _ in range(config.eval_batches):
        tokens, targets, document_position, document = sampler.sample_source(
            config.logical_batch_size
        )
        slot.fill(tokens, targets, adapter, document_position, document)
        logical_loss = 0.0
        for start, stop in chunks:
            batch = slot.device_chunk(
                start, stop, device, _torch_dtype(config.phase_dtype)
            )
            weight = (stop - start) / config.logical_batch_size
            logical_loss += weight * float(objective(*batch).loss.detach())
        total += logical_loss
    sampler.load_state_dict(sampler_state)
    model.train(was_training)
    return total / config.eval_batches / math.log(2.0)


def _save_checkpoint(
    path: Path,
    model: PrimePhaseLanguageModel,
    optimizer: torch.optim.Optimizer,
    sampler_state: dict[str, Tensor],
    completed_step: int,
    config: PrimePhaseTrainingConfig,
    metadata: dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "architecture_key": ARCHITECTURE_KEY,
            "architecture_schema_version": ARCHITECTURE_SCHEMA_VERSION,
            "config": checkpoint_config_record(config),
            "metadata": metadata,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "sampler": sampler_state,
            "step": completed_step,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "python_rng": random.getstate(),
        },
        temporary,
    )
    os.replace(temporary, path)


PythonRandomState = tuple[int, tuple[int, ...], float | None]


def checkpoint_config_record(config: PrimePhaseTrainingConfig) -> dict[str, object]:
    """Represent checkpoint configuration using restricted-loader-safe primitives."""
    record = cast(dict[str, object], asdict(config))
    record["matrix_parameterization"] = config.matrix_parameterization.value
    record["matrix_optimizer_treatment"] = config.matrix_optimizer_treatment.value
    record["byte_input"] = config.byte_input.value
    record["byte_output"] = config.byte_output.value
    record["root257_scale_parameterization"] = (
        config.root257_scale_parameterization.value
    )
    record["projective_readout_initialization"] = (
        config.projective_readout_initialization.value
    )
    return record


def _restore_checkpoint(
    path: Path,
    model: PrimePhaseLanguageModel,
    optimizer: torch.optim.Optimizer,
    train_sampler: DocumentRunSampler,
    config: PrimePhaseTrainingConfig,
) -> tuple[int, dict[str, object]]:
    """Restore persisted training state for a longer target step count."""
    payload = cast(
        dict[str, object], torch.load(path, map_location="cpu", weights_only=True)
    )
    if payload.get("architecture_key") != ARCHITECTURE_KEY:
        raise ValueError("resume checkpoint architecture differs")
    if payload.get("architecture_schema_version") != ARCHITECTURE_SCHEMA_VERSION:
        raise ValueError("resume checkpoint architecture schema differs")

    saved_config = cast(dict[str, object], payload["config"])
    for key, value in checkpoint_config_record(config).items():
        if key != "steps" and saved_config.get(key) != value:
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
    return start_step, cast(dict[str, object], payload["metadata"])


def run(
    config: PrimePhaseTrainingConfig,
    corpus_path: Path,
    spans_path: Path,
    semantic_index_path: Path,
    output_path: Path,
    checkpoint_path: Path,
    resume_path: Path | None = None,
) -> None:
    """Train from scratch or resume persisted state to a larger terminal step."""
    _validate_config(config)
    if not torch.cuda.is_available():
        raise RuntimeError("PrimePhase real training requires CUDA")
    if output_path.exists() or checkpoint_path.exists():
        raise FileExistsError("a new run requires new output and checkpoint paths")
    if resume_path is not None and not resume_path.is_file():
        raise FileNotFoundError(resume_path)

    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)

    packed = map_corpus(corpus_path, device, force_host=True)
    spans = parse_spans(spans_path)
    partitions = partition_corpus(spans, config.sequence_length, 0.05, 4)
    with SemanticCoordinateIndex(semantic_index_path) as index:
        index_metadata = index.metadata()
        available_documents = frozenset(index.document_indices())
    if index_metadata.get("corpus_sha3_256") != packed.sha3_256:
        raise ValueError("semantic index and corpus hashes differ")
    if index_metadata.get("spans_sha3_256") != _file_sha3(spans_path):
        raise ValueError("semantic index and spans hashes differ")

    def indexed(segments: list[Segment]) -> list[Segment]:
        return [
            segment
            for segment in segments
            if segment.document_index in available_documents
        ]

    train_segments = indexed(partitions.train)
    iid_segments = indexed(partitions.iid_validation)
    ood_segments = indexed(partitions.ood_validation)
    if not train_segments or not iid_segments or not ood_segments:
        raise RuntimeError("semantic index misses a required corpus partition")

    train = DocumentRunSampler(
        packed,
        train_segments,
        "indexed real training documents",
        config.sequence_length,
        device,
        config.seed + 1,
    )
    iid_validation = DocumentSampler(
        packed,
        iid_segments,
        "indexed IID validation",
        config.sequence_length,
        device,
        config.seed + 2,
    )
    ood_validation = DocumentSampler(
        packed,
        ood_segments,
        "indexed held-book validation",
        config.sequence_length,
        device,
        config.seed + 3,
    )

    slots = tuple(
        PinnedBatchSlot(config.logical_batch_size, config.sequence_length)
        for _ in range(config.host_slots)
    )
    free_slots: queue.Queue[int] = queue.Queue()
    ready_slots: queue.Queue[ReadyMessage] = queue.Queue(maxsize=config.host_slots)
    for slot_index in range(config.host_slots):
        free_slots.put(slot_index)
    updates_to_run = config.steps

    def produce() -> None:
        try:
            with SemanticCoordinateIndex(semantic_index_path) as producer_index:
                adapter = SemanticTokenFactAdapter(
                    producer_index, cache_documents=2 * config.logical_batch_size
                )
                for _ in range(updates_to_run):
                    slot_index = free_slots.get()
                    started = time.perf_counter()
                    sample = train.sample_source(config.logical_batch_size)
                    slots[slot_index].fill(
                        sample[0], sample[1], adapter, sample[2], sample[3]
                    )
                    ready_slots.put(
                        ReadySlot(
                            slot_index,
                            time.perf_counter() - started,
                            train.state_dict(),
                        )
                    )
        except Exception as error:  # noqa: BLE001 - ferry failures to consumer
            ready_slots.put(ProducerFailure(error))

    phase_dtype = _torch_dtype(config.phase_dtype)
    if phase_dtype is torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("bfloat16 training requires CUDA BF16 support")
    model = PrimePhaseLanguageModel(
        matrix_parameterization=config.matrix_parameterization,
        byte_input=config.byte_input,
        byte_output=config.byte_output,
        root257_scale_parameterization=config.root257_scale_parameterization,
        projective_readout_initialization=(config.projective_readout_initialization),
    ).to(device=device, dtype=phase_dtype)
    eager_objective = PrimePhaseTrainingObjective(model)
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
        prime_optimizer_parameter_groups(model, config),
        lr=config.learning_rate,
        betas=(0.9, 0.95),
        fused=True,
    )
    start_step = 0
    resumed_metadata: dict[str, object] | None = None
    if resume_path is not None:
        start_step, resumed_metadata = _restore_checkpoint(
            resume_path, model, optimizer, train, config
        )
    updates_to_run = config.steps - start_step
    producer = threading.Thread(
        target=produce, name="prime-batch-producer", daemon=True
    )
    producer.start()

    root = Path(__file__).resolve().parents[2]
    provenance = checkpoint_provenance(
        root, root / "src" / "phase_the_first" / "prime_phase_language_model.py"
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    exposure = exposure_budget(train_segments, config.sequence_length)
    metadata: dict[str, object] = {
        "event": "start",
        "architecture_key": ARCHITECTURE_KEY,
        "architecture_schema_version": ARCHITECTURE_SCHEMA_VERSION,
        # Keep the journal/checkpoint metadata representation restricted-loader
        # safe.  The enum members are str subclasses and therefore serialize to
        # JSON without complaint, but pickle still records their Python globals.
        "config": checkpoint_config_record(config),
        "corpus_content_hash": packed.sha3_256,
        "corpus_content_hash_source": packed.sha3_256_source,
        "spans_content_hash": file_sha3_256(spans_path),
        "semantic_index_content_hash": file_sha3_256(semantic_index_path),
        "semantic_index_metadata": index_metadata,
        "parameters": parameter_count,
        "parameter_groups_and_regularizers": parameter_group_record(
            model, config.weight_decay
        ),
        "optimizer": {"name": "AdamW", "betas": [0.9, 0.95]},
        "schedule": "fixed",
        "precision": f"{config.phase_dtype}_parameters_compute_and_loss",
        "matrix_parameterization": config.matrix_parameterization.value,
        "matrix_optimizer_treatment": config.matrix_optimizer_treatment.value,
        "matrix_optimizer_geometry": {
            "matrix_gradient_multiplier": _matrix_gradient_multiplier(
                config.matrix_optimizer_treatment
            ),
            "matrix_learning_rate": config.learning_rate
            * _matrix_learning_rate_multiplier(config.matrix_optimizer_treatment),
            "ordinary_learning_rate": config.learning_rate,
        },
        "byte_input": config.byte_input.value,
        "byte_output": config.byte_output.value,
        "root257_scale_parameterization": config.root257_scale_parameterization.value,
        "projective_readout_initialization": (
            config.projective_readout_initialization.value
        ),
        "input_byte_codebook": {
            "sha3_256": tensor_content_hash(model.token_codebook),
            "shape": list(model.token_codebook.shape),
            "dtype": str(model.token_codebook.dtype),
        },
        "chunks": chunk_ranges(config.logical_batch_size, config.physical_cap),
        "training_exposure": exposure._asdict(),
        "device": torch.cuda.get_device_name(),
        "runner_source_sha3_256": file_sha3_256(Path(__file__)),
        **provenance.payload(),
    }
    output_codebook = output_byte_codebook(model.output)
    metadata["output_byte_codebook"] = {
        "sha3_256": tensor_content_hash(output_codebook),
        "shape": list(output_codebook.shape),
        "dtype": str(output_codebook.dtype),
    }
    if resume_path is not None:
        assert resumed_metadata is not None
        metadata["resume"] = {
            "checkpoint": str(resume_path.resolve()),
            "checkpoint_sha3_256": _file_sha3(resume_path),
            "step": start_step,
            "source_git_commit": resumed_metadata.get("git_commit", "unavailable"),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Observability and persistence are intentionally independent contracts:
    # emit one measurement per completed update, while retaining checkpoints
    # on the logarithmic schedule (which always includes the terminal step).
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
    experiment_started = time.perf_counter()
    last_metrics_publish = experiment_started
    torch.cuda.reset_peak_memory_stats()
    consumed_sampler_state = train.state_dict()

    with (
        output_path.open("x", encoding="utf-8") as log,
        SemanticCoordinateIndex(semantic_index_path) as evaluation_index,
    ):
        evaluation_adapter = SemanticTokenFactAdapter(
            evaluation_index, cache_documents=2 * config.logical_batch_size
        )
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
                name="prime-phase-build-activity",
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
            logical_loss = torch.zeros((), device=device, dtype=phase_dtype)
            readout_metrics = torch.zeros(6, device=device, dtype=torch.float32)
            for start, stop in chunks:
                batch = slot.device_chunk(start, stop, device, phase_dtype)
                chunk = cast(PrimePhaseObjectiveMeasurement, training_objective(*batch))
                weight = (stop - start) / config.logical_batch_size
                (weight * chunk.loss).backward()
                logical_loss += weight * chunk.loss.detach()
                chunk_metrics = torch.stack(
                    (
                        chunk.resultant_magnitude,
                        chunk.normalized_coherence,
                        chunk.effective_concentration,
                        chunk.logit_rms,
                        chunk.entropy,
                        chunk.logit_scale,
                    )
                ).float()
                readout_metrics += weight * chunk_metrics.detach()
            transform_matrix_gradients_for_optimizer_(model, config)
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.grad_clip, error_if_nonfinite=True
            )
            optimizer.step()
            model.project_parameters_()
            torch.cuda.synchronize()
            update_seconds = time.perf_counter() - update_started
            training_seconds += update_seconds
            completed_updates = step - start_step
            if completed_updates > 1:
                steady_training_seconds += update_seconds
            train_bpb = float(logical_loss) / math.log(2.0)
            consumed_sampler_state = message.sampler_state
            free_slots.put(message.index)

            targets_seen = step * config.targets_per_update
            segment_targets_seen = completed_updates * config.targets_per_update
            record: dict[str, object] = {
                "event": "measurement",
                "step": step,
                "bpb/train": train_bpb,
                "optimization/gradient_norm": float(gradient_norm),
                "optimization/learning_rate": config.learning_rate,
                "optimization/matrix_learning_rate": (
                    config.learning_rate
                    * _matrix_learning_rate_multiplier(
                        config.matrix_optimizer_treatment
                    )
                ),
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
                "time/training_seconds": training_seconds,
                "time/experiment_seconds": time.perf_counter() - experiment_started,
            }
            if step in validation_events:
                record["bpb/validation_iid"] = _evaluate(
                    model,
                    eager_objective,
                    iid_validation,
                    evaluation_adapter,
                    config,
                    device,
                )
                record["bpb/validation_ood"] = _evaluate(
                    model,
                    eager_objective,
                    ood_validation,
                    evaluation_adapter,
                    config,
                    device,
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
                        f"{checkpoint_path.stem}.step-{step:06d}"
                        f"{checkpoint_path.suffix}"
                    )
                )
                _save_checkpoint(
                    scheduled_checkpoint,
                    model,
                    optimizer,
                    consumed_sampler_state,
                    step,
                    config,
                    metadata,
                )
                checkpoint_record = {
                    "event": "checkpoint",
                    "step": step,
                    "path": str(scheduled_checkpoint),
                    "sha3_256": _file_sha3(scheduled_checkpoint),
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
        "checkpoint_sha3_256": _file_sha3(checkpoint_path),
        "experiment_seconds": time.perf_counter() - experiment_started,
    }
    with output_path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(terminal, sort_keys=True) + "\n")
    print(json.dumps(terminal, sort_keys=True), flush=True)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--spans", type=Path, required=True)
    parser.add_argument("--semantic-index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=1_847_293_651)
    parser.add_argument("--physical-cap", type=int, default=18)
    parser.add_argument("--host-slots", type=int, default=2)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--validation-interval", type=int, default=250)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument(
        "--phase-dtype",
        choices=("float16", "bfloat16", "float32"),
        default="float32",
    )
    parser.add_argument(
        "--matrix-parameterization",
        choices=tuple(item.value for item in MatrixParameterization),
        default=MatrixParameterization.EUCLIDEAN.value,
    )
    parser.add_argument(
        "--matrix-optimizer-treatment",
        choices=tuple(item.value for item in PrimePhaseMatrixOptimizerTreatment),
        default=PrimePhaseMatrixOptimizerTreatment.SHARED_ANGLE_STEP.value,
    )
    parser.add_argument(
        "--byte-input",
        choices=tuple(item.value for item in PrimePhaseByteInput),
        default=PrimePhaseByteInput.CENTERED_ORTHOGONAL_BITS.value,
    )
    parser.add_argument(
        "--byte-output",
        choices=tuple(item.value for item in PrimePhaseByteOutput),
        default=PrimePhaseByteOutput.PROJECTIVE_BITS.value,
    )
    parser.add_argument(
        "--root257-scale-parameterization",
        choices=tuple(item.value for item in PrimePhaseRoot257ScaleParameterization),
        default=PrimePhaseRoot257ScaleParameterization.LEARNED_RAW_INVERSE_RESIDUAL.value,
    )
    parser.add_argument(
        "--projective-readout-initialization",
        choices=tuple(item.value for item in PrimePhaseProjectiveReadoutInitialization),
        default=(PrimePhaseProjectiveReadoutInitialization.UNIFORM_LOGITS_ZERO.value),
    )
    return parser.parse_args()


def main() -> None:
    args = arguments()
    config = PrimePhaseTrainingConfig(
        seed=cast(int, args.seed),
        steps=cast(int, args.steps),
        physical_cap=cast(int, args.physical_cap),
        host_slots=cast(int, args.host_slots),
        eval_batches=cast(int, args.eval_batches),
        validation_interval=cast(int, args.validation_interval),
        compile_model=not cast(bool, args.eager),
        matrix_parameterization=MatrixParameterization(
            cast(str, args.matrix_parameterization)
        ),
        matrix_optimizer_treatment=PrimePhaseMatrixOptimizerTreatment(
            cast(str, args.matrix_optimizer_treatment)
        ),
        phase_dtype=cast(str, args.phase_dtype),
        byte_input=PrimePhaseByteInput(cast(str, args.byte_input)),
        byte_output=PrimePhaseByteOutput(cast(str, args.byte_output)),
        root257_scale_parameterization=PrimePhaseRoot257ScaleParameterization(
            cast(str, args.root257_scale_parameterization)
        ),
        projective_readout_initialization=PrimePhaseProjectiveReadoutInitialization(
            cast(str, args.projective_readout_initialization)
        ),
    )
    run(
        config,
        cast(Path, args.corpus),
        cast(Path, args.spans),
        cast(Path, args.semantic_index),
        cast(Path, args.output),
        cast(Path, args.checkpoint),
        cast(Path | None, args.resume),
    )


if __name__ == "__main__":
    main()
