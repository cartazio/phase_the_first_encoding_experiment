"""Shared real-corpus training for the two Qwen3-nano input treatments.

Author: Carter Schonwald
"""

from __future__ import annotations

import json
import math
import os
import platform
import random
import sys
import threading
import time
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import NamedTuple, Protocol, TextIO, cast

import safetensors.torch
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch._inductor.runtime.cache_dir_utils import cache_dir as inductor_cache_dir

from .corpus_sampling import DocumentSampler, Segment, pack_corpus
from .phase_scalar_hybrid import (
    checkpoint_provenance,
    file_sha3_256,
    parse_spans,
    partition_corpus,
)
from .qwen3_nano import (
    ARCHITECTURE_SCHEMA_VERSION,
    EmbeddingFlavor,
    LanguageModelLogits,
    Qwen3NanoByteLanguageModel,
    Qwen3NanoPretrainedEmbeddingLanguageModel,
    parameter_count,
    trainable_parameter_count,
)
from .qwen3_nano import (
    Config as ModelConfig,
)
from .token_corpus import (
    TokenDocumentSampler,
    map_token_corpus,
    read_token_corpus_metadata,
)
from .training_schedule import logarithmic_event_steps, periodic_event_steps

QWEN_INPUT_ARCHITECTURE_KEY = "qwen3_nano.input_treatments.v1"


class LoadFile(Protocol):
    def __call__(
        self, filename: str | os.PathLike[str], device: str = "cpu"
    ) -> dict[str, Tensor]: ...


load_file = cast(LoadFile, safetensors.torch.load_file)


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


class InputTreatment(str, Enum):
    BYTE = "byte"
    PRETRAINED_QWEN_EMBEDDING = "pretrained_qwen_embedding"


@dataclass(frozen=True)
class TrainingConfig:
    treatment: InputTreatment
    seed: int = 5_024_853_525_237_355_514
    steps: int = 1_000
    batch_size: int = 256
    sequence_length: int = 64
    learning_rate: float = 3.0e-4
    minimum_learning_rate: float = 3.0e-5
    warmup_steps: int = 10
    weight_decay: float = 0.1
    gradient_clip: float = 1.0
    evaluation_interval: int = 25
    evaluation_batches: int = 8
    compile_model: bool = True
    dtype: str = "bfloat16"

    @property
    def tokens_per_update(self) -> int:
        return self.batch_size * self.sequence_length


@dataclass(frozen=True)
class TrainingPaths:
    output: Path
    checkpoint_directory: Path
    byte_corpus: Path | None = None
    byte_spans: Path | None = None
    token_manifest: Path | None = None
    resume: Path | None = None


class CategoricalBatch(NamedTuple):
    tokens: Tensor
    targets: Tensor
    position: Tensor
    document: Tensor
    target_source_bytes: Tensor


class CategoricalSampler(Protocol):
    def sample(self, batch_size: int) -> CategoricalBatch: ...

    def state_dict(self) -> dict[str, Tensor]: ...

    def load_state_dict(self, state: dict[str, Tensor]) -> None: ...

    def reset(self) -> None: ...


class ByteSampler:
    def __init__(self, sampler: DocumentSampler) -> None:
        self.sampler = sampler

    def sample(self, batch_size: int) -> CategoricalBatch:
        tokens, targets, position, document = self.sampler.sample(batch_size)
        return CategoricalBatch(
            tokens,
            targets,
            position,
            document,
            torch.ones_like(targets),
        )

    def state_dict(self) -> dict[str, Tensor]:
        return self.sampler.state_dict()

    def load_state_dict(self, state: dict[str, Tensor]) -> None:
        self.sampler.load_state_dict(state)

    def reset(self) -> None:
        self.sampler.reset()


class PreparedTokenSampler:
    def __init__(self, sampler: TokenDocumentSampler) -> None:
        self.sampler = sampler

    def sample(self, batch_size: int) -> CategoricalBatch:
        return CategoricalBatch(*self.sampler.sample(batch_size))

    def state_dict(self) -> dict[str, Tensor]:
        return self.sampler.state_dict()

    def load_state_dict(self, state: dict[str, Tensor]) -> None:
        self.sampler.load_state_dict(state)

    def reset(self) -> None:
        self.sampler.reset()


class PreparedTreatment(NamedTuple):
    model: Qwen3NanoByteLanguageModel | Qwen3NanoPretrainedEmbeddingLanguageModel
    train: CategoricalSampler
    iid: CategoricalSampler
    ood: CategoricalSampler
    data_identity: dict[str, object]


def _model_config(config: TrainingConfig) -> ModelConfig:
    return ModelConfig(
        seed=config.seed,
        layers=12,
        model_width=352,
        query_heads=8,
        key_value_heads=2,
        vanilla_intermediate_size=1179,
        phase_intermediate_size=1179,
        embedding_flavor=EmbeddingFlavor.VANILLA.value,
    )


def _validate(config: TrainingConfig, paths: TrainingPaths) -> None:
    if config.steps < 1 or config.batch_size < 1 or config.sequence_length < 1:
        raise ValueError("steps, batch size, and sequence length must be positive")
    if not 0 <= config.warmup_steps < config.steps:
        raise ValueError("warmup must be shorter than the run")
    if config.dtype not in {"float16", "bfloat16", "float32"}:
        raise ValueError("dtype must be float16, bfloat16, or float32")
    if paths.output.exists():
        raise FileExistsError(paths.output)
    if config.treatment is InputTreatment.BYTE:
        if paths.byte_corpus is None or paths.byte_spans is None:
            raise ValueError("byte treatment requires corpus and spans")
    elif paths.token_manifest is None:
        raise ValueError("pretrained treatment requires a token manifest")
    if paths.resume is not None and not paths.resume.is_file():
        raise FileNotFoundError(paths.resume)


def learning_rate(config: TrainingConfig, completed_step: int) -> float:
    if completed_step <= config.warmup_steps and config.warmup_steps:
        return config.learning_rate * completed_step / config.warmup_steps
    progress = (completed_step - config.warmup_steps) / max(
        1, config.steps - config.warmup_steps
    )
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return config.minimum_learning_rate + cosine * (
        config.learning_rate - config.minimum_learning_rate
    )


def _byte_treatment(
    config: TrainingConfig, paths: TrainingPaths, device: torch.device
) -> PreparedTreatment:
    assert paths.byte_corpus is not None and paths.byte_spans is not None
    corpus_bytes = paths.byte_corpus.read_bytes()
    packed = pack_corpus(corpus_bytes, device)
    spans = parse_spans(paths.byte_spans)
    partitions = partition_corpus(spans, config.sequence_length, 0.05, 4)

    def sampler(segments: list[Segment], label: str, seed: int) -> ByteSampler:
        return ByteSampler(
            DocumentSampler(
                packed,
                segments,
                label,
                config.sequence_length,
                device,
                seed,
            )
        )

    model = Qwen3NanoByteLanguageModel(_model_config(config), len(spans))
    return PreparedTreatment(
        model,
        sampler(partitions.train, "training bytes", config.seed + 1),
        sampler(partitions.iid_validation, "IID bytes", config.seed + 2),
        sampler(partitions.ood_validation, "OOD bytes", config.seed + 3),
        {
            "corpus": str(paths.byte_corpus.resolve()),
            "corpus_sha3_256": file_sha3_256(paths.byte_corpus),
            "spans": str(paths.byte_spans.resolve()),
            "spans_sha3_256": file_sha3_256(paths.byte_spans),
            "vocabulary_size": 256,
        },
    )


def _pretrained_treatment(
    config: TrainingConfig, paths: TrainingPaths, device: torch.device
) -> PreparedTreatment:
    assert paths.token_manifest is not None
    metadata = read_token_corpus_metadata(paths.token_manifest)
    corpus = map_token_corpus(paths.token_manifest, device)
    spans = parse_spans(metadata.files.spans)
    partitions = partition_corpus(spans, config.sequence_length, 0.05, 4)
    archive = load_file(metadata.files.pretrained_embeddings, device="cpu")
    source_ids = archive["source_token_ids"].to(torch.int32)
    if not torch.equal(source_ids, corpus.active_source_token_ids.cpu()):
        raise ValueError("pretrained embedding rows and active token IDs differ")
    embeddings = archive["weight"]

    def sampler(segments: list[Segment], label: str, seed: int) -> PreparedTokenSampler:
        return PreparedTokenSampler(
            TokenDocumentSampler(
                corpus,
                segments,
                label,
                config.sequence_length,
                device,
                seed,
            )
        )

    model = Qwen3NanoPretrainedEmbeddingLanguageModel(_model_config(config), embeddings)
    return PreparedTreatment(
        model,
        sampler(partitions.train, "training Qwen tokens", config.seed + 1),
        sampler(partitions.iid_validation, "IID Qwen tokens", config.seed + 2),
        sampler(partitions.ood_validation, "OOD Qwen tokens", config.seed + 3),
        {
            "manifest": str(paths.token_manifest.resolve()),
            "manifest_sha3_256": file_sha3_256(paths.token_manifest),
            "tokenizer_repository": metadata.tokenizer_repository,
            "tokenizer_revision": metadata.tokenizer_revision,
            "source_corpus_sha3_256": metadata.source_corpus_sha3_256,
            "token_count": metadata.token_count,
            "active_vocabulary_size": metadata.active_vocabulary_size,
            "active_source_token_ids_sha3_256": metadata.file_hashes[
                metadata.files.active_source_token_ids.name
            ],
        },
    )


def prepare_treatment(
    config: TrainingConfig, paths: TrainingPaths, device: torch.device
) -> PreparedTreatment:
    if config.treatment is InputTreatment.BYTE:
        return _byte_treatment(config, paths, device)
    return _pretrained_treatment(config, paths, device)


def _optimizer_groups(model: nn.Module, weight_decay: float) -> list[dict[str, object]]:
    matrices: list[nn.Parameter] = []
    gains: list[nn.Parameter] = []
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        (matrices if parameter.ndim >= 2 else gains).append(parameter)
    return [
        {"params": matrices, "weight_decay": weight_decay},
        {"params": gains, "weight_decay": 0.0},
    ]


def _per_token_nll(model: nn.Module, batch: CategoricalBatch) -> Tensor:
    logits = cast(
        LanguageModelLogits,
        model(batch.tokens, batch.position, batch.document),
    ).total
    return F.cross_entropy(
        logits.flatten(0, 1), batch.targets.flatten(), reduction="none"
    ).reshape_as(batch.targets)


@torch.no_grad()
def evaluate_bpb(
    model: nn.Module,
    sampler: CategoricalSampler,
    config: TrainingConfig,
    device: torch.device,
) -> float:
    was_training = model.training
    model.eval()
    state = sampler.state_dict()
    sampler.reset()
    total_nll = torch.zeros((), device=device, dtype=torch.float64)
    source_bytes = torch.zeros((), device=device, dtype=torch.long)
    for _ in range(config.evaluation_batches):
        batch = sampler.sample(config.batch_size)
        evaluation_dtype = _torch_dtype(config.dtype)
        with torch.autocast(
            device.type,
            dtype=evaluation_dtype,
            enabled=evaluation_dtype is not torch.float32,
        ):
            nll = _per_token_nll(model, batch)
        total_nll += nll.double().sum()
        source_bytes += batch.target_source_bytes.sum()
    sampler.load_state_dict(state)
    model.train(was_training)
    return float(total_nll / source_bytes / math.log(2.0))


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    sampler: CategoricalSampler,
    completed_step: int,
    tokens_seen: int,
    source_bytes_seen: int,
    config: TrainingConfig,
    metadata: dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "architecture_key": QWEN_INPUT_ARCHITECTURE_KEY,
            "architecture_schema_version": ARCHITECTURE_SCHEMA_VERSION,
            "config": {**asdict(config), "treatment": config.treatment.value},
            "metadata": metadata,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "sampler": sampler.state_dict(),
            "step": completed_step,
            "tokens_seen": tokens_seen,
            "source_bytes_seen": source_bytes_seen,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "python_rng": random.getstate(),
        },
        temporary,
    )
    os.replace(temporary, path)


PythonRandomState = tuple[int, tuple[int, ...], float | None]


def _restore_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    sampler: CategoricalSampler,
    config: TrainingConfig,
) -> tuple[int, int, int]:
    payload = cast(
        dict[str, object], torch.load(path, map_location="cpu", weights_only=True)
    )
    if payload.get("architecture_key") != QWEN_INPUT_ARCHITECTURE_KEY:
        raise ValueError("resume checkpoint has a different architecture")
    if payload.get("architecture_schema_version") != ARCHITECTURE_SCHEMA_VERSION:
        raise ValueError("resume checkpoint has a different schema")
    saved_config = cast(dict[str, object], payload["config"])
    expected_config = {**asdict(config), "treatment": config.treatment.value}
    for key, value in expected_config.items():
        if saved_config.get(key) != value:
            raise ValueError(f"resume configuration differs at {key}")
    step = cast(int, payload["step"])
    if config.steps <= step:
        raise ValueError("target steps must exceed the resume checkpoint step")
    model.load_state_dict(cast(dict[str, Tensor], payload["model"]), strict=True)
    optimizer.load_state_dict(cast(dict[str, object], payload["optimizer"]))
    sampler.load_state_dict(cast(dict[str, Tensor], payload["sampler"]))
    torch.set_rng_state(cast(Tensor, payload["torch_rng"]))
    torch.cuda.set_rng_state_all(cast(list[Tensor], payload["cuda_rng"]))
    random.setstate(cast(PythonRandomState, payload["python_rng"]))
    return (
        step,
        cast(int, payload["tokens_seen"]),
        cast(int, payload["source_bytes_seen"]),
    )


def _torch_dtype(dtype: str) -> torch.dtype:
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[dtype]


def run(config: TrainingConfig, paths: TrainingPaths) -> None:
    _validate(config, paths)
    if not torch.cuda.is_available():
        raise RuntimeError("Qwen input treatments require CUDA")
    device = torch.device("cuda")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    torch.set_float32_matmul_precision("high")

    prepared = prepare_treatment(config, paths, device)
    training_dtype = _torch_dtype(config.dtype)
    if training_dtype is torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("bfloat16 training requires CUDA BF16 support")
    raw_model = prepared.model.to(device=device, dtype=training_dtype)
    optimizer = torch.optim.AdamW(
        _optimizer_groups(raw_model, config.weight_decay),
        lr=config.learning_rate,
        betas=(0.9, 0.95),
        fused=True,
    )
    start_step = 0
    tokens_seen = 0
    source_bytes_seen = 0
    if paths.resume is not None:
        start_step, tokens_seen, source_bytes_seen = _restore_checkpoint(
            paths.resume,
            raw_model,
            optimizer,
            prepared.train,
            config,
        )
    model: nn.Module = raw_model
    if config.compile_model:
        model = cast(
            nn.Module,
            torch.compile(raw_model, fullgraph=True, dynamic=False, mode="default"),
        )

    root = Path(__file__).resolve().parents[2]
    provenance = checkpoint_provenance(root, root / "src/phase_the_first/qwen3_nano.py")
    metadata: dict[str, object] = {
        "event": "start",
        "architecture_key": QWEN_INPUT_ARCHITECTURE_KEY,
        "architecture_schema_version": ARCHITECTURE_SCHEMA_VERSION,
        "config": {**asdict(config), "treatment": config.treatment.value},
        "model_config": asdict(_model_config(config)),
        "parameters_total": parameter_count(raw_model),
        "parameters_trainable": trainable_parameter_count(raw_model),
        "backbone_parameters": parameter_count(raw_model.backbone),
        "optimizer": {"name": "AdamW", "betas": [0.9, 0.95]},
        "schedule": "10-step linear ramp then cosine decay",
        "precision": (
            "float32 parameters; autocast disabled"
            if training_dtype is torch.float32
            else f"{config.dtype} parameters; autocast enabled"
        ),
        "runtime": {
            "python": sys.version,
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_git": torch.version.git_version,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "virtual_environment": os.environ.get("VIRTUAL_ENV"),
            "uv_executable": os.environ.get("UV_EXECUTABLE"),
        },
        "data": prepared.data_identity,
        "device": torch.cuda.get_device_name(),
        "runner_source_sha3_256": file_sha3_256(Path(__file__)),
        **provenance.payload(),
    }
    if paths.resume is not None:
        metadata["resume"] = {
            "path": str(paths.resume.resolve()),
            "sha3_256": file_sha3_256(paths.resume),
            "step": start_step,
        }
    paths.output.parent.mkdir(parents=True, exist_ok=True)
    paths.checkpoint_directory.mkdir(parents=True, exist_ok=True)
    measurement_events = range(start_step + 1, config.steps + 1)
    validation_events = frozenset(
        {1, *periodic_event_steps(config.steps, config.evaluation_interval)}
    )
    checkpoint_events = frozenset(logarithmic_event_steps(config.steps, 3))
    started = time.perf_counter()
    last_publish = started
    training_seconds = 0.0

    with paths.output.open("x", encoding="utf-8") as log:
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
                name="qwen3-build-activity",
                daemon=True,
            )
            build_activity_thread.start()
        for step in range(start_step + 1, config.steps + 1):
            batch = prepared.train.sample(config.batch_size)
            rate = learning_rate(config, step)
            for group in optimizer.param_groups:
                group["lr"] = rate
            optimizer.zero_grad(set_to_none=True)
            update_started = time.perf_counter()
            with torch.autocast(
                device.type,
                dtype=training_dtype,
                enabled=training_dtype is not torch.float32,
            ):
                per_token_nll = _per_token_nll(model, batch)
                loss = per_token_nll.mean()
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                (
                    parameter
                    for parameter in raw_model.parameters()
                    if parameter.requires_grad
                ),
                config.gradient_clip,
                error_if_nonfinite=True,
            )
            optimizer.step()
            torch.cuda.synchronize()
            update_seconds = time.perf_counter() - update_started
            training_seconds += update_seconds
            tokens_seen += batch.targets.numel()
            batch_source_bytes = int(batch.target_source_bytes.sum())
            source_bytes_seen += batch_source_bytes

            if step in measurement_events or step in validation_events:
                record: dict[str, object] = {
                    "event": "measurement",
                    "step": step,
                    "bpb/train": float(
                        per_token_nll.detach().double().sum()
                        / batch_source_bytes
                        / math.log(2.0)
                    ),
                    "optimization/gradient_norm": float(gradient_norm),
                    "optimization/learning_rate": rate,
                    "data/tokens_seen": tokens_seen,
                    "data/source_bytes_seen": source_bytes_seen,
                    "performance/update_seconds": update_seconds,
                    "performance/tokens_per_training_second": (
                        tokens_seen / training_seconds
                    ),
                    "performance/source_bytes_per_training_second": (
                        source_bytes_seen / training_seconds
                    ),
                    "time/training_seconds": training_seconds,
                    "time/experiment_seconds": time.perf_counter() - started,
                }
                if step in validation_events:
                    record["bpb/validation_iid"] = evaluate_bpb(
                        model, prepared.iid, config, device
                    )
                    record["bpb/validation_ood"] = evaluate_bpb(
                        model, prepared.ood, config, device
                    )
                if build_activity_thread is not None:
                    build_activity_stop.set()
                    build_activity_thread.join()
                    build_activity_thread = None
                log.write(json.dumps(record, sort_keys=True) + "\n")
                now = time.perf_counter()
                if now - last_publish >= 2.0 or step in validation_events:
                    log.flush()
                    print(json.dumps(record, sort_keys=True), flush=True)
                    last_publish = now

            if step in checkpoint_events:
                checkpoint = paths.checkpoint_directory / f"step-{step:06d}.pt"
                if checkpoint.exists():
                    raise FileExistsError(checkpoint)
                _save_checkpoint(
                    checkpoint,
                    raw_model,
                    optimizer,
                    prepared.train,
                    step,
                    tokens_seen,
                    source_bytes_seen,
                    config,
                    metadata,
                )
                record = {
                    "event": "checkpoint",
                    "step": step,
                    "path": str(checkpoint.resolve()),
                    "sha3_256": file_sha3_256(checkpoint),
                }
                log.write(json.dumps(record, sort_keys=True) + "\n")
                log.flush()

        terminal = {
            "event": "complete",
            "step": config.steps,
            "experiment_seconds": time.perf_counter() - started,
        }
        log.write(json.dumps(terminal, sort_keys=True) + "\n")
        log.flush()
        print(json.dumps(terminal, sort_keys=True), flush=True)
