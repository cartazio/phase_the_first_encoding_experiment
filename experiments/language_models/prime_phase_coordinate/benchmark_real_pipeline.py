"""Benchmark two-slot real-corpus preparation overlapped with prime-model training.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor

from phase_the_first.corpus_sampling import DocumentRunSampler, map_corpus
from phase_the_first.geometry import Phase
from phase_the_first.phase_scalar_hybrid import (
    optimizer_parameter_groups,
    parse_spans,
    partition_corpus,
)
from phase_the_first.prime_phase_language_model import PrimePhaseLanguageModel
from phase_the_first.semantic_batches import SemanticTokenFactAdapter
from phase_the_first.semantic_coordinates import (
    ClassRunKindPhase,
    ContextPositionPhase,
    LayerSequencePosition,
    SentenceInParagraphPhase,
    TokenInputFacts,
    WordInSentencePhase,
    require_device_predicate,
)
from phase_the_first.semantic_index import SemanticCoordinateIndex

LOGICAL_BATCH_SIZE = 41
SEQUENCE_LENGTH = 257


@dataclass(frozen=True)
class ReadySlot:
    index: int
    preparation_seconds: float


@dataclass(frozen=True)
class ProducerFailure:
    error: Exception


ReadyMessage = ReadySlot | ProducerFailure


class PrimePhaseTrainingObjective(torch.nn.Module):
    """Keep byte cross-entropy inside the same compiled graph as the model."""

    def __init__(self, model: PrimePhaseLanguageModel) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        tokens: Tensor,
        targets: Tensor,
        facts: TokenInputFacts,
        context: LayerSequencePosition,
    ) -> Tensor:
        prediction = self.model(tokens, facts, context)
        return F.cross_entropy(prediction.byte.values.flatten(0, 1), targets.flatten())


class PinnedBatchSlot:
    """One reusable pinned logical batch, including already-built phase facts."""

    def __init__(self) -> None:
        token_shape = (LOGICAL_BATCH_SIZE, SEQUENCE_LENGTH)
        phase_shape = (*token_shape, 1)
        self.tokens = torch.empty(token_shape, dtype=torch.int64, pin_memory=True)
        self.targets = torch.empty(token_shape, dtype=torch.int64, pin_memory=True)
        self.word_phase = torch.empty(phase_shape, pin_memory=True)
        self.sentence_phase = torch.empty(phase_shape, pin_memory=True)
        self.class_phase = torch.empty(phase_shape, pin_memory=True)
        self.context_phase = torch.empty(phase_shape, pin_memory=True)

    def fill(
        self,
        tokens: Tensor,
        targets: Tensor,
        adapter: SemanticTokenFactAdapter,
        document_position: Tensor,
        document: Tensor,
    ) -> None:
        if any(
            value.device.type != "cpu"
            for value in (tokens, targets, document_position, document)
        ):
            raise ValueError("real pipeline producer requires host corpus samples")
        inputs = adapter.build(tokens, document_position, document)
        self.tokens.copy_(tokens)
        self.targets.copy_(targets)
        self.word_phase.copy_(inputs.token_facts.word_in_sentence.phase.radians)
        self.sentence_phase.copy_(
            inputs.token_facts.sentence_in_paragraph.phase.radians
        )
        self.class_phase.copy_(inputs.token_facts.class_run_kind.phase.radians)
        self.context_phase.copy_(inputs.context_position.context.phase.radians)

    def device_chunk(
        self, start: int, stop: int, device: torch.device
    ) -> tuple[Tensor, Tensor, TokenInputFacts, LayerSequencePosition]:
        section = slice(start, stop)

        def copied(value: Tensor) -> Tensor:
            return value[section].to(device=device, non_blocking=True)

        facts = TokenInputFacts(
            WordInSentencePhase(Phase(copied(self.word_phase))),
            SentenceInParagraphPhase(Phase(copied(self.sentence_phase))),
            ClassRunKindPhase(Phase(copied(self.class_phase))),
        )
        context = LayerSequencePosition(
            ContextPositionPhase(Phase(copied(self.context_phase)))
        )
        return copied(self.tokens), copied(self.targets), facts, context


def arguments() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[3]
    data = root / "data" / "gitenberg_full"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-cap", type=int, required=True)
    parser.add_argument("--host-slots", type=int, default=2)
    parser.add_argument(
        "--execution-mode",
        choices=("eager", "compile"),
        default="eager",
    )
    parser.add_argument("--warmup-updates", type=int, default=1)
    parser.add_argument("--measured-updates", type=int, default=3)
    parser.add_argument(
        "--profile-trace",
        type=Path,
        help="capture the first measured update as a Kineto Chrome trace",
    )
    parser.add_argument(
        "--corpus", type=Path, default=data / "gitenberg_english_snapshot_v1.bin"
    )
    parser.add_argument(
        "--spans",
        type=Path,
        default=data / "gitenberg_english_snapshot_v1_spans.tsv",
    )
    parser.add_argument(
        "--semantic-index",
        type=Path,
        default=data / "semantic_coordinates_utf8_grapheme_v1.sqlite3",
    )
    return parser.parse_args()


def _chunks(cap: int) -> tuple[tuple[int, int], ...]:
    return tuple(
        (start, min(start + cap, LOGICAL_BATCH_SIZE))
        for start in range(0, LOGICAL_BATCH_SIZE, cap)
    )


def main() -> None:
    args = arguments()
    physical_cap = cast(int, args.physical_cap)
    host_slots = cast(int, args.host_slots)
    execution_mode = cast(str, args.execution_mode)
    warmup_updates = cast(int, args.warmup_updates)
    measured_updates = cast(int, args.measured_updates)
    profile_trace = cast(Path | None, args.profile_trace)
    corpus_path = cast(Path, args.corpus)
    spans_path = cast(Path, args.spans)
    index_path = cast(Path, args.semantic_index)
    if not 1 <= physical_cap <= LOGICAL_BATCH_SIZE:
        raise ValueError("physical cap must lie in 1..41")
    if not 1 <= host_slots <= 8:
        raise ValueError("host slots must lie in 1..8")
    if warmup_updates < 0 or measured_updates < 1:
        raise ValueError("benchmark update counts are invalid")
    if not torch.cuda.is_available():
        raise RuntimeError("real prime pipeline benchmark requires CUDA")

    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(0xC0FFEE)
    torch.cuda.manual_seed_all(0xC0FFEE)
    packed = map_corpus(corpus_path, device, force_host=True)
    spans = parse_spans(spans_path)
    partitions = partition_corpus(spans, SEQUENCE_LENGTH, 0.05, 4)
    with SemanticCoordinateIndex(index_path) as index:
        available_documents = frozenset(index.document_indices())
    train_segments = [
        segment
        for segment in partitions.train
        if segment.document_index in available_documents
    ]
    if not train_segments:
        raise RuntimeError("semantic index has no currently usable training documents")
    sampler = DocumentRunSampler(
        packed,
        train_segments,
        "indexed real training documents",
        SEQUENCE_LENGTH,
        device,
        seed=0xC0FFEF,
    )

    slots = tuple(PinnedBatchSlot() for _ in range(host_slots))
    free_slots: queue.Queue[int] = queue.Queue()
    ready_slots: queue.Queue[ReadyMessage] = queue.Queue(maxsize=host_slots)
    for slot_index in range(host_slots):
        free_slots.put(slot_index)
    total_updates = warmup_updates + measured_updates

    def produce() -> None:
        try:
            with SemanticCoordinateIndex(index_path) as producer_index:
                adapter = SemanticTokenFactAdapter(
                    producer_index, cache_documents=2 * LOGICAL_BATCH_SIZE
                )
                for _ in range(total_updates):
                    slot_index = free_slots.get()
                    started = time.perf_counter()
                    tokens, targets, document_position, document = (
                        sampler.sample_source(LOGICAL_BATCH_SIZE)
                    )
                    slots[slot_index].fill(
                        tokens,
                        targets,
                        adapter,
                        document_position,
                        document,
                    )
                    ready_slots.put(
                        ReadySlot(slot_index, time.perf_counter() - started)
                    )
        except Exception as error:  # noqa: BLE001 - ferry thread failures to consumer
            ready_slots.put(ProducerFailure(error))

    producer = threading.Thread(
        target=produce, name="prime-batch-producer", daemon=True
    )
    producer.start()

    model = PrimePhaseLanguageModel().to(device)
    objective = PrimePhaseTrainingObjective(model)
    training_objective = (
        objective
        if execution_mode == "eager"
        else torch.compile(
            objective,
            fullgraph=True,
            dynamic=False,
            mode="default",
        )
    )
    optimizer = torch.optim.AdamW(
        optimizer_parameter_groups(model, weight_decay=0.1),
        lr=3.0e-4,
        betas=(0.9, 0.95),
        fused=True,
    )
    chunk_ranges = _chunks(physical_cap)
    measured_preparation: list[float] = []
    measured_ready_wait: list[float] = []
    measured_update: list[float] = []
    measured_end_to_end: list[float] = []
    measured_loss: list[float] = []
    measured_h2d_milliseconds: list[float] = []
    measured_h2d_enqueue: list[float] = []
    measured_final_barrier_wait: list[float] = []
    profiler = (
        torch.profiler.profile(
            activities=(
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ),
            profile_memory=True,
            record_shapes=True,
            with_stack=False,
        )
        if profile_trace is not None
        else None
    )

    for update in range(total_updates):
        profile_update = update == warmup_updates
        if profile_update:
            torch.cuda.reset_peak_memory_stats()
            if profiler is not None:
                profiler.start()
            torch.cuda.nvtx.range_push("prime_measured_update")
        end_to_end_started = time.perf_counter()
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
        logical_loss = torch.zeros((), device=device)
        h2d_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        h2d_enqueue_seconds = 0.0
        for start, stop in chunk_ranges:
            copy_started = torch.cuda.Event(enable_timing=True)
            copy_finished = torch.cuda.Event(enable_timing=True)
            enqueue_started = time.perf_counter()
            copy_started.record()
            tokens, targets, facts, context = slot.device_chunk(start, stop, device)
            copy_finished.record()
            h2d_enqueue_seconds += time.perf_counter() - enqueue_started
            h2d_events.append((copy_started, copy_finished))
            chunk_loss = training_objective(tokens, targets, facts, context)
            weight = (stop - start) / LOGICAL_BATCH_SIZE
            (weight * chunk_loss).backward()
            logical_loss += weight * chunk_loss.detach()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=False
        )
        require_device_predicate(
            torch.isfinite(gradient_norm), "gradient norm must be finite"
        )
        optimizer.step()
        model.project_parameters_()
        final_barrier_started = time.perf_counter()
        torch.cuda.synchronize()
        final_barrier_wait_seconds = time.perf_counter() - final_barrier_started
        update_seconds = time.perf_counter() - update_started
        h2d_milliseconds = sum(
            started.elapsed_time(finished) for started, finished in h2d_events
        )
        loss_value = cast(float, logical_loss.item())
        free_slots.put(message.index)
        if profile_update:
            torch.cuda.nvtx.range_pop()
            if profiler is not None:
                profiler.stop()
        end_to_end_seconds = time.perf_counter() - end_to_end_started
        if update >= warmup_updates:
            measured_preparation.append(message.preparation_seconds)
            measured_ready_wait.append(ready_wait)
            measured_update.append(update_seconds)
            measured_end_to_end.append(end_to_end_seconds)
            measured_loss.append(loss_value)
            measured_h2d_milliseconds.append(h2d_milliseconds)
            measured_h2d_enqueue.append(h2d_enqueue_seconds)
            measured_final_barrier_wait.append(final_barrier_wait_seconds)

    producer.join(timeout=5.0)
    if producer.is_alive():
        raise RuntimeError("real batch producer did not finish")
    total_measured_seconds = sum(measured_end_to_end)
    targets = measured_updates * LOGICAL_BATCH_SIZE * SEQUENCE_LENGTH
    profile_artifacts: dict[str, str] = {}
    if profiler is not None and profile_trace is not None:
        profile_trace.parent.mkdir(parents=True, exist_ok=True)
        profiler.export_chrome_trace(str(profile_trace))
        table_path = profile_trace.with_suffix(profile_trace.suffix + ".table.txt")
        table_text = cast(
            str,
            profiler.key_averages().table(
                sort_by="self_cuda_time_total",
                row_limit=100,
            ),
        )
        table_path.write_text(table_text, encoding="utf-8")
        profile_artifacts = {
            "profile_table": str(table_path),
            "profile_trace": str(profile_trace),
        }
    print(
        json.dumps(
            {
                "available_index_documents": len(available_documents),
                "chunks": chunk_ranges,
                "corpus_residency": "host",
                "cpu_preparation_seconds_mean": fmean(measured_preparation),
                "device": torch.cuda.get_device_name(),
                "dtype_storage": "float32",
                "end_to_end_seconds_mean": fmean(measured_end_to_end),
                "execution_mode": execution_mode,
                "final_barrier_wait_seconds_mean": fmean(measured_final_barrier_wait),
                "logical_batch": LOGICAL_BATCH_SIZE,
                "loss_mean": fmean(measured_loss),
                "h2d_enqueue_seconds_mean": fmean(measured_h2d_enqueue),
                "h2d_milliseconds_mean": fmean(measured_h2d_milliseconds),
                "measured_updates": measured_updates,
                "physical_cap": physical_cap,
                "pinned_host_slots": host_slots,
                "peak_memory_allocated_gib": torch.cuda.max_memory_allocated()
                / (1024**3),
                "peak_memory_reserved_gib": torch.cuda.max_memory_reserved()
                / (1024**3),
                "ready_wait_seconds_mean": fmean(measured_ready_wait),
                **profile_artifacts,
                "semantic_index": str(index_path),
                "target_byte_tokens_per_second": targets / total_measured_seconds,
                "training_seconds_mean": fmean(measured_update),
                "training_segments": len(train_segments),
                "warmup_updates": warmup_updates,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
