"""Reusable pinned-host pipeline pieces for PrimePhase training.

Author: Carter Schonwald
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from .geometry import Phase
from .prime_phase_language_model import PrimePhaseLanguageModel
from .semantic_batches import SemanticTokenFactAdapter
from .semantic_coordinates import (
    ClassRunKindPhase,
    ContextPositionPhase,
    LayerSequencePosition,
    SentenceInParagraphPhase,
    TokenInputFacts,
    WordInSentencePhase,
)


@dataclass(frozen=True)
class ReadySlot:
    """A producer-filled host slot and the time required to prepare it."""

    index: int
    preparation_seconds: float
    sampler_state: dict[str, Tensor]


@dataclass(frozen=True)
class ProducerFailure:
    """Move a producer-thread exception across the queue boundary."""

    error: Exception


ReadyMessage = ReadySlot | ProducerFailure


class PrimePhaseTrainingObjective(torch.nn.Module):
    """Keep byte cross-entropy inside the compiled model graph."""

    def __init__(self, model: PrimePhaseLanguageModel) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        tokens: Tensor,
        targets: Tensor,
        facts: TokenInputFacts,
        context: LayerSequencePosition,
    ) -> PrimePhaseObjectiveMeasurement:
        prediction = self.model(tokens, facts, context)
        loss = F.cross_entropy(prediction.byte.values.flatten(0, 1), targets.flatten())
        telemetry = prediction.readout
        return PrimePhaseObjectiveMeasurement(
            loss,
            telemetry.resultant_magnitude,
            telemetry.normalized_coherence,
            telemetry.effective_concentration,
            telemetry.logit_rms,
            telemetry.entropy,
            telemetry.logit_scale,
        )


class PrimePhaseObjectiveMeasurement(NamedTuple):
    loss: Tensor
    resultant_magnitude: Tensor
    normalized_coherence: Tensor
    effective_concentration: Tensor
    logit_rms: Tensor
    entropy: Tensor
    logit_scale: Tensor


class PinnedBatchSlot:
    """One reusable pinned logical batch with prebuilt phase facts."""

    def __init__(self, logical_batch_size: int, sequence_length: int) -> None:
        if logical_batch_size < 1 or sequence_length < 1:
            raise ValueError("batch and sequence lengths must be positive")
        token_shape = (logical_batch_size, sequence_length)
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
            raise ValueError("pipeline producer requires host corpus samples")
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
        self, start: int, stop: int, device: torch.device, phase_dtype: torch.dtype
    ) -> tuple[Tensor, Tensor, TokenInputFacts, LayerSequencePosition]:
        section = slice(start, stop)

        def copied(value: Tensor) -> Tensor:
            return value[section].to(device=device, non_blocking=True)

        def copied_phase(value: Tensor) -> Tensor:
            return value[section].to(
                device=device, dtype=phase_dtype, non_blocking=True
            )

        facts = TokenInputFacts(
            WordInSentencePhase(Phase(copied_phase(self.word_phase))),
            SentenceInParagraphPhase(Phase(copied_phase(self.sentence_phase))),
            ClassRunKindPhase(Phase(copied_phase(self.class_phase))),
        )
        context = LayerSequencePosition(
            ContextPositionPhase(Phase(copied_phase(self.context_phase)))
        )
        return copied(self.tokens), copied(self.targets), facts, context


def chunk_ranges(
    logical_batch_size: int, physical_cap: int
) -> tuple[tuple[int, int], ...]:
    """Partition a logical batch into deterministic physical microbatches."""
    if not 1 <= physical_cap <= logical_batch_size:
        raise ValueError("physical cap must lie inside the logical batch")
    return tuple(
        (start, min(start + physical_cap, logical_batch_size))
        for start in range(0, logical_batch_size, physical_cap)
    )
