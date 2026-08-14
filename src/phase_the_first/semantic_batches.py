"""Adapt sampled document positions into typed prime-model phase inputs.

Author: Carter Schonwald
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import cast

import numpy as np
import torch
from torch import Tensor

from .semantic_coordinates import (
    LayerSequencePosition,
    TokenInputFacts,
    class_run_kind_phase,
    context_position_phase,
    sentence_in_paragraph_phase,
    word_in_sentence_phase,
)
from .semantic_index import SemanticCoordinateIndex
from .semantic_structure import SemanticRunTable


@dataclass(frozen=True)
class PrimePhaseBatchInputs:
    """All non-target inputs required by one prime-model forward pass."""

    token_facts: TokenInputFacts
    context_position: LayerSequencePosition


class SemanticTokenFactAdapter:
    """Join sampled document offsets to a bounded cache of semantic runs."""

    def __init__(
        self,
        index: SemanticCoordinateIndex,
        cache_documents: int = 128,
    ) -> None:
        if cache_documents < 1:
            raise ValueError("semantic document cache capacity must be positive")
        self.index = index
        self.cache_documents = cache_documents
        self._documents: OrderedDict[int, SemanticRunTable] = OrderedDict()

    @property
    def cached_document_count(self) -> int:
        return len(self._documents)

    def _document(self, document_index: int) -> SemanticRunTable:
        cached = self._documents.get(document_index)
        if cached is not None:
            self._documents.move_to_end(document_index)
            return cached
        loaded = self.index.document(document_index)
        self._documents[document_index] = loaded
        if len(self._documents) > self.cache_documents:
            self._documents.popitem(last=False)
        return loaded

    @staticmethod
    def _require_integer(value: Tensor, name: str) -> None:
        if value.dtype == torch.bool or value.is_floating_point() or value.is_complex():
            raise TypeError(f"{name} must use a non-boolean integer dtype")

    def build(
        self,
        tokens: Tensor,
        document_position: Tensor,
        document: Tensor,
    ) -> PrimePhaseBatchInputs:
        """Build hierarchy, class, and exact window-position phase inputs."""
        self._require_integer(tokens, "byte tokens")
        self._require_integer(document_position, "document positions")
        self._require_integer(document, "document indices")
        if tokens.ndim != 2:
            raise ValueError("semantic batch adapter requires [batch, sequence] tokens")
        if document_position.shape != tokens.shape:
            raise ValueError("document positions must align with byte tokens")
        if document.shape != tokens.shape[:1]:
            raise ValueError("one document index is required per batch lane")

        batch_size, sequence_length = tokens.shape
        positions_host = document_position.detach().to(device="cpu", dtype=torch.int64)
        documents_host = document.detach().to(device="cpu", dtype=torch.int64)
        positions_numpy = positions_host.numpy()
        word_index = np.empty((batch_size, sequence_length), dtype=np.int64)
        words_in_sentence = np.empty_like(word_index)
        sentence_index = np.empty_like(word_index)
        sentences_in_paragraph = np.empty_like(word_index)
        run_kind = np.empty_like(word_index)
        available = np.empty((batch_size, sequence_length), dtype=np.bool_)

        document_indices = cast(list[int], documents_host.tolist())
        for lane, raw_document_index in enumerate(document_indices):
            runs = self._document(raw_document_index)
            coordinates = runs.coordinates_at(positions_numpy[lane])
            word_index[lane] = coordinates.word_index
            words_in_sentence[lane] = coordinates.words_in_sentence
            sentence_index[lane] = coordinates.sentence_index
            sentences_in_paragraph[lane] = coordinates.sentences_in_paragraph
            run_kind[lane] = coordinates.run_kind
            available[lane] = coordinates.available

        device = tokens.device

        def on_device(values: np.ndarray) -> Tensor:
            return torch.from_numpy(values).to(device=device)

        availability = on_device(available)
        token_facts = TokenInputFacts(
            word_in_sentence_phase(
                on_device(word_index), on_device(words_in_sentence), availability
            ),
            sentence_in_paragraph_phase(
                on_device(sentence_index),
                on_device(sentences_in_paragraph),
                availability,
            ),
            class_run_kind_phase(on_device(run_kind), availability),
        )
        window_positions = torch.arange(
            sequence_length, device=device, dtype=torch.int64
        ).expand(batch_size, -1)
        return PrimePhaseBatchInputs(
            token_facts,
            LayerSequencePosition(context_position_phase(window_positions)),
        )
