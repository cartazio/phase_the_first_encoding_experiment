"""Packed byte corpora and provenance-preserving random segment sampling.

Author: Carter Schonwald
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor


class Segment(NamedTuple):
    start: int
    end: int
    document_index: int
    document_offset: int


class PackedByteCorpus(NamedTuple):
    values: Tensor


def pack_corpus(corpus: bytes, device: torch.device) -> PackedByteCorpus:
    values = torch.frombuffer(bytearray(corpus), dtype=torch.uint8).to(device)
    return PackedByteCorpus(values)


class DocumentSampler:
    """Vectorized source-aware sampling from one shared packed corpus."""

    def __init__(
        self,
        corpus: bytes | PackedByteCorpus,
        segments: list[Segment],
        label: str,
        sequence_length: int,
        device: torch.device,
        seed: int,
    ) -> None:
        if not segments:
            raise ValueError(f"no segments for {label!r}")
        packed = pack_corpus(corpus, device) if isinstance(corpus, bytes) else corpus
        if packed.values.ndim != 1 or packed.values.dtype is not torch.uint8:
            raise ValueError("packed corpus must be a one-dimensional uint8 tensor")
        lengths = [segment.end - segment.start for segment in segments]
        minimum = min(lengths)
        if minimum <= sequence_length:
            raise ValueError(f"shortest {label} segment has only {minimum} bytes")
        self.corpus = packed.values
        self.segment_start = torch.tensor(
            [segment.start for segment in segments], device=device
        )
        self.lengths = torch.tensor(lengths, device=device)
        self.global_document = torch.tensor(
            [segment.document_index for segment in segments], device=device
        )
        self.document_offset = torch.tensor(
            [segment.document_offset for segment in segments], device=device
        )
        available = self.lengths - sequence_length - 1
        self.segment_probability = available / available.sum()
        self.sequence_length = sequence_length
        self.device = device
        self.seed = seed
        self.generator = torch.Generator(device=device).manual_seed(seed)

    def sample(self, batch_size: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        segment = torch.multinomial(
            self.segment_probability,
            batch_size,
            replacement=True,
            generator=self.generator,
        )
        available = self.lengths[segment] - self.sequence_length - 1
        unit = torch.rand(batch_size, generator=self.generator, device=self.device)
        start = torch.floor(unit * available).to(torch.long)
        offsets = torch.arange(self.sequence_length + 1, device=self.device)
        segment_position = start[:, None] + offsets[None, :]
        corpus_position = self.segment_start[segment, None] + segment_position
        tokens = self.corpus[corpus_position].to(torch.long)
        document_position = self.document_offset[segment, None] + segment_position
        return (
            tokens[:, :-1],
            tokens[:, 1:],
            document_position[:, :-1],
            self.global_document[segment],
        )
