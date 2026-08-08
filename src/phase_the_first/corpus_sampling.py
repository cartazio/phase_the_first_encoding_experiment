"""Packed byte corpora and provenance-preserving random segment sampling.

Author: Carter Schonwald
"""

from __future__ import annotations

import hashlib
import json
import mmap
import re
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, cast

import torch
from torch import Tensor


class Segment(NamedTuple):
    start: int
    end: int
    document_index: int
    document_offset: int


@dataclass(frozen=True)
class PackedByteCorpus:
    values: Tensor
    sha3_256: str
    sha3_256_source: str
    mapping: mmap.mmap | None = None


class ExposureBudget(NamedTuple):
    document_count: int
    segment_count: int
    segment_bytes: int
    sampleable_targets_per_pass: int


def exposure_budget(segments: list[Segment], sequence_length: int) -> ExposureBudget:
    """Describe one expected pass through the sampler's available target windows."""
    if sequence_length < 1:
        raise ValueError("sequence length must be positive")
    lengths = [segment.end - segment.start for segment in segments]
    if not lengths:
        raise ValueError("exposure accounting requires at least one segment")
    return ExposureBudget(
        document_count=len({segment.document_index for segment in segments}),
        segment_count=len(segments),
        segment_bytes=sum(lengths),
        sampleable_targets_per_pass=sum(
            max(0, (length - 1) // sequence_length) * sequence_length
            for length in lengths
        ),
    )


def pack_corpus(corpus: bytes, device: torch.device) -> PackedByteCorpus:
    values = torch.frombuffer(bytearray(corpus), dtype=torch.uint8).to(device)
    return PackedByteCorpus(
        values,
        hashlib.sha3_256(corpus).hexdigest(),
        "computed_from_bytes",
    )


def _manifest_corpus_digest(corpus_path: Path) -> tuple[str, str] | None:
    """Return an assembler-bound digest when the adjacent manifest matches."""
    manifest_path = corpus_path.with_name(f"{corpus_path.stem}_manifest.json")
    if not manifest_path.is_file():
        return None
    manifest_bytes = manifest_path.read_bytes()
    parsed: object = json.loads(manifest_bytes)
    if not isinstance(parsed, dict):
        return None
    manifest = cast(dict[str, object], parsed)
    digest_value = manifest.get("corpus_sha3_256")
    if (
        manifest.get("corpus_file") != corpus_path.name
        or manifest.get("bytes") != corpus_path.stat().st_size
        or not isinstance(digest_value, str)
        or re.fullmatch(r"[0-9a-f]{64}", digest_value) is None
    ):
        return None
    manifest_digest = hashlib.sha3_256(manifest_bytes).hexdigest()
    return digest_value, f"manifest:{manifest_path.name}:sha3_256:{manifest_digest}"


def map_corpus(
    corpus_path: Path, device: torch.device, *, force_host: bool = False
) -> PackedByteCorpus:
    """Map a corpus once; optionally retain it on host regardless of its size."""
    with corpus_path.open("rb") as stream:
        mapping = mmap.mmap(stream.fileno(), length=0, access=mmap.ACCESS_COPY)
    values = torch.frombuffer(mapping, dtype=torch.uint8)
    manifest_digest = _manifest_corpus_digest(corpus_path)
    if manifest_digest is None:
        digest = hashlib.sha3_256(mapping).hexdigest()
        digest_source = "computed_from_mmap"
    else:
        digest, digest_source = manifest_digest
    if not force_host:
        maximum_device_bytes = (
            cast(int, torch.cuda.get_device_properties(device).total_memory) // 4
        )
        if values.numel() <= maximum_device_bytes:
            device_values = values.to(device)
            del values
            mapping.close()
            return PackedByteCorpus(device_values, digest, digest_source)
    return PackedByteCorpus(values, digest, digest_source, mapping)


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
        sampling_device = packed.values.device
        lengths = [segment.end - segment.start for segment in segments]
        minimum = min(lengths)
        if minimum <= sequence_length:
            raise ValueError(f"shortest {label} segment has only {minimum} bytes")
        self.corpus = packed.values
        self.segment_start = torch.tensor(
            [segment.start for segment in segments], device=sampling_device
        )
        self.lengths = torch.tensor(lengths, device=sampling_device)
        self.global_document = torch.tensor(
            [segment.document_index for segment in segments], device=sampling_device
        )
        self.document_offset = torch.tensor(
            [segment.document_offset for segment in segments], device=sampling_device
        )
        available = self.lengths - sequence_length - 1
        self.segment_probability = available / available.sum()
        self.sequence_length = sequence_length
        self.device = device
        self.sampling_device = sampling_device
        self.seed = seed
        self.generator = torch.Generator(device=sampling_device).manual_seed(seed)

    def _for_model(self, value: Tensor) -> Tensor:
        return value if value.device == self.device else value.to(self.device)

    def sample_source(self, batch_size: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Sample on the corpus device without transferring to the model device."""
        segment = torch.multinomial(
            self.segment_probability,
            batch_size,
            replacement=True,
            generator=self.generator,
        )
        available = self.lengths[segment] - self.sequence_length - 1
        unit = torch.rand(
            batch_size, generator=self.generator, device=self.sampling_device
        )
        start = torch.floor(unit * available).to(torch.long)
        offsets = torch.arange(self.sequence_length + 1, device=self.sampling_device)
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

    def sample(self, batch_size: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        tokens, targets, document_position, document = self.sample_source(batch_size)
        return (
            self._for_model(tokens),
            self._for_model(targets),
            self._for_model(document_position),
            self._for_model(document),
        )

    def state_dict(self) -> dict[str, Tensor]:
        return {"generator": self.generator.get_state()}

    def load_state_dict(self, state: dict[str, Tensor]) -> None:
        self.generator.set_state(state["generator"])

    def reset(self) -> None:
        self.generator.manual_seed(self.seed)


class DocumentRunSampler(DocumentSampler):
    """Independent batch lanes taking consecutive windows through shuffled books."""

    def __init__(
        self,
        corpus: bytes | PackedByteCorpus,
        segments: list[Segment],
        label: str,
        sequence_length: int,
        device: torch.device,
        seed: int,
    ) -> None:
        super().__init__(corpus, segments, label, sequence_length, device, seed)
        self.permutation = torch.randperm(
            len(segments), generator=self.generator, device=self.sampling_device
        )
        self.permutation_cursor = 0
        self.epoch = 0
        self.lane_segment: Tensor | None = None
        self.lane_position: Tensor | None = None

    def _next_segments(self, count: int) -> Tensor:
        selected: list[Tensor] = []
        remaining = count
        while remaining:
            available = self.permutation.numel() - self.permutation_cursor
            take = min(remaining, available)
            selected.append(
                self.permutation[
                    self.permutation_cursor : self.permutation_cursor + take
                ]
            )
            self.permutation_cursor += take
            remaining -= take
            if self.permutation_cursor == self.permutation.numel():
                self.permutation = torch.randperm(
                    self.permutation.numel(),
                    generator=self.generator,
                    device=self.sampling_device,
                )
                self.permutation_cursor = 0
                self.epoch += 1
        return torch.cat(selected)

    def sample_source(self, batch_size: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Sample one run-aligned batch without a model-device transfer."""
        if self.lane_segment is None or self.lane_position is None:
            self.lane_segment = self._next_segments(batch_size)
            self.lane_position = torch.zeros(
                batch_size, dtype=torch.long, device=self.sampling_device
            )
        elif self.lane_segment.numel() != batch_size:
            raise ValueError(
                "document-run batch size cannot change after initialization"
            )

        exhausted = (
            self.lane_position + self.sequence_length >= self.lengths[self.lane_segment]
        )
        replacement_count = int(exhausted.sum())
        if replacement_count:
            self.lane_segment[exhausted] = self._next_segments(replacement_count)
            self.lane_position[exhausted] = 0

        offsets = torch.arange(self.sequence_length + 1, device=self.sampling_device)
        segment_position = self.lane_position[:, None] + offsets[None, :]
        corpus_position = self.segment_start[self.lane_segment, None] + segment_position
        tokens = self.corpus[corpus_position].to(torch.long)
        document_position = (
            self.document_offset[self.lane_segment, None] + segment_position
        )
        document = self.global_document[self.lane_segment].clone()
        self.lane_position += self.sequence_length
        return (
            tokens[:, :-1],
            tokens[:, 1:],
            document_position[:, :-1],
            document,
        )

    def sample(self, batch_size: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        tokens, targets, document_position, document = self.sample_source(batch_size)
        return (
            self._for_model(tokens),
            self._for_model(targets),
            self._for_model(document_position),
            self._for_model(document),
        )

    def state_dict(self) -> dict[str, Tensor]:
        state = super().state_dict()
        state.update(
            {
                "permutation": self.permutation.clone(),
                "permutation_cursor": torch.tensor(self.permutation_cursor),
                "epoch": torch.tensor(self.epoch),
                "lane_segment": (
                    torch.empty(0, dtype=torch.long, device=self.sampling_device)
                    if self.lane_segment is None
                    else self.lane_segment.clone()
                ),
                "lane_position": (
                    torch.empty(0, dtype=torch.long, device=self.sampling_device)
                    if self.lane_position is None
                    else self.lane_position.clone()
                ),
            }
        )
        return state

    def load_state_dict(self, state: dict[str, Tensor]) -> None:
        super().load_state_dict(state)
        self.permutation = state["permutation"].to(self.sampling_device)
        self.permutation_cursor = int(state["permutation_cursor"])
        self.epoch = int(state["epoch"])
        lane_segment = state["lane_segment"].to(self.sampling_device)
        lane_position = state["lane_position"].to(self.sampling_device)
        self.lane_segment = lane_segment if lane_segment.numel() else None
        self.lane_position = lane_position if lane_position.numel() else None

    def reset(self) -> None:
        super().reset()
        self.permutation = torch.randperm(
            self.permutation.numel(),
            generator=self.generator,
            device=self.sampling_device,
        )
        self.permutation_cursor = 0
        self.epoch = 0
        self.lane_segment = None
        self.lane_position = None
