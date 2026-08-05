# pyright: strict

"""Hashed prose corpus bindings and replayable score-once sampling.

Author: Carter Schonwald
Provenance: extracted without behavioral changes from ``hierarchical/suite.py``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

# Establish deterministic CUDA policy before importing Torch.
# isort: off
from .bootstrap import establish_deterministic_cuda_environment

_ = establish_deterministic_cuda_environment()
# isort: on

import torch
from torch import Tensor

from .coordinates import (
    PROSE_SEQUENCE_RELATION_MODULI,
    SequenceArrival,
    SourceProvenance,
    hierarchical_innovation_masks,
    prose_context_flags,
    source_provenance_from_flags,
)

COORDINATE_CONTRACT_VERSION = 2
COORDINATE_CONTRACT_PATH = (
    "notes/coordinate_state_contract_v2_20260804T2011NYC_acb7a573dbcc.md"
)
COORDINATE_CONTRACT_SHA3_256 = (
    "acb7a573dbcc71956d7eec1b5d4c4c458057ff44588993c95a65254f1ded9107"
)
PROVENANCE_PARSER_VERSION = 1


class _CorpusCoordinateConfig(Protocol):
    """Minimum model configuration needed to derive legacy corpus coordinates."""

    @property
    def moduli(self) -> tuple[int, ...]: ...


@dataclass(frozen=True)
class ProseDocument:
    document_id: str
    tokens: Tensor
    coords: Tensor
    flags: Tensor
    provenance: SourceProvenance


@dataclass(frozen=True, slots=True)
class FileBinding:
    path: str
    sha3_256: str

    def payload(self) -> dict[str, str]:
        return {"path": self.path, "sha3_256": self.sha3_256}


def verified_coordinate_contract_payload() -> dict[str, object]:
    project_root = Path(__file__).resolve().parents[3]
    contract_path = project_root / COORDINATE_CONTRACT_PATH
    actual_sha3_256 = hashlib.sha3_256(contract_path.read_bytes()).hexdigest()
    if actual_sha3_256 != COORDINATE_CONTRACT_SHA3_256:
        raise ValueError(
            "coordinate contract hash mismatch: "
            f"{actual_sha3_256} != {COORDINATE_CONTRACT_SHA3_256}"
        )
    return {
        "version": COORDINATE_CONTRACT_VERSION,
        "path": COORDINATE_CONTRACT_PATH,
        "sha3_256": actual_sha3_256,
    }


@dataclass(frozen=True, slots=True)
class SplitDocumentIds:
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]

    def payload(self) -> dict[str, tuple[str, ...]]:
        return {
            "train": self.train,
            "validation": self.validation,
            "test": self.test,
        }


@dataclass(frozen=True, slots=True)
class ProseCorpus:
    train: tuple[ProseDocument, ...]
    validation: tuple[ProseDocument, ...]
    test: tuple[ProseDocument, ...] | None
    corpus_binding: FileBinding
    ledger_binding: FileBinding
    split_document_ids: SplitDocumentIds


@dataclass(frozen=True, slots=True)
class ProvenanceInnovationAudit:
    horizon: int
    comparisons: int
    paragraph_innovations: int
    line_path_innovations: int
    byte_path_innovations: int

    def payload(self) -> dict[str, int | float]:
        denominator = float(self.comparisons)
        return {
            "horizon": self.horizon,
            "comparisons": self.comparisons,
            "paragraph_innovations": self.paragraph_innovations,
            "line_path_innovations": self.line_path_innovations,
            "byte_path_innovations": self.byte_path_innovations,
            "paragraph_innovation_rate": self.paragraph_innovations / denominator,
            "line_path_innovation_rate": self.line_path_innovations / denominator,
            "byte_path_innovation_rate": self.byte_path_innovations / denominator,
        }


def audit_provenance_innovation(
    documents: Sequence[ProseDocument], horizon: int
) -> ProvenanceInnovationAudit:
    if horizon <= 0:
        raise ValueError("innovation horizon must be positive")
    comparisons = 0
    paragraph_innovations = 0
    line_path_innovations = 0
    byte_path_innovations = 0
    for document in documents:
        if document.tokens.numel() <= horizon:
            continue
        source = SourceProvenance(document.provenance.values[:-horizon])
        target = SourceProvenance(document.provenance.values[horizon:])
        paragraph_mask, line_mask, byte_mask = hierarchical_innovation_masks(
            source, target, horizon
        )
        comparisons += source.paragraph.numel()
        paragraph_innovations += int(paragraph_mask.sum())
        line_path_innovations += int(line_mask.sum())
        byte_path_innovations += int(byte_mask.sum())
    if comparisons == 0:
        raise ValueError("no documents support the requested innovation horizon")
    return ProvenanceInnovationAudit(
        horizon,
        comparisons,
        paragraph_innovations,
        line_path_innovations,
        byte_path_innovations,
    )


@dataclass
class ProseBatch:
    tokens: Tensor
    targets: Tensor
    coords: Tensor
    flags: Tensor
    score_mask: Tensor
    source_provenance: SourceProvenance | None = None
    forecast_target_provenance: SourceProvenance | None = None
    sequence_arrival: SequenceArrival | None = None


def prose_batch_score_mask(batch: ProseBatch) -> Tensor:
    mask = batch.score_mask
    if mask.shape != batch.targets.shape or mask.dtype != torch.bool:
        raise ValueError("prose score mask must be boolean and target-shaped")
    if not bool(mask.any()):
        raise ValueError("prose score mask must select at least one token")
    return mask


def load_prose_documents(
    corpus_path: Path,
    ledger_path: Path,
    config: _CorpusCoordinateConfig,
    *,
    include_test: bool,
) -> ProseCorpus:
    """Load independently hashed body spans; never train on source delimiters."""
    corpus = corpus_path.read_bytes()
    ledger = ledger_path.read_bytes()
    records = [json.loads(line) for line in ledger.decode("utf-8").splitlines()]
    train_documents: list[ProseDocument] = []
    validation_documents: list[ProseDocument] = []
    test_documents: list[ProseDocument] = []
    split_ids: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    seen_document_ids: set[str] = set()
    for record in records:
        document_id = str(record["document_id"])
        split = str(record["corpus_split"])
        if split not in split_ids:
            raise ValueError(f"unknown corpus split {split!r}")
        if document_id in seen_document_ids:
            raise ValueError(f"duplicate document id {document_id}")
        seen_document_ids.add(document_id)
        split_ids[split].append(document_id)
        body = corpus[record["body_start"] : record["body_end"]]
        actual = hashlib.sha256(body).hexdigest()
        # V2 ledgers distinguish the downloaded payload from the normalized
        # bytes written into the corpus. V1 used one hash for both roles.
        expected = str(record.get("written_sha256", record["payload_sha256"]))
        if actual != expected:
            raise RuntimeError(
                f"written body mismatch for {document_id}: {actual} != {expected}"
            )
        if split == "test" and not include_test:
            continue
        tokens = torch.frombuffer(bytearray(body), dtype=torch.uint8).long()
        flags = prose_context_flags(tokens)
        provenance = source_provenance_from_flags(flags)
        newline = tokens.eq(10)
        previous_newline = torch.cat((torch.zeros(1, dtype=torch.bool), newline[:-1]))
        paragraph = (newline & previous_newline).long().cumsum(dim=0)
        line = newline.long().cumsum(dim=0)
        position = torch.arange(tokens.numel(), dtype=torch.long)
        document_coordinate = int(document_id[:16], 16)
        coords = torch.stack(
            (
                torch.full_like(position, document_coordinate % config.moduli[0]),
                paragraph.remainder(config.moduli[1]),
                line.remainder(config.moduli[2]),
                position.remainder(config.moduli[3]),
            ),
            dim=-1,
        ).to(torch.int32)
        document = ProseDocument(document_id, tokens, coords, flags, provenance)
        if split == "train":
            train_documents.append(document)
        elif split == "val":
            validation_documents.append(document)
        else:
            test_documents.append(document)
    if not train_documents or not validation_documents or not split_ids["test"]:
        raise RuntimeError(
            "corpus requires nonempty train/val/test document splits: "
            f"{ {key: len(value) for key, value in split_ids.items()} }"
        )
    if include_test and not test_documents:
        raise RuntimeError("confirmation requested but no test documents were loaded")
    return ProseCorpus(
        train=tuple(train_documents),
        validation=tuple(validation_documents),
        test=tuple(test_documents) if include_test else None,
        corpus_binding=FileBinding(
            str(corpus_path), hashlib.sha3_256(corpus).hexdigest()
        ),
        ledger_binding=FileBinding(
            str(ledger_path), hashlib.sha3_256(ledger).hexdigest()
        ),
        split_document_ids=SplitDocumentIds(
            train=tuple(split_ids["train"]),
            validation=tuple(split_ids["val"]),
            test=tuple(split_ids["test"]),
        ),
    )


@dataclass(frozen=True, slots=True, order=True)
class ProseWindowRef:
    """One causal input row and the unique local positions it contributes."""

    document_index: int
    input_start: int
    score_start: int
    score_length: int


def prose_window_schedule_sha3_256(
    documents: Sequence[ProseDocument],
    refs: Sequence[ProseWindowRef],
    seq_len: int,
    forecast_horizon: int,
) -> str:
    digest = hashlib.sha3_256(b"phase-prose-window-schedule/v1\0")
    digest.update(seq_len.to_bytes(8, "little"))
    digest.update(forecast_horizon.to_bytes(8, "little"))
    for document_index, document in enumerate(documents):
        document_id = document.document_id.encode("utf-8")
        digest.update(document_index.to_bytes(8, "little"))
        digest.update(document.tokens.numel().to_bytes(8, "little"))
        digest.update(len(document_id).to_bytes(8, "little"))
        digest.update(document_id)
    digest.update(b"\0refs\0")
    for ref in refs:
        document_id = documents[ref.document_index].document_id.encode("utf-8")
        digest.update(ref.document_index.to_bytes(8, "little"))
        digest.update(len(document_id).to_bytes(8, "little"))
        digest.update(document_id)
        for value in (ref.input_start, ref.score_start, ref.score_length):
            digest.update(value.to_bytes(8, "little"))
    return digest.hexdigest()


def derive_bounded_schedule_value(seed: int, domain: str, bound: int) -> int:
    if seed < 0 or seed >= 1 << 63:
        raise ValueError("schedule seed must be a nonnegative 63-bit integer")
    if bound <= 0:
        raise ValueError("schedule bound must be positive")
    digest = hashlib.sha3_256(
        b"phase-prose-schedule-derivation/v1\0"
        + seed.to_bytes(8, "little")
        + b"\0"
        + domain.encode("utf-8")
    ).digest()
    return int.from_bytes(digest, "little") % bound


@dataclass(frozen=True, slots=True)
class ProseWindowLayout:
    """Materialize score-once causal rows without crossing documents."""

    documents: tuple[ProseDocument, ...]
    seq_len: int
    forecast_horizon: int
    device: torch.device

    def __init__(
        self,
        documents: Sequence[ProseDocument],
        seq_len: int,
        forecast_horizon: int,
        device: torch.device,
    ) -> None:
        if seq_len <= 0:
            raise ValueError("sequence length must be positive")
        if forecast_horizon <= 0:
            raise ValueError("forecast horizon must be positive")
        materialized_documents = tuple(documents)
        if not materialized_documents:
            raise ValueError("prose layout requires at least one document")
        lookahead = max(1, forecast_horizon)
        too_short = tuple(
            document.document_id
            for document in materialized_documents
            if document.tokens.numel() < seq_len + lookahead
        )
        if too_short:
            raise ValueError(
                "documents shorter than sequence plus lookahead: "
                + ", ".join(too_short)
            )
        object.__setattr__(self, "documents", materialized_documents)
        object.__setattr__(self, "seq_len", seq_len)
        object.__setattr__(self, "forecast_horizon", forecast_horizon)
        object.__setattr__(self, "device", device)

    @property
    def lookahead(self) -> int:
        return max(1, self.forecast_horizon)

    def valid_source_positions(self, document: ProseDocument) -> int:
        return document.tokens.numel() - self.lookahead

    def window_refs(
        self, boundary_offsets: Sequence[int]
    ) -> tuple[ProseWindowRef, ...]:
        offsets = tuple(boundary_offsets)
        if len(offsets) != len(self.documents):
            raise ValueError("one boundary offset is required per document")
        refs: list[ProseWindowRef] = []
        for document_index, (document, offset) in enumerate(
            zip(self.documents, offsets, strict=True)
        ):
            if offset < 0 or offset >= self.seq_len:
                raise ValueError(
                    f"boundary offset {offset} is outside [0, {self.seq_len})"
                )
            valid_positions = self.valid_source_positions(document)
            score_cursor = 0
            if offset:
                refs.append(ProseWindowRef(document_index, 0, 0, offset))
                score_cursor = offset
            while score_cursor + self.seq_len <= valid_positions:
                refs.append(
                    ProseWindowRef(
                        document_index,
                        score_cursor,
                        0,
                        self.seq_len,
                    )
                )
                score_cursor += self.seq_len
            if score_cursor < valid_positions:
                input_start = valid_positions - self.seq_len
                refs.append(
                    ProseWindowRef(
                        document_index,
                        input_start,
                        score_cursor - input_start,
                        valid_positions - score_cursor,
                    )
                )
        if sum(ref.score_length for ref in refs) != sum(
            self.valid_source_positions(document) for document in self.documents
        ):
            raise AssertionError(
                "packed schedule did not cover each source position once"
            )
        return tuple(refs)

    def materialize(self, refs: Sequence[ProseWindowRef]) -> ProseBatch:
        materialized_refs = tuple(refs)
        if not materialized_refs:
            raise ValueError("cannot materialize an empty prose batch")
        tokens: list[Tensor] = []
        targets: list[Tensor] = []
        coords: list[Tensor] = []
        flags: list[Tensor] = []
        source_provenance: list[Tensor] = []
        target_provenance: list[Tensor] = []
        score_masks: list[Tensor] = []
        for ref in materialized_refs:
            if ref.document_index < 0 or ref.document_index >= len(self.documents):
                raise ValueError("window reference has an invalid document index")
            document = self.documents[ref.document_index]
            start = ref.input_start
            if (
                start < 0
                or start + self.seq_len + self.lookahead > document.tokens.numel()
            ):
                raise ValueError("window reference exceeds its document")
            if (
                ref.score_start < 0
                or ref.score_length <= 0
                or ref.score_start + ref.score_length > self.seq_len
            ):
                raise ValueError("window reference has an invalid score interval")
            window = document.tokens[start : start + self.seq_len + 1]
            tokens.append(window[:-1])
            targets.append(window[1:])
            coords.append(document.coords[start : start + self.seq_len])
            flags.append(document.flags[start : start + self.seq_len])
            source_provenance.append(
                document.provenance.values[start : start + self.seq_len]
            )
            target_start = start + self.forecast_horizon
            target_provenance.append(
                document.provenance.values[target_start : target_start + self.seq_len]
            )
            score_mask = torch.zeros(self.seq_len, dtype=torch.bool)
            score_mask[ref.score_start : ref.score_start + ref.score_length] = True
            score_masks.append(score_mask)
        device_tokens = torch.stack(tokens).to(self.device, non_blocking=True)
        batch_size = len(materialized_refs)
        ordinal = torch.arange(self.seq_len, device=self.device).expand(batch_size, -1)
        relation_moduli = torch.tensor(
            PROSE_SEQUENCE_RELATION_MODULI, device=self.device
        )
        relation_coordinates = ordinal[..., None].remainder(relation_moduli)
        return ProseBatch(
            tokens=device_tokens,
            targets=torch.stack(targets).to(self.device, non_blocking=True),
            coords=torch.stack(coords).long().to(self.device, non_blocking=True),
            flags=torch.stack(flags).long().to(self.device, non_blocking=True),
            score_mask=torch.stack(score_masks).to(self.device, non_blocking=True),
            source_provenance=SourceProvenance(
                torch.stack(source_provenance).long().to(self.device, non_blocking=True)
            ),
            forecast_target_provenance=SourceProvenance(
                torch.stack(target_provenance).long().to(self.device, non_blocking=True)
            ),
            sequence_arrival=SequenceArrival(ordinal, relation_coordinates),
        )


@dataclass(frozen=True, slots=True)
class ProseEpochManifest:
    epoch: int
    boundary_offsets: tuple[int, ...]
    document_window_counts: tuple[int, ...]
    window_count: int
    scored_tokens: int
    schedule_sha3_256: str

    def payload(self, documents: Sequence[ProseDocument]) -> dict[str, object]:
        return {
            "epoch": self.epoch,
            "boundary_offsets": {
                document.document_id: offset
                for document, offset in zip(
                    documents, self.boundary_offsets, strict=True
                )
            },
            "document_window_counts": {
                document.document_id: count
                for document, count in zip(
                    documents, self.document_window_counts, strict=True
                )
            },
            "window_count": self.window_count,
            "scored_tokens": self.scored_tokens,
            "schedule_sha3_256": self.schedule_sha3_256,
        }


@dataclass(frozen=True, slots=True)
class ProseSamplerState:
    epoch: int
    cursor: int
    schedule_sha3_256: str

    def payload(self) -> dict[str, int | str]:
        return {
            "epoch": self.epoch,
            "cursor": self.cursor,
            "schedule_sha3_256": self.schedule_sha3_256,
        }


class EpochPermutationProseSampler:
    """Keyed epoch permutations with an explicit, replayable cursor."""

    layout: ProseWindowLayout
    order_seed: int
    boundary_offset_seed: int
    _epoch: int
    _cursor: int
    _window_refs: tuple[ProseWindowRef, ...]

    def __init__(
        self,
        layout: ProseWindowLayout,
        order_seed: int,
        boundary_offset_seed: int,
    ) -> None:
        for name, seed in (
            ("order", order_seed),
            ("boundary-offset", boundary_offset_seed),
        ):
            if seed < 0 or seed >= 1 << 63:
                raise ValueError(f"{name} seed must be a nonnegative 63-bit integer")
        self.layout = layout
        self.order_seed = order_seed
        self.boundary_offset_seed = boundary_offset_seed
        self._epoch = 0
        self._cursor = 0
        self._window_refs = self.epoch_window_refs(0)

    def boundary_offsets(self, epoch: int) -> tuple[int, ...]:
        if epoch < 0:
            raise ValueError("epoch must be nonnegative")
        return tuple(
            derive_bounded_schedule_value(
                self.boundary_offset_seed,
                f"epoch/{epoch}/document/{document.document_id}",
                self.layout.seq_len,
            )
            for document in self.layout.documents
        )

    def epoch_window_refs(self, epoch: int) -> tuple[ProseWindowRef, ...]:
        refs = self.layout.window_refs(self.boundary_offsets(epoch))

        def rank(ref: ProseWindowRef) -> tuple[bytes, ProseWindowRef]:
            document_id = self.layout.documents[ref.document_index].document_id
            digest = hashlib.sha3_256(
                b"phase-prose-epoch-order/v1\0"
                + self.order_seed.to_bytes(8, "little")
                + b"\0"
                + str(epoch).encode("ascii")
                + b"\0"
                + ref.document_index.to_bytes(8, "little")
                + document_id.encode("utf-8")
                + b"\0"
                + ref.input_start.to_bytes(8, "little")
                + ref.score_start.to_bytes(8, "little")
                + ref.score_length.to_bytes(8, "little")
            ).digest()
            return digest, ref

        return tuple(sorted(refs, key=rank))

    def epoch_manifest(self, epoch: int) -> ProseEpochManifest:
        offsets = self.boundary_offsets(epoch)
        refs = self.epoch_window_refs(epoch)
        document_window_counts = tuple(
            sum(ref.document_index == index for ref in refs)
            for index in range(len(self.layout.documents))
        )
        return ProseEpochManifest(
            epoch,
            offsets,
            document_window_counts,
            len(refs),
            sum(ref.score_length for ref in refs),
            prose_window_schedule_sha3_256(
                self.layout.documents,
                refs,
                self.layout.seq_len,
                self.layout.forecast_horizon,
            ),
        )

    def state(self) -> ProseSamplerState:
        return ProseSamplerState(
            self._epoch,
            self._cursor,
            self.epoch_manifest(self._epoch).schedule_sha3_256,
        )

    def restore(self, state: ProseSamplerState) -> None:
        if state.epoch < 0:
            raise ValueError("sampler epoch must be nonnegative")
        refs = self.epoch_window_refs(state.epoch)
        if state.cursor < 0 or state.cursor > len(refs):
            raise ValueError("sampler cursor is outside its epoch")
        expected_hash = self.epoch_manifest(state.epoch).schedule_sha3_256
        if state.schedule_sha3_256 != expected_hash:
            raise ValueError("sampler state belongs to a different epoch schedule")
        self._epoch = state.epoch
        self._cursor = state.cursor
        self._window_refs = refs

    def batch(self, batch_size: int) -> ProseBatch:
        if batch_size <= 0:
            raise ValueError("batch size must be positive")
        refs: list[ProseWindowRef] = []
        while len(refs) < batch_size:
            if self._cursor == len(self._window_refs):
                self._epoch += 1
                self._cursor = 0
                self._window_refs = self.epoch_window_refs(self._epoch)
            take = min(batch_size - len(refs), len(self._window_refs) - self._cursor)
            end = self._cursor + take
            refs.extend(self._window_refs[self._cursor : end])
            self._cursor = end
        return self.layout.materialize(refs)

    def payload(self) -> dict[str, object]:
        return {
            "kind": "score_once_epoch_permutation",
            "version": 1,
            "ordering": "sha3_256_key_rank",
            "boundary_phase": "per_epoch_per_document",
            "epoch_boundary_batch": "may_straddle_full_batch_no_drop",
            "state": self.state().payload(),
            "current_epoch": self.epoch_manifest(self._epoch).payload(
                self.layout.documents
            ),
            "encountered_epochs": tuple(
                self.epoch_manifest(epoch).payload(self.layout.documents)
                for epoch in range(self._epoch + 1)
            ),
        }


@dataclass(frozen=True, slots=True)
class FixedProsePanel:
    """Seedless canonical score-once evaluation schedule, streamed by batch."""

    layout: ProseWindowLayout
    batch_size: int
    window_refs: tuple[ProseWindowRef, ...]

    @classmethod
    def create(cls, layout: ProseWindowLayout, batch_size: int) -> FixedProsePanel:
        if batch_size <= 0:
            raise ValueError("evaluation batch size must be positive")
        refs = layout.window_refs((0,) * len(layout.documents))
        return cls(layout, batch_size, refs)

    @property
    def window_count(self) -> int:
        return len(self.window_refs)

    @property
    def scored_tokens(self) -> int:
        return sum(ref.score_length for ref in self.window_refs)

    @property
    def batch_count(self) -> int:
        return math.ceil(self.window_count / self.batch_size)

    @property
    def final_batch_size(self) -> int:
        return (self.window_count - 1) % self.batch_size + 1

    def __iter__(self) -> Iterator[ProseBatch]:
        for start in range(0, self.window_count, self.batch_size):
            yield self.layout.materialize(
                self.window_refs[start : start + self.batch_size]
            )

    def payload(self) -> dict[str, object]:
        document_window_counts = tuple(
            sum(ref.document_index == index for ref in self.window_refs)
            for index in range(len(self.layout.documents))
        )
        return {
            "kind": "fixed_score_once_packed",
            "version": 1,
            "boundary_offsets": {
                document.document_id: 0 for document in self.layout.documents
            },
            "document_window_counts": {
                document.document_id: count
                for document, count in zip(
                    self.layout.documents, document_window_counts, strict=True
                )
            },
            "sequence_length": self.layout.seq_len,
            "forecast_horizon": self.layout.forecast_horizon,
            "window_count": self.window_count,
            "scored_tokens": self.scored_tokens,
            "batch_count": self.batch_count,
            "batch_size": self.batch_size,
            "final_batch_size": self.final_batch_size,
            "tail_policy": "overlap_as_unscored_causal_context",
            "schedule_sha3_256": prose_window_schedule_sha3_256(
                self.layout.documents,
                self.window_refs,
                self.layout.seq_len,
                self.layout.forecast_horizon,
            ),
        }
