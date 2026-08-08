"""Memory-mapped categorical token corpora with source-byte accounting.

Author: Carter Schonwald
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch
from torch import Tensor

from .corpus_sampling import Segment

TOKEN_CORPUS_SCHEMA = 1


def file_sha3_256(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class TokenCorpusFiles:
    """Resolved, content-addressed files comprising one token corpus."""

    compact_tokens: Path
    source_byte_lengths: Path
    active_source_token_ids: Path
    spans: Path
    pretrained_embeddings: Path


@dataclass(frozen=True)
class TokenCorpusMetadata:
    """The semantic identity of one compacted tokenizer alphabet."""

    manifest_path: Path
    tokenizer_repository: str
    tokenizer_revision: str
    source_corpus_sha3_256: str
    token_count: int
    active_vocabulary_size: int
    files: TokenCorpusFiles
    file_hashes: dict[str, str]


@dataclass(frozen=True)
class MappedTokenCorpus:
    """One compact token stream and parallel source-byte measure."""

    tokens: Tensor
    source_byte_lengths: Tensor
    active_source_token_ids: Tensor
    metadata: TokenCorpusMetadata


def _manifest_file(root: Path, manifest: dict[str, object], key: str) -> Path:
    value = manifest.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"manifest field {key!r} must be a nonempty path")
    path = (root / value).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _positive_int(manifest: dict[str, object], key: str) -> int:
    value = manifest.get(key)
    if not isinstance(value, int) or value < 1:
        raise ValueError(f"manifest field {key!r} must be a positive integer")
    return value


def read_token_corpus_metadata(manifest_path: Path) -> TokenCorpusMetadata:
    parsed: object = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise TypeError("token corpus manifest must be a JSON object")
    manifest = cast(dict[str, object], parsed)
    if manifest.get("schema") != TOKEN_CORPUS_SCHEMA:
        raise ValueError("unknown token corpus manifest schema")
    tokenizer_repository = manifest.get("tokenizer_repository")
    tokenizer_revision = manifest.get("tokenizer_revision")
    source_corpus_hash = manifest.get("source_corpus_sha3_256")
    if not all(
        isinstance(value, str) and value
        for value in (
            tokenizer_repository,
            tokenizer_revision,
            source_corpus_hash,
        )
    ):
        raise ValueError("tokenizer and source-corpus identities must be strings")
    raw_hashes = manifest.get("file_sha3_256")
    if not isinstance(raw_hashes, dict):
        raise TypeError("file_sha3_256 must map file names to hashes")
    hashes = cast(dict[object, object], raw_hashes)
    if not all(
        isinstance(key, str) and isinstance(value, str) for key, value in hashes.items()
    ):
        raise ValueError("file_sha3_256 must map file names to hashes")
    root = manifest_path.resolve().parent
    files = TokenCorpusFiles(
        compact_tokens=_manifest_file(root, manifest, "compact_tokens"),
        source_byte_lengths=_manifest_file(root, manifest, "source_byte_lengths"),
        active_source_token_ids=_manifest_file(
            root, manifest, "active_source_token_ids"
        ),
        spans=_manifest_file(root, manifest, "spans"),
        pretrained_embeddings=_manifest_file(root, manifest, "pretrained_embeddings"),
    )
    return TokenCorpusMetadata(
        manifest_path=manifest_path.resolve(),
        tokenizer_repository=cast(str, tokenizer_repository),
        tokenizer_revision=cast(str, tokenizer_revision),
        source_corpus_sha3_256=cast(str, source_corpus_hash),
        token_count=_positive_int(manifest, "token_count"),
        active_vocabulary_size=_positive_int(manifest, "active_vocabulary_size"),
        files=files,
        file_hashes=cast(dict[str, str], hashes),
    )


def _verify_file(metadata: TokenCorpusMetadata, path: Path) -> None:
    expected = metadata.file_hashes.get(path.name)
    if expected is None:
        raise ValueError(f"manifest lacks a hash for {path.name}")
    observed = file_sha3_256(path)
    if observed != expected:
        raise ValueError(f"token corpus file hash differs: {path}")


def _mapped_int32(path: Path, count: int) -> Tensor:
    if path.stat().st_size != count * 4:
        raise ValueError(f"unexpected int32 file size: {path}")
    return torch.from_file(str(path), shared=False, size=count, dtype=torch.int32)


def map_token_corpus(
    manifest_path: Path, device: torch.device, *, verify_hashes: bool = True
) -> MappedTokenCorpus:
    """Map and optionally verify one prepared Qwen token corpus."""
    metadata = read_token_corpus_metadata(manifest_path)
    if verify_hashes:
        for path in (
            metadata.files.compact_tokens,
            metadata.files.source_byte_lengths,
            metadata.files.active_source_token_ids,
            metadata.files.spans,
            metadata.files.pretrained_embeddings,
        ):
            _verify_file(metadata, path)
    tokens = _mapped_int32(metadata.files.compact_tokens, metadata.token_count)
    lengths = _mapped_int32(metadata.files.source_byte_lengths, metadata.token_count)
    active_ids = _mapped_int32(
        metadata.files.active_source_token_ids, metadata.active_vocabulary_size
    )
    if bool((tokens < 0).any()) or bool(
        (tokens >= metadata.active_vocabulary_size).any()
    ):
        raise ValueError("compact token IDs escape the active vocabulary")
    if bool((lengths < 0).any()):
        raise ValueError("source-byte ownership cannot be negative")
    return MappedTokenCorpus(
        tokens=tokens.to(device),
        source_byte_lengths=lengths.to(device),
        active_source_token_ids=active_ids,
        metadata=metadata,
    )


class TokenDocumentSampler:
    """Length-weighted random windows over one prepared categorical corpus."""

    def __init__(
        self,
        corpus: MappedTokenCorpus,
        segments: list[Segment],
        label: str,
        sequence_length: int,
        device: torch.device,
        seed: int,
    ) -> None:
        if not segments:
            raise ValueError(f"no segments for {label!r}")
        lengths = torch.tensor(
            [segment.end - segment.start for segment in segments], device=device
        )
        minimum = int(lengths.min())
        if minimum <= sequence_length:
            raise ValueError(f"shortest {label} segment has only {minimum} tokens")
        self.corpus = corpus
        self.segment_start = torch.tensor(
            [segment.start for segment in segments], device=device
        )
        self.lengths = lengths
        self.global_document = torch.tensor(
            [segment.document_index for segment in segments], device=device
        )
        self.document_offset = torch.tensor(
            [segment.document_offset for segment in segments], device=device
        )
        available = self.lengths - sequence_length - 1
        self.segment_probability = available / available.sum()
        self.sequence_length = sequence_length
        self.seed = seed
        self.generator = torch.Generator(device=device).manual_seed(seed)

    def sample(self, batch_size: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        segment = torch.multinomial(
            self.segment_probability,
            batch_size,
            replacement=True,
            generator=self.generator,
        )
        available = self.lengths[segment] - self.sequence_length - 1
        unit = torch.rand(
            batch_size, generator=self.generator, device=self.corpus.tokens.device
        )
        start = torch.floor(unit * available).to(torch.long)
        offsets = torch.arange(
            self.sequence_length + 1, device=self.corpus.tokens.device
        )
        segment_position = start[:, None] + offsets[None, :]
        corpus_position = self.segment_start[segment, None] + segment_position
        tokens = self.corpus.tokens[corpus_position].to(torch.long)
        byte_lengths = self.corpus.source_byte_lengths[corpus_position].to(torch.long)
        document_position = self.document_offset[segment, None] + segment_position
        return (
            tokens[:, :-1],
            tokens[:, 1:],
            document_position[:, :-1],
            self.global_document[segment],
            byte_lengths[:, 1:],
        )

    def state_dict(self) -> dict[str, Tensor]:
        return {"generator": self.generator.get_state()}

    def load_state_dict(self, state: dict[str, Tensor]) -> None:
        self.generator.set_state(state["generator"])

    def reset(self) -> None:
        self.generator.manual_seed(self.seed)
