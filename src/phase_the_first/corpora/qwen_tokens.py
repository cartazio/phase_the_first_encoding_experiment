"""Prepare a compact Qwen-token corpus and selected pretrained input rows.

Author: Carter Schonwald
"""

from __future__ import annotations

import codecs
import csv
import hashlib
import json
import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import BinaryIO, Protocol, Self, cast

import huggingface_hub
import numpy as np
import numpy.typing as npt
import safetensors
import safetensors.torch
import torch
from huggingface_hub import model_info
from torch import Tensor
from transformers import AutoTokenizer

from phase_the_first.token_corpus import TOKEN_CORPUS_SCHEMA, file_sha3_256


class TokenizerEncoding(Protocol):
    input_ids: list[int]
    offset_mapping: list[tuple[int, int]]


class FastTokenizer(Protocol):
    is_fast: bool

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_offsets_mapping: bool,
    ) -> TokenizerEncoding: ...


class SnapshotDownload(Protocol):
    def __call__(
        self,
        *,
        repo_id: str,
        revision: str,
        allow_patterns: list[str],
    ) -> str: ...


class SafeTensorArchive(Protocol):
    def __enter__(self) -> Self: ...

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...

    def get_tensor(self, name: str) -> Tensor: ...


class SafeOpen(Protocol):
    def __call__(
        self, filename: str | os.PathLike[str], *, framework: str, device: str
    ) -> SafeTensorArchive: ...


class SaveFile(Protocol):
    def __call__(
        self,
        tensors: dict[str, Tensor],
        filename: str | os.PathLike[str],
        metadata: dict[str, str] | None = None,
    ) -> None: ...


snapshot_download = cast(SnapshotDownload, huggingface_hub.snapshot_download)
safe_open = cast(SafeOpen, safetensors.safe_open)
save_file = cast(SaveFile, safetensors.torch.save_file)


@dataclass(frozen=True)
class SourceSpan:
    split: str
    start: int
    end: int
    document_id: str
    source: str
    encoding: str
    body_sha3_256: str


@dataclass(frozen=True)
class PreparedPaths:
    compact_tokens: Path
    source_byte_lengths: Path
    active_source_token_ids: Path
    spans: Path
    pretrained_embeddings: Path
    manifest: Path


def _decode_cp1252_reversibly(body: bytes) -> str:
    """Decode every byte, retaining CP1252's five undefined byte values."""
    return "".join(
        chr(value)
        if value in {0x81, 0x8D, 0x8F, 0x90, 0x9D}
        else bytes((value,)).decode("cp1252")
        for value in body
    )


def _encode_cp1252_reversibly(text: str) -> bytes:
    output = bytearray()
    for character in text:
        codepoint = ord(character)
        if codepoint in {0x81, 0x8D, 0x8F, 0x90, 0x9D}:
            output.append(codepoint)
        else:
            output.extend(character.encode("cp1252"))
    return bytes(output)


def parse_source_spans(path: Path) -> list[SourceSpan]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        lines = (line.removeprefix("# ") for line in handle)
        rows = csv.DictReader(lines, delimiter="\t")
        spans = [
            SourceSpan(
                split=row["split"],
                start=int(row["start"]),
                end=int(row["end"]),
                document_id=row["document_id"],
                source=row["source"],
                encoding=row["encoding"],
                body_sha3_256=row["body_sha3_256"],
            )
            for row in rows
        ]
    if not spans:
        raise ValueError("source span table is empty")
    return spans


def _write_uint32(stream: BinaryIO, values: Sequence[int]) -> None:
    array = np.asarray(values, dtype="<u4")
    written = stream.write(array.tobytes(order="C"))
    if written != array.nbytes:
        raise OSError("short write while preparing token corpus")


def _newly_covered_source_bytes(
    text: str, offsets: Sequence[tuple[int, int]]
) -> list[int]:
    """Assign source bytes once, even when tokenizer-piece offsets overlap."""
    owned_bytes: list[int] = []
    cursor = 0
    for start, stop in offsets:
        if start < 0 or stop < start or start > cursor or stop < cursor:
            raise ValueError(
                "Qwen tokenizer offsets are invalid, gapped, or move backward: "
                f"cursor={cursor}, token=({start}, {stop})"
            )
        owned_bytes.append(stop - cursor)
        cursor = max(cursor, stop)
    if cursor != len(text):
        raise ValueError(
            f"Qwen tokenizer offsets cover {cursor} of {len(text)} characters"
        )
    return owned_bytes


def _tokenize_documents(
    corpus_path: Path,
    source_spans: Sequence[SourceSpan],
    tokenizer: FastTokenizer,
    source_tokens_path: Path,
    byte_lengths_path: Path,
    token_spans_path: Path,
) -> tuple[int, npt.NDArray[np.uint32]]:
    corpus = corpus_path.read_bytes()
    active: set[int] = set()
    token_cursor = 0
    with (
        source_tokens_path.open("xb") as token_stream,
        byte_lengths_path.open("xb") as length_stream,
        token_spans_path.open("x", encoding="utf-8", newline="") as span_stream,
    ):
        writer = csv.writer(span_stream, delimiter="\t", lineterminator="\n")
        span_stream.write(
            "# split\tstart\tend\tdocument_id\tsource\tencoding\tbody_sha3_256\n"
        )
        for span in source_spans:
            body = corpus[span.start : span.end]
            observed_hash = hashlib.sha3_256(body).hexdigest()
            if observed_hash != span.body_sha3_256:
                raise ValueError(f"body hash differs for {span.document_id}")
            if codecs.lookup(span.encoding).name != "cp1252":
                raise ValueError(
                    "this corpus treatment measures original CP1252 bytes only; "
                    f"{span.document_id} declares {span.encoding!r}"
                )
            text = _decode_cp1252_reversibly(body)
            encoded = tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            token_ids = encoded.input_ids
            byte_lengths = _newly_covered_source_bytes(text, encoded.offset_mapping)
            if len(token_ids) != len(byte_lengths):
                raise ValueError("token IDs and offset lengths differ")
            if _encode_cp1252_reversibly(text) != body:
                raise ValueError(
                    f"decoded text does not round-trip for {span.document_id}"
                )
            if sum(byte_lengths) != len(body):
                raise ValueError(
                    f"token offsets own {sum(byte_lengths)} of {len(body)} source bytes "
                    f"for {span.document_id}"
                )
            _write_uint32(token_stream, token_ids)
            _write_uint32(length_stream, byte_lengths)
            active.update(token_ids)
            next_cursor = token_cursor + len(token_ids)
            writer.writerow(
                (
                    span.split,
                    token_cursor,
                    next_cursor,
                    span.document_id,
                    span.source,
                    span.encoding,
                    span.body_sha3_256,
                )
            )
            token_cursor = next_cursor
    if token_cursor < 1 or len(active) < 2:
        raise ValueError("tokenized corpus has insufficient content")
    return token_cursor, np.asarray(sorted(active), dtype="<u4")


def _compact_token_ids(
    source_tokens_path: Path,
    compact_tokens_path: Path,
    token_count: int,
    active_ids: npt.NDArray[np.uint32],
) -> None:
    source = np.memmap(source_tokens_path, mode="r", dtype="<u4", shape=(token_count,))
    compact = np.memmap(
        compact_tokens_path, mode="w+", dtype="<u4", shape=(token_count,)
    )
    chunk_size = 1_048_576
    for start in range(0, token_count, chunk_size):
        stop = min(token_count, start + chunk_size)
        compact[start:stop] = np.searchsorted(active_ids, source[start:stop]).astype(
            np.uint32
        )
    compact.flush()
    del compact, source


def _embedding_weight_file(snapshot: Path) -> Path:
    index_path = snapshot / "model.safetensors.index.json"
    if index_path.is_file():
        parsed: object = json.loads(index_path.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("safetensors index must be an object")
        document = cast(dict[str, object], parsed)
        weight_map = document.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError("safetensors index lacks weight_map")
        filename = cast(dict[str, object], weight_map).get("model.embed_tokens.weight")
        if not isinstance(filename, str):
            raise ValueError("checkpoint lacks model.embed_tokens.weight")
        return snapshot / filename
    path = snapshot / "model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _select_pretrained_embeddings(
    repository: str,
    revision: str,
    active_ids: npt.NDArray[np.uint32],
    output_path: Path,
) -> None:
    snapshot = Path(
        snapshot_download(
            repo_id=repository,
            revision=revision,
            allow_patterns=[
                "config.json",
                "model.safetensors",
                "model.safetensors.index.json",
                "model-*.safetensors",
            ],
        )
    )
    weight_path = _embedding_weight_file(snapshot)
    with safe_open(weight_path, framework="pt", device="cpu") as archive:
        source = archive.get_tensor("model.embed_tokens.weight")
    indices = torch.from_numpy(active_ids.astype(np.int64, copy=False))
    selected = source.index_select(0, indices).to(torch.float16).contiguous()
    save_file(
        {
            "source_token_ids": indices,
            "weight": selected,
        },
        output_path,
        metadata={
            "source_repository": repository,
            "source_revision": revision,
            "source_tensor": "model.embed_tokens.weight",
        },
    )


def prepare_qwen_token_corpus(
    corpus_path: Path,
    spans_path: Path,
    output_directory: Path,
    *,
    repository: str = "Qwen/Qwen3-0.6B-Base",
    revision: str | None = None,
) -> PreparedPaths:
    """Build one no-clobber token corpus and pretrained embedding subset."""
    if output_directory.exists():
        raise FileExistsError(output_directory)
    output_directory.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_directory.with_name(output_directory.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(temporary)
    temporary.mkdir()
    try:
        info = model_info(repository, revision=revision)
        resolved_revision = info.sha
        if not isinstance(resolved_revision, str) or not resolved_revision:
            raise ValueError("Hugging Face did not resolve a model commit")
        tokenizer = cast(
            FastTokenizer,
            AutoTokenizer.from_pretrained(
                repository,
                revision=resolved_revision,
                use_fast=True,
            ),
        )
        if not tokenizer.is_fast:
            raise TypeError("Qwen corpus preparation requires tokenizer offsets")

        source_tokens = temporary / "source_token_ids.u32.tmp"
        compact_tokens = temporary / "compact_tokens.u32"
        byte_lengths = temporary / "source_byte_lengths.u32"
        active_ids_path = temporary / "active_source_token_ids.u32"
        token_spans = temporary / "token_spans.tsv"
        embeddings = temporary / "pretrained_embeddings.safetensors"
        manifest = temporary / "manifest.json"

        source_spans = parse_source_spans(spans_path)
        token_count, active_ids = _tokenize_documents(
            corpus_path,
            source_spans,
            tokenizer,
            source_tokens,
            byte_lengths,
            token_spans,
        )
        with active_ids_path.open("xb") as active_stream:
            _write_uint32(active_stream, active_ids.tolist())
        _compact_token_ids(source_tokens, compact_tokens, token_count, active_ids)
        source_tokens.unlink()
        _select_pretrained_embeddings(
            repository,
            resolved_revision,
            active_ids,
            embeddings,
        )

        paths = (compact_tokens, byte_lengths, active_ids_path, token_spans, embeddings)
        record = {
            "schema": TOKEN_CORPUS_SCHEMA,
            "tokenizer_repository": repository,
            "tokenizer_revision": resolved_revision,
            "source_corpus": str(corpus_path.resolve()),
            "source_corpus_sha3_256": file_sha3_256(corpus_path),
            "source_spans": str(spans_path.resolve()),
            "source_spans_sha3_256": file_sha3_256(spans_path),
            "token_count": token_count,
            "active_vocabulary_size": int(active_ids.size),
            "compact_tokens": compact_tokens.name,
            "source_byte_lengths": byte_lengths.name,
            "active_source_token_ids": active_ids_path.name,
            "spans": token_spans.name,
            "pretrained_embeddings": embeddings.name,
            "file_sha3_256": {path.name: file_sha3_256(path) for path in paths},
        }
        manifest.write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, output_directory)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return PreparedPaths(
        compact_tokens=output_directory / compact_tokens.name,
        source_byte_lengths=output_directory / byte_lengths.name,
        active_source_token_ids=output_directory / active_ids_path.name,
        spans=output_directory / token_spans.name,
        pretrained_embeddings=output_directory / embeddings.name,
        manifest=output_directory / manifest.name,
    )
