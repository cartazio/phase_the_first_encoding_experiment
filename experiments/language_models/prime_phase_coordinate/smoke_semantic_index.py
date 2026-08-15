"""Executable identity, resume, and round-trip checks for the semantic index.

Author: Carter Schonwald
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from phase_the_first.semantic_batches import SemanticTokenFactAdapter
from phase_the_first.semantic_coordinates import (
    class_run_kind_phase,
    context_position_phase,
    sentence_in_paragraph_phase,
    word_in_sentence_phase,
)
from phase_the_first.semantic_index import (
    SemanticCoordinateIndex,
    build_semantic_index,
)


def _write_fixture(root: Path) -> tuple[Path, Path, Path, bytes, bytes]:
    first = "Aé.  B\n\nC".encode()
    second = "終。   ".encode()
    corpus = first + b"\n" + second
    corpus_path = root / "fixture.bin"
    spans_path = root / "fixture_spans.tsv"
    manifest_path = root / "fixture_manifest.json"
    corpus_path.write_bytes(corpus)
    spans = (
        "# split\tstart\tend\tdocument_id\toverlap_component\t"
        "ebook_id\tbody_sha3_256\n"
        f"train\t0\t{len(first)}\tdoc:first\tdoc:first\t1\t"
        f"{hashlib.sha3_256(first).hexdigest()}\n"
        f"val\t{len(first) + 1}\t{len(corpus)}\tdoc:second\tdoc:second\t2\t"
        f"{hashlib.sha3_256(second).hexdigest()}\n"
    )
    spans_path.write_text(spans, encoding="utf-8", newline="")
    manifest = {
        "bytes": len(corpus),
        "corpus_file": corpus_path.name,
        "corpus_sha3_256": hashlib.sha3_256(corpus).hexdigest(),
        "spans_file": spans_path.name,
        "spans_sha3_256": hashlib.sha3_256(spans_path.read_bytes()).hexdigest(),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return corpus_path, spans_path, manifest_path, first, second


def main() -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        corpus, spans, manifest, first, second = _write_fixture(root)
        index_path = root / "semantic.sqlite3"
        build_semantic_index(corpus, spans, manifest, index_path, commit_documents=1)
        first_size = index_path.stat().st_size
        build_semantic_index(corpus, spans, manifest, index_path, commit_documents=1)
        if index_path.stat().st_size != first_size:
            raise AssertionError("idempotent resume changed the completed index")

        with SemanticCoordinateIndex(index_path) as index:
            if list(index.document_indices()) != [0, 1]:
                raise AssertionError("semantic index document order changed")
            restored = index.document(1)
            words = [
                second[start:end] for start, end in zip(restored.starts, restored.ends)
            ]
            if words != ["終".encode(), "。".encode()]:
                raise AssertionError(f"semantic run round trip changed: {words!r}")
            tail = restored.coordinates_at(np.arange(6, len(second), dtype=np.int64))
            if bool(tail.available.any()):
                raise AssertionError("indexed EOF tail acquired hierarchy")
            metadata = index.metadata()
            if metadata.get("index_schema") != "phase_semantic_coordinate_index.v1":
                raise AssertionError("semantic index schema identity changed")
            if metadata.get("parser_schema") != (
                "utf8_grapheme_forward_owned_semantic_runs.v1"
            ):
                raise AssertionError("UTF-8 grapheme parser identity changed")

            tokens = torch.tensor(
                (list(first[:4]), list(second[:4])), dtype=torch.int64
            )
            offsets = torch.arange(4, dtype=torch.int64).expand(2, -1)
            adapter = SemanticTokenFactAdapter(index, cache_documents=2)
            adapted = adapter.build(
                tokens, offsets, torch.tensor((0, 1), dtype=torch.int64)
            )
            indexed_coordinates = (
                index.document(0).coordinates_at(np.arange(4, dtype=np.int64)),
                index.document(1).coordinates_at(np.arange(4, dtype=np.int64)),
            )

            def stacked(field: str) -> torch.Tensor:
                return torch.from_numpy(
                    np.stack([getattr(value, field) for value in indexed_coordinates])
                )

            available = stacked("available")
            expected_word = word_in_sentence_phase(
                stacked("word_index"), stacked("words_in_sentence"), available
            )
            expected_sentence = sentence_in_paragraph_phase(
                stacked("sentence_index"),
                stacked("sentences_in_paragraph"),
                available,
            )
            if not torch.equal(
                adapted.token_facts.word_in_sentence.phase.radians,
                expected_word.phase.radians,
            ):
                raise AssertionError("adapter changed indexed word coordinates")
            if not torch.equal(
                adapted.token_facts.sentence_in_paragraph.phase.radians,
                expected_sentence.phase.radians,
            ):
                raise AssertionError("adapter changed indexed sentence coordinates")
            expected_class = class_run_kind_phase(
                stacked("run_kind"), available
            )
            if not torch.equal(
                adapted.token_facts.class_run_kind.phase.radians,
                expected_class.phase.radians,
            ):
                raise AssertionError("adapter changed byte semantic classes")
            expected_context = context_position_phase(torch.arange(4).expand(2, -1))
            if not torch.equal(
                adapted.context_position.context.phase.radians,
                expected_context.phase.radians,
            ):
                raise AssertionError("adapter changed exact context position")
            if adapter.cached_document_count != 2:
                raise AssertionError("adapter did not retain the active documents")

        print(
            json.dumps(
                {
                    "documents": 2,
                    "adapter_cache_documents": adapter.cached_document_count,
                    "adapter_uses_indexed_hierarchy": True,
                    "eof_tail_available": False,
                    "idempotent_resume": True,
                    "round_trip_words": [word.decode("utf-8") for word in words],
                },
                indent=2,
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
