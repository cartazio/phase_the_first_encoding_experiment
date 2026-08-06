# Corpus Operations

Author: Carter Schonwald

This is the surfaced operational entry point for corpus acquisition, cleanup,
splitting, and assembly. Data artifacts are local and ignored by Git; their
manifests, source commits, content hashes, and the code commit provide their
identity.

## Commands

Run Python only through `uv`.

```bash
# Cached-catalog census; no acquisition when the cache is present.
uv run phase-gitenberg-full census

# Resumable acquisition. The first ten books are a bounded executable smoke.
uv run phase-gitenberg-full harvest --workers 4 --limit 10

# Full English intersection; safe to rerun after interruption.
uv run phase-gitenberg-full harvest --workers 16

# Foreground runner with stable PID/status/stdout/stderr artifacts.
fish experiments/corpora/gitenberg_full/run_harvest.fish 16

# Rebuild a missing or stale overlap index from harvested bodies.
uv run phase-gitenberg-full index

# Stream the deduplicated, overlap-safe training corpus.
uv run phase-gitenberg-full assemble --seed 1847293651

# Standalone shifted-overlap executable check.
uv run phase-overlap-index smoke
```

## Verified inventory

The cached Project Gutenberg catalog has SHA-256
`77090fbe48e36863f9dfcfb1d273d3e8457dafb6ff0d71e736f688bfd31becf2`.
Its intersection with the cached GITenberg organization index contains:

- 61,639 English text catalog records;
- 49,948 indexed GITenberg repositories across languages;
- 36,140 English texts with one unambiguous GITenberg repository;
- 19 English IDs excluded because their repository mapping is ambiguous.

The established Mathematics plus Science Fiction training corpus remains:

- `data/training_corpora/gitenberg_math_scifi_v1.bin`;
- 101,996,433 bytes;
- 777 documents: 699 train, 39 validation, 39 test;
- corpus SHA3-256
  `969913d0238d9bff8db68b69176bbac791f18502010d9e0208f1ece280f6f080`.

The new pipeline's ten-book executable smoke produced 2,868,194 corpus bytes,
ten content-addressed documents, no acquisition failures, no overlap edges, and
an 8/1/1 split. Repeating the harvest performed zero new work.

## Expected scale

The older 777-document corpus averages 131 KB per body, implying 4.42 GiB for
36,140 bodies. The ten-book smoke averages 287 KB but is skewed by one 1.90 MB
text. Until the full length distribution is measured, use **4–12 GiB** as the
honest normalized-text range.

At an average 8 KiB content-defined chunk, the overlap database should contain
roughly 0.5–1.5 million chunk occurrences and plausibly occupy 0.2–1.0 GiB.
Shallow Git clones retain source history and metadata and will dominate local
storage; expect tens of GiB rather than multiplying the final corpus size.

## Acquisition and identity

`src/phase_the_first/corpora/gitenberg_full.py`:

1. selects English `Text` records from the cached Gutenberg catalog;
2. intersects them with the cached GITenberg organization index;
3. excludes ambiguous ebook-to-repository mappings;
4. creates or reuses a shallow clone and records its exact commit and origin;
5. selects the canonical tracked `.txt` source;
6. decodes deterministically as UTF-8, CP1252, then Latin-1;
7. normalizes line endings and removes Gutenberg wrappers when markers exist;
8. stores the body under its full SHA3-256 content address;
9. appends provenance to `harvest.jsonl` only after storage and overlap indexing
   succeed.

Failures append to `failures.jsonl` but do not mark the ebook complete, so the
next invocation retries them. Successful records are skipped. Progress is
flushed and synced after each bounded worker batch.

## Rolling overlap semantics

`src/phase_the_first/corpora/content_overlap.py` implements a true 64-bit
Buzhash rolling window and content-defined chunk boundaries:

- rolling window: 64 bytes;
- minimum chunk: 2 KiB;
- mean target chunk: 8 KiB;
- maximum chunk: 32 KiB;
- identity digest: SHA3-256 of each normalized chunk.

Overlap detection uses a derived flagging view: decode UTF-8, normalize to
Unicode NFC, apply Unicode case folding, flatten every whitespace run to one
ASCII space, and then chunk. This makes capitalization and layout changes
visible as likely content overlap rather than distinct books.

The flagging view is never emitted as training data. Training bodies preserve
case, paragraph/layout whitespace, punctuation, and document structure after
deterministic decoding, line-ending normalization, and Gutenberg-wrapper
removal. Exact content addresses remain case-sensitive hashes of those preserved
bodies.

For split hygiene, an overlap edge requires at least 8 KiB shared unique chunk
content and at least 10% coverage of the shorter document. Chunks present in
more than 64 documents are ignored, suppressing ubiquitous boilerplate. Every
connected overlap component receives one deterministic split. Exact duplicate
bodies are stored once and emitted once.

## Outputs

Under `data/gitenberg_full/`:

- `documents/<sha3-prefix>/<sha3>.txt`: content-addressed normalized bodies;
- `harvest.jsonl`: append-only successful provenance records;
- `failures.jsonl`: retryable failure history;
- `content_overlap_casefold_v1.sqlite3`: derived flag fingerprints, chunks,
  occurrences, and frequencies;
- `harvest_state.json`: latest measured acquisition state;
- `gitenberg_english_snapshot_v1.bin`: frozen streamed training corpus;
- `gitenberg_english_snapshot_v1_spans.tsv`: split and provenance coordinates;
- `gitenberg_english_snapshot_v1_manifest.json`: counts, source completion, and
  output SHA3 digests;
- `gitenberg_english_snapshot_v1_missing_ids.json`: explicit unharvested and
  unresolved-failure IDs available for a later snapshot.

The snapshot name is deliberate: assembly may freeze a useful partial harvest
without pretending the remaining eligible books were acquired. The manifest
records the completion fraction and binds the exact append-only harvest ledger.

The Git clone cache remains under `data/gitenberg_shelves/repositories/` so the
historical shelf corpus and the full-English pipeline share source objects.

## Training-feed requirement

The present 102 MB corpus is copied into VRAM once and sampled there. That fact
does not authorize synchronous feeding when the expanded corpus is too large to
remain resident.

The nonresident path must prefetch before demand:

1. keep the assembled corpus in host RAM or an OS-cached memory map;
2. gather future raw-byte batches into a small pinned host ring;
3. copy two to four slots ahead with `non_blocking=True` on a dedicated CUDA
   transfer stream;
4. use ready and consumed events so compute waits only for the required slot and
   producers never overwrite live storage;
5. retain `uint8` through transfer and expand only the active batch on device.

This pipeline may be simplified only after an A/B profile on the real corpus
shows no exposed input gap and no end-to-end throughput loss. A fully resident
102 MB run is not that evidence. Use Nsight Systems for H2D/D2D stream timing
and warmed multi-update CUDA events plus an end-to-end wall clock for throughput.

Separately, the current model assigns each document a fixed vector of twelve
phase angles inside the 24-slot provenance bank; the other twelve provenance
slots are within-document position clocks. The present greedy maximin document
codebook is quadratic in document count and must be replaced by a deterministic
hashed or algebraic construction before initializing a 36,140-document model.
