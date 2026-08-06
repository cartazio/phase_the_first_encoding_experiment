# Current Handoff

Author: Carter Schonwald

Status: operational recovery note, not canonical authority. Verify claims
against Git, source, journals, checkpoints, process state, and corpus manifests.

## Coordinate

- Windows Git root:
  `C:\Users\carte\Documents\Codex\2026-08-04\plan-i-want-to-fogure-out`
- WSL Git root:
  `/mnt/c/Users/carte/Documents/Codex/2026-08-04/plan-i-want-to-fogure-out`
- branch: `carters_intern/fast-experiment-dashboard`
- remote: `git@github.com:cartazio/phase_the_first_encoding_experiment.git`
- Python entry: always `uv run ...`
- strict gates: `uv run ruff check src experiments` and `uv run pyright`
- test directory was intentionally removed; executable smokes are the current
  behavioral gates.

Current implementation commits:

- `d89d542`: true rolling-content overlap index;
- `7d57f95`: resumable full-English GITenberg pipeline.

The sequence-harmonic implementation is present on the working branch but must
be located by Git rather than trusting this sentence. Its source paths are
`src/phase_the_first/pure_phase_language_model.py`,
`src/phase_the_first/geometry.py`, and
`experiments/language_models/pure_phase_coupled/`.

Do not delete or clean ignored `logs/`, `runs/`, checkpoints, corpus bodies, or
Git clone caches. They are local experimental evidence.

## Live services

Verified processes at this handoff:

- custom experiment dashboard: `http://localhost:6010/`;
- TensorBoard: `http://localhost:6006/`;
- Trackio: `http://localhost:6007/`.

The custom dashboard is the preferred low-latency run view. TensorBoard and
Trackio remain available as alternate readers. No language-model training
process was active when this note was written.

## Latest complete model result

Run:
`centered_orthogonal_bits__depth_scaled__l8__10000step__orthogonal_ray_nll__seed1847293651__2026-08-06_12-28-16_NYC`

Verified from the JSONL/stdout journal and recorded in
`experiments/COMBINATION_LEDGER.toml`:

| Step | Targets | Train BPB | IID BPB | OOD BPB | IID exact | IID bit error | Grad norm |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 81.92M | 3.461 | 3.729 | 3.603 | 0.396 | 0.162 | 5.22 |

Architecture:

- eight layers, 256 phase width, eight fixed byte-bit coordinates;
- no amplitude/real residual stream;
- centered orthogonal bit rays at `-π/4` and `+π/4`;
- disjoint eight-phase neutral output bank;
- squared orthogonal-ray projection readout;
- intrinsic normalized byte probabilities;
- byte negative log likelihood;
- depth-scaled residual output initialization.

The result improved continuously through 10k. It is a working probabilistic
pure-phase construction. It does not establish superiority to a real-valued
model. Perplexity is omitted here because it is exactly `2^BPB`; exact-byte and
bit-error metrics add nonredundant information.

The mechanism ledger is the compact cross-run index:
`experiments/COMBINATION_LEDGER.toml`.

## Sequence-harmonic preflight

The 2026-08-06 corpus-backed ten-step preflight used eight layers, immutable
per-layer sequence periods `(17, 67, 257, 1021)`, an additional fixed `m=2`
attention mode, learned circular offsets, and compact signed amplitudes.
Verified observations from its JSONL:

- 11,615,360 parameters;
- 51,490 target bytes/second after compilation;
- 4.73 GB peak CUDA memory;
- step-10 train/IID/OOD BPB: 7.280 / 7.173 / 7.127;
- model source SHA3, Git state, seed, complete config, and parameter geometry
  groups were recorded.

This is a wiring/throughput result, not a quality ranking at ten updates.
`geometry.apply_integer_character_map` separately passes exact-up-to-float32
3--5-term, depth-1--4 character-composition laws. That primitive is not yet a
trainable model branch.

## Established corpus

The completed Mathematics plus Science Fiction corpus remains:

- `data/training_corpora/gitenberg_math_scifi_v1.bin`;
- 101,996,433 bytes;
- 777 documents: 699 train / 39 validation / 39 test;
- seed `1847293651`;
- corpus SHA3-256:
  `969913d0238d9bff8db68b69176bbac791f18502010d9e0208f1ece280f6f080`;
- spans SHA3-256:
  `2feb6f41aa0137ad71f8095a3bb0cdfb21f30fcca8578b49c759a9720243dac9`.

This old split groups by ebook ID and exact-deduplicates by SHA-256. It does not
yet use the rolling overlap components below.

## Full-English GITenberg expansion

Canonical operations: `CORPORA.md`.

Verified census from cached catalog and GITenberg org index:

- 61,639 English text catalog records;
- 49,948 indexed GITenberg repositories;
- 36,140 English texts with one unambiguous repository;
- 19 English IDs excluded for ambiguous repository mapping.

The new pipeline:

- shallow-clones or reuses each Git repository and records the exact commit;
- extracts the canonical tracked text;
- strips Gutenberg wrappers when unambiguous markers exist;
- stores normalized bodies under full SHA3 content addresses;
- appends successful provenance only after storage and overlap indexing;
- retries failures on subsequent invocations;
- streams assembly without holding the full corpus in memory.

The ten-book end-to-end smoke succeeded 10/10, then reran with zero new work.
It assembled 2,868,194 bytes with an 8/1/1 split and verified output digests.

The full 36,140-book harvest is active with 16 workers. Read live identity and
state from `data/gitenberg_full/full_harvest.pid` and
`data/gitenberg_full/full_harvest.status`; progress and errors append to the
adjacent `full_harvest.stdout.jsonl` and `full_harvest.stderr.log`. Do not infer
liveness from this prose—verify the recorded PID.

Expected full normalized text is presently 4–12 GiB. The range is deliberately
wide until the full book-length distribution is measured. Shallow Git clones,
not the assembled text, should dominate storage.

Commands:

```bash
uv run phase-gitenberg-full census
uv run phase-gitenberg-full harvest --workers 16
fish experiments/corpora/gitenberg_full/run_harvest.fish 16
uv run phase-gitenberg-full index
uv run phase-gitenberg-full assemble --seed 1847293651
```

## Overlap index semantics

`src/phase_the_first/corpora/content_overlap.py` uses a true 64-bit rolling
Buzhash with 64-byte windows and 2/8/32 KiB minimum/mean/maximum chunks. Chunk
identity is SHA3-256. The full-corpus database is named
`content_overlap_casefold_v1.sqlite3`, so the earlier case-sensitive smoke index
cannot be silently reused.

Overlap fingerprints use Unicode NFC, Unicode case folding, and whitespace
flattening. This projection only flags overlaps and builds split components; it
is never training text. Training bodies preserve case, layout, punctuation,
and structure. Exact body content addresses remain case-sensitive.

Assembly connects documents when they share at least 8 KiB of non-ubiquitous
unique chunks covering at least 10% of the shorter document. Chunks occurring
in more than 64 documents are excluded from matching. Connected components are
assigned to one deterministic split; exact bodies are emitted once.

Executable evidence:

- shifted-copy smoke: 97.8% shared content recovered;
- unrelated text rejected;
- Ruff green;
- strict Pyright green;
- census green;
- acquisition/resumption/assembly smoke green.

## Next actions

1. Run the full-English harvest overnight with 16 workers and a persistent log.
2. Watch success/failure rate and actual bytes/book; adjust concurrency only
   from measured throughput or service errors.
3. Rebuild/check the overlap index, assemble, and record the real size and
   overlap-component distribution.
4. Feed the expanded corpus through the existing span-aware sampler only after
   its manifest and hashes are fixed. If it is not wholly VRAM-resident, use a
   pinned host ring and dedicated-stream lookahead prefetch by default; remove
   that only if an A/B profile shows no exposed stall or throughput difference.
5. Continue architecture search from the centered-orthogonal-ray model and
   record every mechanism/result in the combination ledger.
6. Treat primitive-mode selection as a finite additive-basis search: maximize
   signed depth-1--4 coverage and decomposition diversity while measuring
   collisions. Pairwise coprimeness and additive coverage are separate axes.

Before a full-corpus model starts, replace the quadratic greedy maximin packing
of the twelve document-identity phase coordinates. This issue does not concern
the other twelve within-document provenance clocks, sequence coordinates, token
coordinates, flags, or overlap fingerprints.

The representation-theory program remains in
`PHASE_REPRESENTATION_THEORY.md`; its proposals are not claims about implemented
behavior.
