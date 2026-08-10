# Experiment Journal

Author: Carter Schonwald

Newest entries go first. Entries record what actually ran and what was
observed; proposals belong in the design journal or positive-ideas journal.
Keep each entry to one to three paragraphs. Longer reports belong in
timestamped, content-addressed files under `notes/`, referenced here by a
stable descriptive link. Run journals, checkpoints, Git objects, and corpus
manifests remain the primary evidence.

## 2026-08-08 — Pretrained-input micro-Qwen3 FP32 run completed

The compiled 12-layer, width-352 micro-Qwen3 treatment completed 1,000 updates
on the Math+SciFi corpus in 299.77 seconds wall time. It used the pinned patched
Torch build, Qwen/Qwen3-0.6B-Base tokenizer, frozen selected pretrained input
embedding rows, a learned 1,024-to-352 projection, fresh dense backbone, and
fresh untied decoder. Terminal BPB was 1.8290 train, 1.9414 IID validation, and
1.8039 OOD validation; the terminal gradient norm was finite at 1.1885.

The primary journal is
`logs/phase_1k_bakeoff/qwen3_nano_pretrained_embedding_math_scifi_l12_w352_i1179_1k_seed5024853525237355514__2026-08-08_19-10-49_NYC.ndjson`.
It records 1,000 every-step measurements, validation every 25 steps, independent
logarithmic checkpoints, and compilation activity. Prepared-input manifest
SHA3-256 is
`df34f39c0d1093445174a94ae84e21569ff9682ca0469c96d4c2d1793f2e81b8`;
the dashboard exposes the run at `http://127.0.0.1:6014/` with zero parse errors.

## 2026-08-07 — Terminal full-Gitenberg joint-byte phase run

The eight-layer, width-256 pure-phase residual run completed 200,000 updates on
the 11.45 GB full-Gitenberg snapshot: 1,638,400,000 target bytes, or 0.16885
effective corpus passes. Terminal BPB was 2.599 train, 2.760 IID validation,
and 2.751 held-book validation. The model used the nonfactorized joint
256-arrangement distance readout; this is distinct from the earlier
independent-bit ray readout.

The terminal checkpoint is the migration base for the current branch. Any
continuation that reuses it must preserve the byte token stream unless an
explicit architecture migration says otherwise. Exact run identity, hashes,
checkpoint path, and terminal measurements are recorded in
[`handoffs/CURRENT.md`](handoffs/CURRENT.md).
