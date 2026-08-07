# Experiment Journal

Author: Carter Schonwald

Newest entries go first. Entries record what actually ran and what was
observed; proposals belong in the design journal or positive-ideas journal.
Keep each entry to one to three paragraphs. Longer reports belong in
timestamped, content-addressed files under `notes/`, referenced here by a
stable descriptive link. Run journals, checkpoints, Git objects, and corpus
manifests remain the primary evidence.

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
