# Phase-moment token latents — operational handoff

Author: Carter Schonwald

This is an operational snapshot, not architectural authority. Verify claims
against the named source, JSON results, Git state, and executed tests.

## Carter's empirical-reporting correction

Do not manufacture a story from precision the experiment has not earned.

- Report empirical model-quality values with roughly 2–3 meaningful significant
  digits unless replication/statistical analysis supports more.
- Small separations after that resolution are operationally equal. Do not rank
  them from one root or a handful of evaluation batches.
- If a small difference matters, run paired roots and an appropriate uncertainty
  analysis. Otherwise say “about equal.”
- Tight tolerances remain appropriate for structural checks such as algebraic
  covariance, equivariance, radius preservation, gradient agreement, and file
  hashes. Do not transfer that numerical precision into LM-quality claims.
- Existing repository code is evidence and comparison material, not a presumed
  role model for the new architecture.

Applied to the current paired prose smoke, validation values `3.0111` and
`3.0340` bits/byte are both **about 3.0 bits/byte** at the justified reporting
resolution. No quality ranking is established.

## Exact repository state

- Repository: `sparsest_ninja_model_trainer-carter-wip-cuda`
- Current branch: `feature/phase-moment-token-latents`
- HEAD: `660e05c Add coordinate-modulated phase transformer experiments`
- Parent feature branch: `feature/phase-coordinate-transformer`
- Imported snapshot baseline: `44d5aca` on `main`
- Worktree is intentionally dirty with one v2 draft and two new raw result files.

Uncommitted files at handoff creation:

```text
experiments/phase_token_transformer/phase_moment_token_transformer---draft-v2.py
results/phase_token_transformer/phase_prose_transformer_results_v1_20260804T140909NYC_e735f1ff9bba.json
results/phase_token_transformer/phase_prose_transformer_results_v1_20260804T140941NYC_6c0feaa4a06a.json
```

Do not delete or overwrite either JSON. The phase-moment JSON records the
pre-correction decoder initialization and remains valid evidence of that run.

## Committed v1 checkpoint

Commit `660e05c` contains:

- fresh standalone three-layer coordinate-modulated transformer;
- typed cyclic coordinate characters in every attention layer;
- learned relative-table, random-code, no-coordinate, phase-score, and
  value-rotation controls;
- gauge-equivariant nonlinear phase coupling;
- synthetic held-out coordinate-composition training;
- causal prose byte training with document-separated splits;
- result JSONs, plan/results note, and verified delivery ZIP.

The implementation is independent PyTorch code and does not import or subclass
the existing Rust trainer or older phase experiments.

## v2 phase-moment token embedding

The draft adds `PhaseMomentTokenEmbedding`:

```text
M[k,c] = sum_a weight[a] payload[a,c] exp(i k theta[a])
```

Current shape at `d_model = 96`:

- 3 atoms per byte;
- 8 consecutive complex moments;
- 6 real payload channels per atom;
- atom zero anchored to exact byte identity in `C_257`;
- two learned atom addresses;
- learned mixture weights and real payloads;
- tied prototype-correlation decoder generated from the same moment table.

The phase-moment model has 492,717 parameters versus 511,404 for the ordinary
tied-embedding arm, about 19k fewer parameters. Treat this as an exact budget
fact, not evidence of better quality.

## Verified structural checks

Latest v2 CUDA self-test passed after the decoder-scale correction:

```text
phase coordinate translation invariance max error  ~4.0e-6
phase coupling equivariance max error              ~2.4e-7
phase coupling radius max error                    ~2.4e-7
phase-moment translation covariance max error     ~2.9e-6
causal phase-moment prose forward/backward          passed
```

These are mechanism/invariant checks, so tight precision is meaningful.

## Paired prose run already executed

Experiment root, reused deliberately for paired batches:

```text
c29a78befc300648d4f70bfc58d3c02f937347c1f40d602e4aa762cf4a0c8aa1
```

Configuration: phase-coordinate attention + nonlinear phase coupling, 3 layers,
sequence length 64, batch 24, 400 steps, 20 evaluation batches, CUDA.

Raw results:

| token embedding | parameters | validation bpb | test bpb |
|---|---:|---:|---:|
| ordinary tied real | 511,404 | 3.0111109302 | 3.1809129270 |
| 3-atom phase moments, pre-fix init | 492,717 | 3.0339843132 | 3.1980442393 |

Interpretation: both validation results are about `3.0 bpb`; this single paired
root does not distinguish quality. The phase-moment arm used fewer parameters.

## Decoder initialization correction

The first phase-moment run initialized prototype-correlation logit scale at
`sqrt(d_model)`. It began near 12.3 bpb versus about 8.0 for the real arm. That
was an avoidable initialization mismatch.

The draft now initializes `logit_scale = 1` (`log parameter = 0`). The corrected
self-test passes, with causal prose loss near the uniform byte predictor. The
corrected 400-step phase-moment training run has **not** been executed yet.

## Exact next action

Run the corrected phase-moment arm on the same paired root:

```sh
../.venv/bin/python \
  experiments/phase_token_transformer/phase_moment_token_transformer---draft-v2.py \
  --task prose \
  --models phase_coupled \
  --token-embedding phase_moments \
  --steps 400 \
  --batch-size 24 \
  --seq-len 64 \
  --eval-batches 20 \
  --device cuda \
  --root c29a78befc300648d4f70bfc58d3c02f937347c1f40d602e4aa762cf4a0c8aa1
```

Then report both arms only to justified precision. Do not call a small
single-root separation a win.

If finer discrimination is actually valuable, use several fresh system-entropy
roots with paired batches, retain per-root deltas, and report an uncertainty
interval or paired test. Decide the practical equivalence threshold before
looking at the ranking.

## Git and archive next steps

1. Preserve all raw JSONs individually.
2. After the corrected run, review the v1-to-v2 diff and run final CUDA self-test.
3. Compute SHA3-256 of the complete v2 source, rename the draft atomically to the
   timestamped/hash filename, and verify the hash after rename.
4. Write a short v2 result note using Carter's reporting calibration.
5. Stage only the v2 source, handoff/result note, and selected raw result JSONs.
6. Run `git diff --cached --check`, inspect staged stat/diff, then commit one
   coherent phase-moment-token changeset on the current feature branch.
7. Do not amend `660e05c`; it is the stable v1 checkpoint.

## Environment and corpus

- WSL: Ubuntu 26.04
- Project environment: repository parent `../.venv`
- Python 3.13, NumPy 2.5.1, Torch 2.13.0+cu130
- GPU: NVIDIA RTX 3060, 12 GiB
- WSL tools installed during the prior checkpoint: `ripgrep`, `unzip`, `zip`
- Prose corpus and its source ledger/span map are under ignored `data/` paths
  and are also present in the committed v1 delivery ZIP.
- Corpus payload hashes, document identities, and ordered non-overlapping spans
  were independently verified.

No phase-moment training or self-test process was running when this handoff was
written.
