# Current Operational Handoff

Author: Carter Schonwald

Status: operational recovery note, not canonical authority

This is the first file to read after context compaction. It records where to
look and what was observed, but code, Git objects, JSONL records, and checkpoint
contents remain the evidence. Recheck live state before acting.

## Working coordinate

- Git root (Windows):
  `C:\Users\carte\Documents\Codex\2026-08-04\plan-i-want-to-fogure-out`
- Git root (WSL):
  `/mnt/c/Users/carte/Documents/Codex/2026-08-04/plan-i-want-to-fogure-out`
- branch: `experiment/phase-scalar-hybrid`
- pushed implementation commit: `a6bcb009c2528dbab19f9689777fd4d38fc5cd97`
- remote: `git@github.com:cartazio/phase_the_first_encoding_experiment.git`
- Python commands use `uv`; the established WSL environment is
  `UV_PROJECT_ENVIRONMENT=/tmp/phase-the-first-venv`
- use Ubuntu 26.04 through WSL for repository and filesystem work
- TensorBoard reads `runs/` and is normally exposed to Windows at
  `http://localhost:6006`

Do not add `logs/`, `runs/`, or checkpoints to Git. They are local experimental
evidence and currently appear as untracked files. Do not clean them merely to
make `git status` quiet.

## Current live experiment

The running arm at the time this note was written is **not** a phase model. It is
the vanilla-byte, matched-parameter, eight-layer Qwen-style scaffold with the
new contribution-adjusted smooth-L1 optimization experiment.

Launcher:

`experiments/language_models/qwen3_nano_depth/run_matched_l8_contribution_adjusted_l1.fish`

JSONL:

`logs/qwen3_nano_depth_matched_l8_contribution_adjusted_l1_gradient_ratio_h64_checkpointed_seed5024853525237355514_5k.jsonl`

TensorBoard run:

`runs/qwen3_nano_depth_matched_l8_contribution_adjusted_l1_gradient_ratio_h64_checkpointed_seed5024853525237355514_5k`

Verified start-record identity:

- architecture: `qwen3_nano.embedding_ablation.v0`, schema 1
- embedding: ordinary learned byte table (`vanilla`)
- 8 layers, width 256, 8 query heads, 2 key/value heads
- SwiGLU intermediate width 807
- 6,404,864 parameters
- context 64, batch 256: 16,384 targets/update
- BF16, compiled, RTX 3060
- seed `5024853525237355514`
- 5,000 planned updates; evaluation every 250; checkpoint every 1,000
- 64 IID and 64 OOD validation batches per evaluation
- peak learning rate `3e-4`, 500-step warmup, cosine decay to `3e-5`
- global gradient clipping at norm 1

The source commit is cleanly recorded in the run. The start record also records
a dirty-worktree fingerprint because local experimental artifacts existed; do
not mistake that fingerprint for a source revision.

### Last verified live state

At step 2,500:

| metric | value |
|---|---:|
| train BPB | 2.02015 |
| IID validation BPB | 2.05976 |
| OOD validation BPB | 2.16779 |
| pre-clip gradient norm | 3.37701 |
| measured regularizer/task gradient ratio | 0.09965 |
| training throughput | 152,623 targets/s |

The trajectory is not monotone after regularization turns on: IID BPB was
2.03568 at step 750, 2.06254 at 1,000, 2.14386 at 1,250, 2.13175 at 1,500,
2.10998 at 1,750, 2.09291 at 2,000, 2.07835 at 2,250, and 2.05976 at 2,500.
Let the authorized run continue; the non-monotonic response is information
rather than a reason to erase the arm.

The step-1,000 and step-2,000 checkpoints were verified present at approximately
1.7 GiB each:

`logs/qwen3_nano_depth_matched_l8_contribution_adjusted_l1_gradient_ratio_h64_checkpointed_seed5024853525237355514_5k.step-01000.pt`

`logs/qwen3_nano_depth_matched_l8_contribution_adjusted_l1_gradient_ratio_h64_checkpointed_seed5024853525237355514_5k.step-02000.pt`

Checkpoint writes are atomic (`.tmp` then replace) and serialize the model,
optimizer, sampler RNG, completed step, contribution history, and controller
state. Saving is implemented; loading/resuming these checkpoints is not yet
wired into the runner CLI. Verify later checkpoint files and JSONL checkpoint
events rather than assuming the process reached them.

## Exact experimental update rule

The batch is split into four equal microbatches. The task gradient is

```text
g = (1 / 4) * sum_m g_m
```

For every matrix-weight coordinate, contribution evidence retains opposing
microbatch gradients:

```text
e_i = (1 / 4) * sum_m g_(m,i)^2
```

Each coordinate has a causal 64-update normalized Hamming history. The
implementation uses a circular 64-plane float32 buffer plus exact running
total/cosine/sine tallies; it does not shift the ring buffer. Let `c_i` be the
filtered contribution. The raw smooth-L1 pressure is

```text
r_i = min(1 / (sqrt(c_i) + 1e-4), 1000)
      * w_i / sqrt(w_i^2 + (1e-4)^2)
```

A separate 64-update Hamming controller observes
`log(norm(r) / norm(g))` and adjusts one scalar coefficient toward a pre-Adam
regularizer/task gradient ratio of 0.1. Its log coefficient changes by at most
0.5 per update.

Regularization scale is zero through step 500, ramps linearly during steps
501--999, and is one from step 1,000 onward:

```text
u = g + scale(step) * lambda * r
```

`u` is globally clipped and passed to Adam with betas `(0.9, 0.95)`. The
contribution arm forces AdamW's decoupled weight decay to zero because this
pressure replaces it. The 0.1 target is a **pre-Adam gradient ratio**, not a
ratio of parameter displacement after Adam preconditioning.

The 500-step onset is a conservative time-to-learn choice. Its provenance is
Carter's graph/support-changing Sparsest Ninja work; it is not a canonical dense
optimizer constant.

Primary source:

- `src/phase_the_first/contribution_adjusted_l1.py`
- `experiments/language_models/qwen3_nano_depth/run.py`
- `tests/test_contribution_adjusted_l1.py`
- `tests/test_qwen3_nano_depth.py`

The 64-step history costs about 1.6 GiB for the matrix coordinates in this
model. Removing per-parameter GPU `.item()` synchronization improved observed
training throughput from roughly 117k to 152k targets/s.

## Evidence already obtained

### Depth and width screen

All are 5,000-update vanilla-byte Qwen-style runs using the same recorded seed.
They are trajectory evidence from one root, not population estimates.

| shape | parameters | IID BPB | OOD BPB | throughput |
|---|---:|---:|---:|---:|
| 4L, width 352 | matched near 6.4M | 1.728 | 1.892 | about 273k/s |
| 8L, width 256 | 6.40M | 1.709 | 1.878 | about 226k/s |
| 12L, width 208 | matched near 6.4M | 1.709 | 1.874 | about 163k/s |
| 12L, width 256 | 9.54M | 1.706 | 1.883 | about 147k/s |

The eight-layer shape is the current efficiency choice. The 8L/12L quality
separation is too small to rank under Carter's significance heuristic.

### Gaussian neighbor selection

The completed arm sampled the ordinary Adam update plus three Gaussian-neighbor
candidates every ten updates, with noise scaled to 50 times each tensor's Adam
update RMS. Four probe batches selected a candidate only when improvement was at
least 0.001 BPB.

It accepted eight candidates, all by step 130. At 5,000 it reached approximately
1.709 IID / 1.885 OOD versus the ordinary 8L arm at approximately 1.709 / 1.878.
The early benefit did not survive. This mechanism is random-neighbor population
selection, not a line search.

### Failed and interrupted contribution arms

1. The first value-ratio controller tried to hold
   `lambda * raw_penalty / task_loss` near 0.1. Shrinking weights reduced the
   penalty value, which raised lambda and produced positive feedback. By step
   750 its IID BPB was about 8.01 and its gradient norm was about 733,000. This
   arm was correctly terminated and its JSONL retained.
2. The first 64-history gradient-ratio arm was numerically stable but was
   mistakenly killed at step 1,250. Its IID BPB moved from 2.034 at step 750 to
   2.058 at 1,000 and 2.143 at 1,250 while the ratio approached 0.1. It had no
   checkpoint, so exact state is unrecoverable. Its log remains evidence.

Relevant logs:

- `logs/qwen3_nano_depth_matched_l8_cml_seed5024853525237355514_5k.jsonl`
- `logs/qwen3_nano_depth_matched_l8_contribution_adjusted_l1_gradient_ratio_h64_seed5024853525237355514_5k.jsonl`

“CML” is local historical shorthand, not a canonical method name. New code and
notes use the mechanism's descriptive name.

### Implemented but not yet scientifically run

`src/phase_the_first/line_search.py` implements momentum-free SGD with a finite
discrete search over candidate multiples `{0, 0.5, 1, 2}` of its current center
step, including nonfinite guards. Tests are not experimental evidence.

## Comparison caveat

The ordinary AdamW baseline applies decoupled matrix-weight decay 0.1 and uses
one backward pass. The contribution arm uses four backward passes and zero
decoupled weight decay. Consequently, the present arm tests the whole
optimization mechanism; it is not a clean single-axis comparison of one
regularizer against identical AdamW.

Do not retroactively discard the run for that reason. Record what it tested,
then design a narrower comparison interactively if Carter chooses it.

## Phase architecture state

The current optimization run must not be described as phase-native. The active
phase-scalar hybrid implementation remains under:

- `src/phase_the_first/phase_scalar_hybrid.py`
- `experiments/language_models/phase_scalar_hybrid/`

The Qwen-style embedding ablation in `src/phase_the_first/qwen3_nano.py` has two
input flavors sharing the same real Transformer backbone:

- `vanilla`: learned 256-entry real byte embedding
- `phase`: typed token/sequence/provenance/flag angle banks, sine/cosine lifted
  into the real residual stream

That phase-input arm is a valid representation comparison but is not the desired
fully phase-native layer architecture. The broader architecture ledger is
`notes/architecture_variation_ledger_v2_20260805T102752NYC_46f01fed2b2f.md`.
Treat its proposals as proposals and its recorded results as pointers to logs.

## Measurement discipline

- report BPB to about three significant digits
- absolute separation below 0.001 BPB is operationally equal
- 0.001--0.01 BPB is small and plausibly seed-sensitive
- separation above 0.01 BPB can be interesting, but one seed still does not
  establish an architecture rank
- compare targets seen, parameter/FLOP budgets, validation panel, and wall clock
- training loss and validation loss answer different questions
- do not call a curve double descent merely because it is non-monotone
- seeds are experimental identities to record, not dates or designs to optimize

## Re-entry procedure

1. Confirm the Git root, branch, commit, and dirty paths.
2. Check whether the live Python process still exists; do not infer process state
   from TensorBoard's `ACTIVE`/`INACTIVE` label.
3. Read the final JSONL measurement/checkpoint/complete records and list exact
   checkpoint sizes.
4. Verify claims against source before modifying code.
5. Run `uv run ruff check`, `uv run pyright`, and `uv run pytest -q` after source
   changes. Commit source/docs separately from experimental artifacts and push
   over SSH.
6. Keep subagent outputs informational. Surface their concrete proposal and get
   Carter's explicit interactive authorization before any action based on it.

The pushed implementation commit passed Ruff, Pyright, and the test suite (66
passed, 1 skipped) before this run began. Re-run gates if the source commit
changes; do not project that result onto later edits.

## Natural next decisions, not automatic actions

- Interpret the completed 5k contribution trajectory and checkpoint contents.
- Decide interactively whether to add checkpoint resume loading.
- Decide whether the next optimizer comparison isolates weight decay/backward
  count or intentionally tests whole mechanisms.
- Return to the Qwen-style vanilla-versus-phase input comparison and then the
  genuinely phase-native hybrid layers.
- Keep the fixed corpus/split hashes and validation panel visible in every run.

Historical handoffs remain under `archive/handoffs/` and `handoffs/`. Git is the
history for this stable current pointer; do not create timestamped copies merely
to record another edit.
