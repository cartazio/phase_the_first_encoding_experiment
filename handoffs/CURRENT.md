# Current Operational Handoff

Author: Carter Schonwald

Last verified: 2026-08-06 00:08 EDT

Status: operational recovery note, not canonical authority

Read this first after context compaction. It records the current coordinate,
evidence, and unresolved design questions. Code, Git objects, JSONL records,
corpus manifests, checkpoint contents, and live process state remain the
authority. Recheck them before acting; do not turn this note into folklore.

## Immediate coordinate

- Git root (Windows):
  `C:\Users\carte\Documents\Codex\2026-08-04\plan-i-want-to-fogure-out`
- Git root (WSL):
  `/mnt/c/Users/carte/Documents/Codex/2026-08-04/plan-i-want-to-fogure-out`
- branch: `experiment/phase-scalar-hybrid`
- verified source commit: `7946df32eedbbe5a5a2a5e3760459dbeb419188b`
- remote: `git@github.com:cartazio/phase_the_first_encoding_experiment.git`
- use Ubuntu 26.04 through WSL for repository and filesystem work
- use `uv`; established environment:
  `UV_PROJECT_ENVIRONMENT=/tmp/phase-the-first-venv`
- TensorBoard reads `runs/` and is exposed to Windows at
  `http://localhost:6006`

Do not add, delete, reset, or clean `logs/`, `runs/`, corpus binaries, or
checkpoints merely to quiet Git status. They are local experimental evidence
and intentionally untracked. Historical handoffs remain under `handoffs/` and
`archive/handoffs/`; Git is the history for this stable current pointer.

## Live experiment

The active run is the first long run of the genuinely coupled phase-scalar
language model, after fixing the zero-resultant gradient singularity:

```text
coupled_phase_scalar_lm_v0_schema2_real_gitenberg_math_scifi_wild_l16_p256_r128_h8_s256_b32_seed1847293651_100k_r2
```

Files:

- JSONL: `logs/<run-name>.jsonl`
- PID: `logs/<run-name>.pid`
- stderr/stdout: `logs/<run-name>.stderr`, `logs/<run-name>.stdout`
- TensorBoard: `runs/<run-name>`
- checkpoints: `logs/<run-name>.step-*.pt`

Verified command:

```text
uv run python experiments/language_models/coupled_phase_scalar/run.py
  --steps 100000
  --batch-size 32
  --sequence-length 256
  --seed 1847293651
  --eval-batches 16
  --warmup-steps 500
  --intermediates-per-doubling 3
  --initialization wild
  --corpus data/training_corpora/gitenberg_math_scifi_v1.bin
  --spans data/training_corpora/gitenberg_math_scifi_v1_spans.tsv
  --output logs/<run-name>.jsonl
  --tensorboard-dir runs/<run-name>
```

At the last verification:

- PID file contained `184443`; the process existed
- RTX 3060 utilization 100%, 11,693/12,288 MiB, 64 C, 161 W
- peak allocation recorded by PyTorch: 7,560,118,272 bytes
- stderr contained only the harmless Inductor message
  `Not enough SMs to use max_autotune_gemm mode`
- latest checkpoint was step 2,896, about 464 MiB

Latest trajectory:

| step | train BPB | IID BPB | OOD BPB | grad norm | phase logit RMS | scalar logit RMS |
|---:|---:|---:|---:|---:|---:|---:|
| 1,218 | 2.754 | 2.814 | 2.684 | 0.971 | 0.1146 | 6.786 |
| 1,448 | 2.572 | 2.655 | 2.517 | 0.945 | 0.1413 | 5.943 |
| 1,722 | 2.403 | 2.491 | 2.307 | 1.145 | 0.1823 | 7.162 |
| 2,048 | 2.123 | 2.329 | 2.164 | 1.259 | 0.2039 | 7.628 |
| 2,435 | 2.059 | 2.227 | 2.041 | 0.784 | 0.2307 | 7.785 |
| 2,896 | 2.000 | 2.157 | 1.960 | 0.713 | 0.2409 | 8.400 |

At step 2,896 it had seen 23,724,032 byte targets, used learning rate
`2.996142e-4`, and sustained about 34,303 targets/s. The 100,000-step target is
819.2 million training byte targets, approximately 20.2 targets per parameter.
At unchanged throughput the whole run is about 6.6 hours of training time plus
evaluation/checkpoint overhead.

The curve is healthy so far. Phase-logit RMS grew from roughly 0.007 near
initialization to 0.241, evidence that the phase decoder is participating rather
than remaining inert. It is not yet evidence that phase improves language
modeling: there is no matched vanilla control for this architecture and seed.
Scalar and phase logit RMS have different semantics and should not be compared
as though they shared units.

OOD is consistently easier than IID in this corpus split. Treat that as a
corpus-composition effect until the document populations are inspected; do not
call it extraordinary generalization.

## Model under test

Architecture identity: `coupled_phase_scalar_lm.v0`, schema 2.

- 40,469,633 trainable parameters
- 16 layers
- residual state `S1^256 x R^128`
- 8 attention heads
- context 256 bytes, batch 32
- BF16/compiled PyTorch on RTX 3060
- wild initialization

The input has no learned scalar token embedding. Its phase bank is fixed:

| phase coordinates | count |
|---|---:|
| byte identity | 200 |
| sequence coordinate | 24 |
| document provenance | 24 |
| flags | 8 |

The scalar input starts exactly at zero. A phase coordinate is an angle, not a
real number accidentally named phase. The persistent residual is a product of
unit circles and real coordinates; there is no learned amplitude attached to
each phase coordinate.

Each attention head has two routers:

1. phase router: cosine similarity of phase-coordinate differences;
2. scalar router: ordinary real dot-product similarity.

The phase path orients real payloads by sender phase, aggregates them as complex
vectors, then reads the aggregate in the receiver's local frame as parallel and
transverse components. The block has four typed learned cross-writes:

- phase observation to phase update (`P -> P`)
- scalar observation to phase update (`R -> P`)
- phase observation to scalar update (`P -> R`)
- scalar observation to scalar update (`R -> R`)

Phase residual writes are bounded tangent increments; scalar writes are
additive. Each head retains a six-real interference ledger:

- payload mass
- resultant magnitude
- canceled mass
- coherence
- routing entropy
- log-mean-exp routing-score strength

The shared post-attention observation feeds separate typed phase/scalar SwiGLUs:
phase hidden width 576 and scalar hidden width 288. The decoder combines learned
phase prototypes with a scalar linear readout.

Primary implementation:

- `src/phase_the_first/coupled_attention.py`
- `src/phase_the_first/coupled_language_model.py`
- `src/phase_the_first/coupled_training.py`
- `src/phase_the_first/corpus_sampling.py`
- `src/phase_the_first/training_schedule.py`
- `experiments/language_models/coupled_phase_scalar/run.py`

This is phase-native enough to test the current circuit thesis, but it is not a
pure phase-only model: the real channel is deliberate. It provides retained
mass, signed projections, gates, and scalar computation alongside the toroidal
state.

## Optimization and regularization

Current optimizer behavior:

- AdamW
- Euclidean matrix weights receive decoupled weight decay `0.1`
- biases, normalization gains, learned phase angles, and scalar gain are
  excluded from weight decay
- global gradient norm clipping at 1 with `error_if_nonfinite=True`

This split follows units/manifold semantics: L2 decay on an angle would choose a
privileged branch-cut representative and is therefore wrong for circular
parameters. There is currently no circular entropy, repulsion, uniformity, or
phase-collapse regularizer. Instrument geometry first; add a phase regularizer
only in response to a measured pathology.

The older contribution-adjusted L1/L2 and random-neighbor optimization arms are
not active in this run. They remain historical optimizer experiments, not
ingredients of the current coupled architecture.

## Numerical incident and fix

The first real run used architecture schema 1:

```text
coupled_phase_scalar_lm_v0_real_gitenberg_math_scifi_wild_l16_p256_r128_h8_s256_b32_seed1847293651_100k
```

It was finite through step 76 and poisoned by step 91 while the warmup learning
rate crossed roughly `5e-5`. Inspection showed:

- step-76 model and optimizer tensors finite
- step-91 all 276 floating model tensors corrupted
- step-91 all 552 Adam moment tensors corrupted

The root cause was reproduced independently of learning rate. Exact cancellation
made the complex resultant `(0, 0)`, while the manually implemented norm
`sqrt(real^2 + imag^2)` has a singular derivative there. Autodiff produced NaN
gradients even though the forward value was valid.

Commit `7946df3` replaced that norm with the zero-centered smoothed norm

```text
sqrt(real^2 + imag^2 + epsilon^2) - epsilon
```

using `epsilon = 1e-6`. It is exactly zero at cancellation, has finite zero
gradient there, and approaches ordinary magnitude away from zero. The new law
`test_exactly_canceled_payload_has_finite_ledger_gradients` covers the failure.
Nonfinite gradient clipping now aborts before Adam can poison a checkpoint.
Architecture schema was bumped to 2 so incompatible checkpoints cannot be
silently resumed.

The corrected run crossed step 91 cleanly and remains finite at step 2,896.

Verification at commit `7946df3`:

- Ruff green
- strict Pyright green
- 99 tests passed, 2 skipped, 6 subtests

## Corpus and split identity

The current data is the deterministic combined GITenberg Mathematics and
Science Fiction corpus assembled by
`src/phase_the_first/corpora/training_corpus.py`.

Manifest facts, re-read from
`data/training_corpora/gitenberg_math_scifi_v1_manifest.json`:

- schema: `gitenberg_math_scifi_training_corpus.v1`
- 777 source documents
- 101,996,433 bytes
- 699 train / 39 validation / 39 test documents
- seed `1847293651`
- corpus SHA3-256:
  `969913d0238d9bff8db68b69176bbac791f18502010d9e0208f1ece280f6f080`
- spans SHA3-256:
  `2feb6f41aa0137ad71f8095a3bb0cdfb21f30fcca8578b49c759a9720243dac9`

Split assignment is by ebook ID, preventing alternate-source siblings of one
book from leaking across splits. Distinct sibling bodies are retained;
byte-identical bodies are deduplicated by SHA-256. Mathematics is the primary
shelf label for shelf overlaps.

`partition_corpus` creates guarded IID holdouts inside training books while OOD
validation consists of held-out books. The verified panel contained 3,495 train
segments, 2,796 IID holdout segments, 39 OOD validation documents, and 39 test
documents.

`PackedByteCorpus` stores one shared uint8 corpus tensor. The live
`DocumentRunSampler` has 32 persistent lanes, each traversing consecutive
256-byte windows within one segment. Exhausted lanes draw from a globally
shuffled segment permutation. The permutation, epoch, lane assignments,
cursors, and RNG state are checkpointed, and exact replay has a test. The
random-access sampler is reserved for deterministic evaluation and restores its
state after evaluation.

## Schedule and recovery

Evaluation and checkpointing use powers of two plus three geometrically spaced
intermediate events per doubling. The 100,000-step schedule has 63 events and
always includes the terminal step. Each checkpoint is written atomically and
contains model, optimizer, all RNG state, and full sampler state.

To re-enter:

1. Confirm root, branch, HEAD, and dirty paths.
2. Read the PID file and verify the process with `ps`; TensorBoard's
   active/inactive label is not process evidence.
3. Read the last JSONL records and stderr. Never infer the latest step merely
   from elapsed wall clock.
4. Check that the newest `.pt` matches a checkpoint event and has plausible
   size before any resume.
5. If the process died, diagnose before resuming. The runner supports exact
   checkpoint resume; use the newest known-good schema-2 checkpoint, never the
   poisoned schema-1 step-91 checkpoint.
6. Keep the same corpus and spans hashes for comparison runs.
7. Run Ruff, strict Pyright, and pytest after source changes. Stage source/docs
   intentionally and never sweep in local experiment artifacts.

The first schema-1 checkpoints are preserved as failure evidence. Do not use
them as initialization for the current architecture.

## Scientific interpretation and measurement discipline

- report BPB to roughly three significant digits
- absolute separation below 0.001 BPB is operationally equal
- 0.001--0.01 BPB is small and plausibly seed-sensitive
- one seed is trajectory evidence, not an architecture ranking
- compare targets seen, parameters/FLOPs, validation panels, and wall clock
- training and validation BPB answer different questions
- non-monotone loss alone is not double descent
- seeds are recorded experimental identities, not dates or favorable values to
  search for

BPB is cross-entropy measured in bits per input byte. Lower is better. It is not
perplexity, though byte-level perplexity is `2^BPB`.

The current run asks whether the proposed coupled system trains at useful depth
and scale and whether both channels become active. It does **not** yet isolate
which component helps. The eventual matched controls must preserve sampler,
corpus, split, token targets, schedule, parameter/FLOP budgets, and evaluation
panel.

## Representation-theory thesis and literature boundary

Working hypothesis: a vector of phases realizes a high-dimensional product of
`U(1)` representations. Relative phase performs binding/transport, interference
produces coherence and cancellation, and shallow typed cross-operations can
implement symbolic circuits that a generic real network might otherwise need
depth or width to approximate. Technical text, algebra traces, TeX, and formal
proof corpora are stronger stress tests than fiction alone because exact symbol
identity and binding matter.

Closest known precedents found so far:

- KoPE (2026), Kuramoto-inspired phase/rate state and sender/receiver rotations:
  <https://arxiv.org/abs/2604.07904>
- Olin-Ammentorp and Bazhenov (2022), FHRR vector-symbol residual/attention
  architectures: <https://arxiv.org/abs/2207.08953>
- Gauge Equivariant Transformer (NeurIPS 2021):
  <https://papers.nips.cc/paper/2021/hash/e57c6b956a6521b28495f2886ca0977a-Abstract.html>
- phase encodings for modular arithmetic:
  <https://arxiv.org/abs/2410.03569>
- ByT5 byte modeling: <https://aclanthology.org/2022.tacl-1.17/>
- BLT byte latent modeling: <https://arxiv.org/abs/2412.09871>

Safe claim: this is a new instantiation/composition of established
gauge-equivariant transport, phase binding, interference, and typed message
passing in sequence attention. Do not claim that receiver-frame projection,
complex superposition, or phase similarity is independently novel. No
universality theorem has been established for the current block.

The present product of circles is abelian. A minimal nonabelian extension would
replace scalar phases with group elements and transport using
`h_ij = g_i^-1 g_j`; `S3` is a small finite diagnostic and `SU(2)` a compact
connected one. That is a later experiment, not authorization to complicate the
current run.

## Required future comparisons

After the current run provides a stable trajectory, design these interactively:

1. Matched vanilla learned-byte input with the same coupled backbone where that
   comparison is dimensionally coherent.
2. Fixed phase-only byte identity.
3. Fixed phase identity plus learned scalar semantic channel.
4. Parameter-matched learned two-bank control: tests whether any gain is merely
   extra channels.
5. Frozen random orthogonal identity plus learned semantics: tests exact
   recoverability without circular geometry.
6. Permuted byte-to-phase code and globally rotated phase code: separates code
   identity from phase geometry and checks gauge invariance.

Beyond BPB, evaluate exact equation completion, delimiter closure,
variable-renaming generalization, unseen numeral/identifier combinations,
expression-depth extrapolation, invalid-next-token mass, and robustness to
quantization/pruning. Candidate suites include DeepMind Mathematics, modular
arithmetic/grokking tasks, controlled addition extrapolation, and formal or TeX
corpora. Use identical long-book sampling across representation arms.

## Open questions requiring Carter's interactive judgment

- Does the retained six-real ledger expose the right sufficient statistics, or
  should raw per-router mass/coherence remain separate?
- Should aggregation remain softmax-normalized, or should a future ablation use
  unnormalized gated sums with retained mass? This changes stability and
  semantics and is not a cosmetic flag.
- Are phase/scalar SwiGLUs the right nonlinear closure, or can native group
  products implement the desired circuits more shallowly?
- Which phase coordinates should encode exact byte identity, sequence position,
  document hierarchy/provenance, and flags? These roles must stay type-separated
  even when they share the torus.
- What diagnostics reveal phase collapse, channel aliasing, unused coordinates,
  or excessive tangent growth before inventing circular regularizers?
- What finite-width mathematical evaluator should be trained first to test
  shallow circuit realization rather than generic prose modeling?

Subagent and literature-scout outputs are informational, not authoritative.
Surface concrete proposals to Carter and obtain interactive explicit
authorization before acting on them.

## Natural next actions, not automatic authorization

- Let the schema-2 100k run continue while finite and useful.
- Report logarithmic checkpoints with train/IID/OOD BPB, targets seen,
  throughput, gradient norm, phase/scalar logit RMS, GPU state, and ETA.
- At completion, inspect checkpoint tensors and phase/interference statistics;
  do not rank architectures from this single arm.
- Build a matched control matrix before spending another long-run budget.
- Prepare math/TeX/symbolic datasets with explicit licenses/provenance and
  deterministic split hashes; do not silently change the corpus mid-comparison.
- Keep architecture proposals and observed evidence in separate sections of the
  ledger.

The project is currently making forward progress: the new model compiles, fills
the GPU, survives the previously fatal cancellation point, learns on a real
102 MB mixed corpus, and visibly recruits its phase readout. Whether that phase
machinery is better than a matched real alternative remains deliberately open.
