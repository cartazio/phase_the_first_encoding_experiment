# Experiment TODO Queue

Author: Carter Schonwald

This is the durable operational queue for the current experiment program.
Proceed in order unless Carter explicitly reprioritizes it. Update checkboxes and
the execution log whenever work starts, changes, blocks, or completes. Notes and
handoffs may propose work, but they do not silently modify this queue.

Status vocabulary: `ACTIVE`, `PENDING`, `BLOCKED`, `COMPLETE`, `KILLED`.

## 0. Thin local checkpoint trajectories — COMPLETE

Carter explicitly reprioritized checkpoint-retention maintenance on 2026-08-16.
For each logical run, retain the latest checkpoint at or below every power-of-ten
training-step milestone plus the terminal checkpoint. When no terminal artifact
exists, retain the highest numbered checkpoint as the interrupted run's final
available state. Preserve standalone checkpoints without trajectory siblings.

- [x] Inventory the current `.pt` population under `runs/` and `logs/`.
- [x] Verify that no active process is writing repository checkpoints.
- [x] Publish content-hashed manifest `6313a5aea726` before deletion.
- [x] Delete only manifest-listed intermediate trajectory checkpoints.
- [x] Reconcile retained and deleted counts and bytes after deletion.

2026-08-16 completion: manifest `6313a5aea726` partitioned 1,060
checkpoints across 35 logical trajectories. The manifest-driven pass rehashed
and removed exactly 894 numbered intermediates totaling 206,047,811,288 bytes
(191.90 GiB). It retained 166 checkpoints totaling 32,366,988,374 bytes
(30.14 GiB), then rehashed every survivor. Completion receipt
`5a9fa22a06b8` records the reconciled result. No directories, standalone
checkpoints, Git objects, experiments, or processes were removed or changed.

## 0a. Reproducible execution substrate — ACTIVE

Carter reprioritized this applied-mathematics/CS instrument work ahead of new
executions on 2026-08-16. Reproducibility is the result-admission boundary;
software architecture is useful only insofar as it makes the science faster and
more trustworthy. Historical APIs and checkpoint layouts need no compatibility.

- [ ] Enforce capture of the executing checkout's current Git commit, ref state,
      staged, unstaged, and untracked state across every active entrypoint;
      GF257 v2 now passes this gate.
- [ ] Enforce an explicit content-hashed causal source closure across every
      active entrypoint; GF257 v2 now publishes and bundles its complete closure.
- [ ] Migrate active formats to the explicit `evidence_snapshot` versus
      `resume_checkpoint` type distinction; GF257 v2 uses the former.
- [x] Make the local custom-Torch workflow hash-gated and non-building when the
      admitted wheel/environment already matches.
- [x] Migrate active execution from the custom Torch fork to official 2.15
      nightlies at or after `2.15.0.dev20260818`, retaining the exact compiled
      gradient regression as the semantic admission gate.
- [x] Make repository verification non-mutating and cover active code, tests,
      launchers, and scripts.
- [x] Demonstrate same-input replay with an exact witness or a declared
      numerical equivalence rule before admitting a new result.

Dirty execution is admissible only when the complete relevant source closure,
including untracked causal files, is preserved and hashed. A dirty-state digest
alone is not reconstructive evidence. The GF257 exact vertical slice now passes;
other active entrypoints receive no new execution until migrated or retired.

2026-08-16 implementation state: the forward-only stdlib evidence package now
captures full local `HEAD`, branch/detached state, exact NUL-delimited status
including untracked paths, tracked binary-patch digest, explicit source closure,
runtime/invocation identity, and checkpoint-publication Git/source identity. Its
format type separates `evidence_snapshot` from `resume_checkpoint`. The shared
artifact layer owns canonical JSON, content-addressed filenames, atomic writes,
source snapshots, deterministic ZIPs, bounded safe reads, and inverse payload
validation. Ruff, formatter, strict Pyright, and the focused witnesses pass.

The custom-Torch verifier now has an `--admitted-local` path that performs no
UV synchronization, build, installation, Torch import, or CUDA initialization.
It binds the manifest, `pyproject.toml`, `uv.lock`, local wheel SHA-256/SHA3 and
ZIP contents, installed `direct_url.json`, embedded Torch commit/version/CUDA,
Triton version, and every installed file covered by the admitted wheel's
`RECORD`. The 2026-08-16 witness passed for all 12,404 hashed entries
(1,992,988,398 installed bytes); three synthetic identity/disagreement/drift
tests pass. Its path-independent admission digest is `ba4c9511eccb`.
The UV source checkout cache is not an admission dependency.

On 2026-08-18, future active execution moved to the official PyTorch nightly
range `>=2.15.0.dev20260818,<2.16.0.dev0` through an explicit CUDA 13.2 wheel
index. The installed `2.15.0.dev20260818+cu132` wheel reports nightly Git
`e0474491d782a73b73cf132f732a8513b3c9f49d`. The exact upstream
noncontiguous-reshape Inductor regression checked all three eager/compiled
gradients on the RTX 3060 with maximum absolute error `4.8828125e-4`. The old
custom-wheel manifest and byte verifier remain unchanged for historical replay.

GF257 v2 is the first complete vertical slice. Fresh result `55f8cdaab6ab`
(execution `0f181bb8d231`) and linked replay `d22f5dae8f7f` (execution
`f767277cad90`) each pass header, individual-source, deterministic-bundle,
toolchain, and regeneration verification. Regeneration imports the reconstructed
bundle source rather than today's checkout. The replay's parent is the complete
original digest and its exact scientific identity is `29c6ab501cb0`; timings and
execution identities are intentionally outside that identity.

Repository verification is now one strict, non-grandfathered gate over `src/`,
`experiments/`, `tests/`, and `scripts/`: Ruff lint, Ruff formatting, strict
Pyright, and the complete pytest suite. The 2026-08-16 witness passed all four
lanes with 219 tests in 41.98 seconds. A full Git witness taken before and after
the run had unchanged status digest `d1bacee4ad5b` and tracked-patch digest
`70df400298c4`; tests use external scratch/bytecode paths and do not mutate the
checkout. All 54 previously unformatted Python files were formatted rather than
encoded as permanent exceptions.

## 0b. Unit-complex-vector phase-layer refactor — ACTIVE

Carter reprioritized this refactor after the official Torch nightly migration
on 2026-08-18. The persistent state is now selected: one globally unit-normalized
vector in native complex Cartesian coordinates. Positive radial scale is
discarded; global complex phase remains observable. This is the complex sphere
`S^(2d-1)`, not the coordinatewise torus `(S^1)^d` and not the projective quotient
`CP^(d-1)`. Layer arithmetic occurs in ambient `C^d`; any nonunitary map or
residual sum returns to the sphere by an explicit global normalization.

- [x] Verify the public TurboQuant mechanism against the paper abstract and
      TurboVec explanation: normalize, shared random rotation, concentrated
      Beta coordinate law, then independent scalar operations.
- [x] Replace the withdrawn synthetic residual timing with the actual model-math
      benchmark: one three-layer phase-coupled block stack, 18 complex
      projections, Hermitian attention, phase coupling, radial/phase MLP,
      residuals, final normalization/gauge, backward, clipping, and AdamW.
      Native complex is `1.373x` paired-real in eager and `1.202x` in compiled
      mean throughput across three fresh roots.
- [x] Read and record the exact rotation construction. TurboQuant v1 samples a
      dense real orthogonal matrix by iid-normal QR. TurboVec's historical dense
      implementation used seeded ChaCha8 Gaussian entries, nonpivoted QR,
      diagonal-sign correction, and f32 storage; current TurboVec instead uses
      two permutation/sign/block-Hadamard rounds. The complex-sphere analogue
      uses complex-Gaussian QR with diagonal-phase correction.
- [x] Run code reachability. The cumulative hierarchical suite is live from
      multiple language-model entrypoints; `polar_cone_and_angle` is a separate
      live experiment. Therefore add the unit-vector path before migrating or
      deleting either existing polar representation.
- [ ] Split reusable state, geometry, linear, attention, MLP, norm, and block
      machinery out of the 1,828-line `polar_cone_and_angle/run.py`; leave
      corpus, training, checkpoint, and CLI mechanics in an experiment harness.
- [x] Implement the native-complex unit-vector contract, positive-scale erasure,
      CUDA device-side finite/nonzero assertion, shared fixed unitary rotation,
      complex-linear retraction, and ambient residual-addition/retraction
      properties. Compiled valid and zero probes passed on the RTX 3060; zero
      terminates the disposable process with `cudaErrorAssert`.
- [x] Add a distinct `unit_complex` attention/MLP/block transport to the live
      hierarchical model without mutating the radius-carrying polar path. Each
      layer applies its fixed shared unitary, Hermitian attention with optional
      character-relative value rotation, and a complex gated MLP; both residual
      sums globally renormalize. The decoder receives no magnitude channel.
- [ ] Replace the mistakenly raw `ambient_complex` policy with a log-scaled
      complex state `z = exp(s) u`, `||u||_2 = 1`. Implement stable max-factored
      addition, linear maps, sigmoid logits/gates, value aggregation, residuals,
      and a canonical zero at `s = -inf`; do not confuse this representation
      with a log-normal distribution hypothesis.
- [ ] Prove algebraic equivalence to ordinary complex arithmetic over a wide
      safe range, plus finite behavior beyond raw `complex64` exponent range.
      Exact cancellation must yield canonical zero in the log-scaled arm; the
      unit arm must still device-fault if asked to normalize that zero.
- [ ] Instrument the matched unit/log-scaled treatments at token entry,
      post-attention, and post-MLP boundaries. Record log scale, sigmoid
      saturation, invalid counts, loss/gradient statistics, and throughput.
- [ ] Run the small matched unit-versus-log-scaled layer experiment with
      identical mathematical operators, parameters, initialization, inputs,
      training exposure, and decoder semantics.
- [ ] Treat learned/derived output gain and separate scalar cross-write as later
      extensions; the first persistent state remains unit norm.
- [ ] Build a small matched layer experiment holding work, parameters, and
      training exposure fixed; measure norm behavior, coordinate distribution,
      information/gradient flow, loss, and throughput.
- [ ] Keep the coprime/factor-order GPU bank-orbit microbenchmark separate and
      run it only as a controlled systems follow-up after the layer map exists.

## 1. Grapheme classification with byte emission — COMPLETE

Goal: UTF-8 corpus bytes remain the exact payload. Extended grapheme clusters
only determine semantic class-run boundaries.

- [x] Verify normalized corpus bodies are already UTF-8.
- [x] Implement strict UTF-8 extended-grapheme segmentation.
- [x] Return grapheme and maximal same-class run spans as original byte offsets.
- [x] Test combining marks, ZWJ emoji, flags, CRLF, invalid UTF-8, and exact byte
      reconstruction.
- [x] Retract the misplaced data-library implementation non-destructively
      (`72e3bcd` reverts `445056f`).
- [x] Implement the neutral transducer in the phase model-design library.
- [x] Verify the model-owned library with the existing Unicode property tests.
- [x] Keep traversal, batching, persistence, caching, and model encoding outside
      the library transform.

Non-goals: no grapheme vocabulary, no corpus re-encoding, no model-specific
phase coordinates, no mandatory generated artifact, and no inherited `k=8`
packet encoding.

## 2. Retire stale CP1252 code and launch paths — COMPLETE

- [x] Inventory executable CP1252 dependencies separately from historical notes
      and preserved result descriptions.
- [x] Identify launchers that reference deleted
      `data/phase_prime_inputs_v1` artifacts.
- [x] Migrate live consumers to the shared UTF-8 class-run library operation;
      each caller may stream or persist according to its own economics.
- [x] Retire launchers for treatments that are no longer planned.
- [x] Remove duplicated phase-repo CP1252 classification after consumer parity
      tests pass; do not replace it with mandatory storage infrastructure.
- [x] Preserve historical manifests/results verbatim unless explicitly migrated.
- [x] Run focused tests, full verification, and missing-path launch preflights.

## 3. Recurrence and factorization tests — PENDING REPRODUCIBILITY GATE

### 3a. Shared-versus-unshared latent-carry calculator

- [x] Locate and verify the current shared calculator treatment and result.
- [x] Add an unshared-per-position memorization control.
- [x] Match or explicitly separate train exposure, mutable state, and parameter-sharing pattern.
- [x] Train on the declared width range and evaluate unseen widths.
- [x] Report in-range fit and out-of-range generalization separately.
- [x] Add balanced local-exposure and transported/reused-cell controls.
- [x] Run multiple new root instances.
- [x] Explain mechanisms and mismatches to Carter before revising conclusions.

### 3b. Factored complex Fourier transform

- [x] Specify a radix-2 butterfly recurrence independently of the calculator.
- [x] Keep analytic versus learned twiddle schedules, complex versus paired-real
      storage, and shared versus stage-specific cells as separate axes.
- [x] Train on declared small transform lengths and execute additional stages at
      unseen lengths.
- [x] Add exposure-balanced, transported-cell, and unshared-stage controls.
- [x] Check direct-transform agreement, inverse, Parseval, convolution, and
      stagewise error growth.
- [x] Run recorded-root comparisons when available and multiple fresh roots.

### 3c. Exact radix-2 GF257 NTT

- [x] Implement an exact CPU reference through length 256 before any CUDA work.
- [x] Verify primitive-root, stage-factorization, exact inverse, and convolution
      identities externally against direct definitions.
- [x] Mirror the shared, transported, and stage-specific recurrence controls
      without importing floating-point error into the conclusion.
- [ ] Run multiple fresh-root learned instances when learning is present.
- [x] Keep factorization-structure evidence separate from item 5 hardware feasibility.

Current execution order is item 3 through Carter review, then item 4. The
corrected item-4 instrument may be preserved in Git but must not be executed or
tuned while item 3 is active.

## 4. Typed six-of-64 program recovery — PAUSED AFTER INSTRUMENTATION

- [x] Specify 64 legal typed atoms and a six-atom teacher word.
- [x] Include nuisance atoms, gauge-equivalent duplicates, and illegal-signature
      sentinels.
- [x] Install matched controls: typed dense, group shrinkage, random birth/death,
      scalar CML, paired-real realization, and matched MLP.
- [x] Train through depth 8 and evaluate composition through depth 64 or beyond.
- [ ] Define arm-correct support/reconstruction metrics and remeasure physical
      sparsity, identity, illegal selection, and extrapolation.
- [x] Replace stale-incumbent admission with equal-training paired branches.
- [x] Score birth probes in the actual one-for-one replacement context.
- [x] Give typed and random proposals the same rejected-swap memory.
- [x] Add an exhaustive event-local one-swap attribution diagnostic.
- [x] Separate adaptive admission data from untouched final evaluation and pair
      fixed-depth panels by initial state.
- [x] Count branch updates, retained updates, candidate trials, birth VJPs,
      deletion interventions, target queries, and target exposures.
- [x] Commit the corrected experiment implementation; keep it dormant.
- [ ] Replay each preserved suspicious root set with the corrected treatment.
- [ ] Run multiple fresh-root corrected instances.
- [ ] Explain mechanisms and mismatches to Carter before changing conclusions.
- [ ] Measure sample efficiency.
- [x] Run exploratory calibration.
- [ ] Freeze and run a confirmatory multi-seed follow-up.

## 5. Minimal GF257 CUDA feasibility screen — PENDING

- [ ] Inventory existing finite-field micro sources and verified identities.
- [ ] Implement or reuse GF257 shear, cubic shear, affine/cubic permutation,
      character materialization, and a fused block.
- [ ] Compare matched wrapped FP32, paired-real/complex64, and comparable BF16
      paths.
- [ ] Verify exact identities before benchmarking performance.
- [ ] Measure bytes moved, occupancy, launch count, achieved bandwidth, and
      end-to-end latency.
- [ ] Kill production-kernel work unless the fused mechanism earns it.

## 6. Fixed exact-carrier language-model micro — PENDING

- [ ] Freeze corpus partitions, sampler stream, optimizer stream, parameter/state
      budget, and evaluation cadence.
- [ ] Run baseline, identity carrier, affine carrier, keyed cubic carrier, and
      support-matched control with the group operation destroyed.
- [ ] Measure BPB trajectory, throughput, memory, contribution RMS, character
      use, and OOD behavior.
- [ ] Preserve exact prompt bytes, sampling configuration/root, and raw
      completions; judge completion coherence alongside held-out BPB.
- [ ] State the density denominator and include decoder, routing, and
      representation-transfer costs in its resource budget.
- [ ] Change one mechanism at a time and publish complete trajectories.
- [ ] Promote only if the exact carrier earns its memory and compute.

## 7. Generated-state cleanup — COMPLETE

- [x] Delete obsolete `data/phase_prime_inputs_v1` semantic-index cache.
- [x] Delete unused reproducible `data/qwen3_pretrained_inputs_v1` treatment.
- [x] Keep `tmp/` as ignored machine-local scratch rather than Git source.
- [x] Remove the unneeded `root257_resultant_haskell/` oracle.

## 8. Later promotions — PENDING

- [x] Move shared FFT butterfly and exact GF257 NTT recurrence tests into item 3.
- [ ] Transported spectral flow after prerequisite mechanism gates.
- [ ] Static learned exact-operator bank.
- [ ] Token-dependent routing only after static selection succeeds.
- [ ] Multiplication, division, and longer recurrent procedures after the
      calculator control.

## Completed infrastructure

- [x] Publish training-data scripts at
      `https://github.com/cartazio/corpus_training_data_scripts`.
- [x] Configure HTTPS fetch and SSH push remotes.
- [x] Register the project in `C:\Users\carte\.agent\registry.toml`.

## Execution log

- 2026-08-18: Corrected “log normals” to Carter's intended log-scale
  coefficient encoding, not a log-normal distribution hypothesis. Removed the
  mistakenly raw ambient transport surface. Added canonical-zero log-scaled
  complex vectors, max-factored stable addition, log-scale-preserving complex
  linear maps, and overflow-free signed log-scaled sigmoid evaluation. Exact
  cancellation yields `log_scale=-inf` with canonical first-basis direction;
  the unit arm retains device-fault semantics for normalization of zero. The
  unit-complex block now uses masked sigmoid rather than softmax attention.
  Repository-wide Ruff lint/format, strict Pyright, and all 260 tests passed in
  32.64 seconds with unchanged Git status and patch witnesses.

- 2026-08-18: Added the native-complex unit-vector state and explicit
  `unit_complex` hierarchical backbone. One global feature-axis norm is
  persistent; positive scale is erased and global phase is retained. Compiled
  CUDA normalization asserts finite/nonzero norms on device. The RTX 3060 valid
  probe preserved unit norm and the disposable zero probe terminated with
  `cudaErrorAssert`. Native-complex fixed-unitary, attention, rotated-value,
  gated-MLP, two-residual, decoder, loss, and gradient properties pass. The
  repository-wide non-mutating gate passed Ruff lint/format, strict Pyright, and
  253 tests in 42.48 seconds.

- 2026-08-18: Result `63c4775680ca` measured the actual three-layer
  phase-coupled block under eager/compiled crossed with native-complex/paired-
  real projection execution. Native/paired mean throughput was `1.373x` eager
  and `1.202x` compiled across three fresh roots. The older synthetic residual
  hashes `772f5f01ce75`, `ecd42146a70d`, and `a90f1ddbe75b` are preserved failed
  diagnostics, not model-math measurements. Unit-complex normalization now uses
  a compiled CUDA device-side finite/nonzero assertion. The valid RTX 3060 probe
  preserved unit norm; the zero probe terminated its disposable process with
  `cudaErrorAssert` and the declared invariant message.

- 2026-08-15: Item 3c treatment specified before implementation. `GF(257)`
  uses primitive generator `3`, exact direct definitions, and an iterative
  radix-2 factorization through length 256. Exact field system identification
  learns the local two-by-two butterfly from stage observations at lengths
  2–16; analytic, shared, prefix-stage, cyclic seen-stage-balanced, and
  transported-storage arms execute lengths 2–256. Prefix and balanced held-out
  cores use separate fresh random invertible roots and receive zero
  observations. The reusable exact transform library, treatment library, thin
  artifact runner, independent regenerating verifier, and 20 focused
  algebra/control tests now pass Ruff and strict Pyright. Exact factorization
  agrees with the independent quadratic NTT at every radix-2 length through
  256; inverse, direct cyclic convolution, arbitrary-bank inverse, root order,
  identification exposure, and first-untouched-stage localization pass. This
  is CPU factorization-structure work, not item-5 CUDA evidence. Superseding v2
  evidence and exact replay were published and verified on 2026-08-16 as part
  of the reproducibility vertical slice (`55f8cdaab6ab`, `d22f5dae8f7f`).

- 2026-08-15: Item 3b completed through Carter review from clean pushed commit
  `c4e1c55`. Three paired v2 replays of the motivating v1 roots and three fresh
  v2 instances all passed independent selected/final checkpoint semantic
  recomputation, bundle/source hashes, fresh-or-replayed root provenance, and
  start/result identity. Selected shared cores executed four held-out stages
  with length-256 complex128-reference error `1.47e-7` to `1.72e-7`; untied
  banks remained accurate through trained stage three and jumped to `0.929` to
  `1.003` exactly at untouched stage four. Paired stage-four errors reproduced
  exactly. Complex128 direct and factored definitions agree around `4e-14`;
  complex64 factorization sits near `1.9e-7`. Higher-precision training targets
  explain most paired v1-to-v2 improvement; training-loss selection separately
  protects new roots from fixed-rate Adam tail excursions. The supported claim
  is reuse of one learned butterfly under an analytic twiddle/topology definition, not
  learned twiddles, topology, or a generic Fourier learner. Item 3c is next.

- 2026-08-15: Item 3b v1 ran three fresh-root full instances from clean pushed
  commit `60e6f74`; every bundle and restored-checkpoint evaluation verified.
  Shared cores executed four held-out stages, while both untied banks jumped to
  order-one error exactly at their first untouched random stage. Cross-run
  diagnosis found fixed-rate Adam had reached `~4.5e-13` training loss in every
  shared arm but wandered before two final checkpoints, and the complex64 dense
  DFT imposed a `~2.4e-5` length-256 oracle floor. Carter received the results
  and proposed repair before the plan changed. The v2 instrument now preserves
  training-loss-selected and final states/evaluations and uses a complex128
  external DFT; 23 focused property tests, Ruff, strict Pyright, CLI preflights, and v1
  summarizer compatibility pass. This pre-execution entry is superseded by the
  completed v2 evidence above.

- 2026-08-14: Item 3b instrument implemented. The model library supplies exact,
  shared, stagewise, cyclic-seen-stage, and transported radix-2 mechanisms; the
  experiment library owns split-root panels, training, accounting, and forward,
  inverse, Parseval, direct-convolution, and stagewise metrics. The thin runner
  writes start/checkpoint/result/source/bundle artifacts, and the independent
  verifier recomputes checkpoint semantics. Exact identities through length 256 and
  the zero-gradient held-out-stage boundary pass 21 focused tests; the expanded
  calculator/Fourier verification set passes 40 tests. No learned Fourier run
  has started.

- 2026-08-14: Item 3b treatment specified before implementation. Native-complex
  storage and analytic twiddles are fixed for the first treatment; only the
  two-by-two butterfly core is learned. Lengths 2–16 train four logical stages;
  lengths 32–256 are held out. Exact, shared, prefix-stage, seen-stage-balanced,
  and transported-storage arms remain distinct. No independent arm may expose
  physical stages four through seven during training.

- 2026-08-14: Item 3a redo completed through Carter review from pushed commit
  `90b0d69`. The historical-root replay and three fresh-root executions all
  passed independent bundle/checkpoint/source verification. Shared,
  balanced-independent, balanced-cloned, and transported arms were exact on all
  65,536 width-8 pairs and all 4,096 sampled width-30 pairs in every run. The
  prefix-only bank reached 816–1,912 width-8 pairs and zero width-30 pairs.
  Balanced exposure trained every one of 30 physical cells, so it diagnoses the
  old missing-exposure attribution but is not unseen-position extrapolation.
  Sharing earned a finite-description/reuse claim: 16 versus 480 parameters,
  336 versus 10,080 whole-target queries per step, and direct application to
  newly instantiated positions. Item 3b is next; held-out stages must remain
  physically unexposed.

- 2026-08-14: Queue recovered verbatim from pre-compaction Codex task history.
- 2026-08-14: Item 1 is complete as a library operation. A mandatory generated
  artifact/schema was an app-brained requirement and has been removed; consumer
  migration belongs to item 2.
- 2026-08-14: Ownership corrected again: tokenization is a model-design choice,
  not a corpus-data-library concern. The misplaced training-data commit was
  reverted as `72e3bcd`; the neutral transducer now lives in the phase monolib
  and passes six focused Unicode property tests.
- 2026-08-14: Historical compact-support `k=8` recorded as a benchmark setting,
  not an architecture requirement.
- 2026-08-14: Item 2 started. The model-side semantic-coordinate adapter now
  derives per-byte class facts from strict UTF-8 grapheme runs; focused Unicode
  parser/index tests pass. The exact causal-prefix smoke was repaired to use a
  deterministic single-thread execution context after identical inputs exposed
  parallel CPU numerical jitter.
- 2026-08-14: Item 2 complete. Live model consumers and compact-support packet
  tools use the model-owned UTF-8 grapheme class-run operation; the misleading
  `ByteClassPhase` interface and duplicated CP1252 classifier are gone. Four
  completed-treatment launchers pinned to the deleted CP1252 index were removed
  while historical notes/results stayed byte-for-byte untouched. Verification:
  Ruff clean, Pyright 0 errors, pytest 84 passed, semantic structure/index,
  deterministic 11-block causality, packet statistics, and zero-update packet-LM
  construction smokes passed. The Gitenberg source-decoding fallback and the
  separate historical Qwen prepared-treatment codec are not this classifier.
- 2026-08-14: `AGENTS.md`, `CLANKER_HYGIENE.md`, and `REBOOT.md` wired to this
  canonical queue by reference; task bodies remain single-sourced here.
- 2026-08-14: Item 7 complete. Repository `tmp/` is explicitly ignored as
  machine-local scratch; Carter removed the unneeded Haskell oracle.
- 2026-08-14: Item 3 active. The preserved shared latent-carry result and
  checkpoint were found; the checkpoint rehashed exactly to
  `56f43b4ed0b16066baeb7e9e4fa59f501720cb29e6b5c0a41b5a9dd0d829c13b`.
  The matched positionwise control, comparison runner, restricted checkpoint
  reload, and nine focused tests are implemented. Ruff and strict Pyright pass.
  The run has not started. Its full-width OS-CSPRNG root is
  `ba2fcca42dce9d0206d7b535a074b5d02631bbf53d94e14e8a719cb2d54d5669`;
  initialization and evaluation streams are domain-separated SHA3 derivations.
- 2026-08-14: Item 3 complete from clean pushed commit `7a59aca`. Both arms fit
  every width-2/3/4 training pair. The 16-parameter shared cell was exact on all
  65,536 width-8 pairs and all 4,096 samples at each of widths 9, 16, and 30.
  The 480-parameter positionwise bank reached only 816/65,536, 17/4,096,
  1/4,096, and 0/4,096 respectively. Restricted checkpoint loading passed;
  independent SHA3 checks matched every artifact filename. Shared recurrence
  earned promotion to later calculator procedures. The result, checkpoint, and
  source-union-output bundle hashes begin `c022b85ecc98`, `a8e127e16e96`, and
  `72e9dbaf5b0b`.
- 2026-08-14: Item 4 active. A model-library substrate now defines 64 legal
  two-coordinate typed operator blocks across six read/write families, a
  noncommutative ordered six-atom teacher word, one rotated-basis alias per
  teacher class, nuisance atoms, and eight separate illegal-signature
  sentinels. Illegal atoms fail before execution. The full-width OS-CSPRNG root
  is `c2b5342bfeababa188772043970788c9e1e95e404ae2449e13746fbb7fa7ab1d`.
  Ruff, strict Pyright, and seven dictionary/signature/gauge/recurrence property tests
  pass. Controllers and recovery measurements have not run.
- 2026-08-14: Item 4 common evaluation substrate added. Initial states, depths,
  and target noise use independent named SHA3-derived streams; enabling noise
  cannot shift examples or depth assignments. Equivalence-aware support metrics
  credit one declared rotated-basis alias, but penalize redundant aliases and
  illegal sentinels. Ruff, strict Pyright, and 10 focused tests pass. No
  controller result exists yet.
- 2026-08-14: RNG initialization procedure corrected. New executions elect fresh named
  256-bit roots from OS CSPRNG entropy and log roots plus provenance. Training
  and initialization are separated from evaluation, diagnostics, proposals,
  and other uses. The Fourier comparison runner no longer contains a default
  root; it elects distinct training/evaluation roots on each launch and writes
  them to a durable start record before training. Historical result
  `c022b85ecc98` remains unchanged under its actual single-root execution. RNG library
  and affected experiment gates: Ruff clean, Pyright zero, 26 tests passed.
- 2026-08-14: Carter proposed factored Fourier transforms as recurrence tests.
  Preserve shared FFT butterflies and exact radix-2 GF257 NTT through length
  256 as a later calculator family; do not fold them into typed CML recovery.
- 2026-08-14: Item 4 common execution boundary implemented. Six declared family
  slots now enforce order and read/write ownership. The hard word has one
  coherent two-scalar block per slot; the dense word exposes all 64 legal
  blocks without pretending its top-six report is sparse allocation. The model
  library contains no controller policy. Ruff and strict Pyright pass; 15
  focused tests pass. No recovery run has started.
- 2026-08-14: Item 4 typed intervention primitives implemented. The typed
  controller physically carries six two-coordinate blocks, scans dormant
  recipes with exact per-example zero-gate gradients, measures retirement by
  actual identity replacement, and gives births protected probation. Its random
  control changes proposal selection only. A separate twelve-scalar model can
  split atoms and expose illegal sentinels; the matched recurrent MLP has the
  dense arm's exact 128-scalar budget. Ruff and strict Pyright pass; 21 focused
  tests pass. Scalar population evolution and group shrinkage remain pending.
- 2026-08-14: Item 4 scalar population and continuous controls implemented.
  Scalar CML carries twelve physical coordinate keys, four-event
  mean-per-example contribution histories, Adam rows, bounded exact birth
  probes, newborn protection, and explicit churn/work counters. Dense Adam,
  dense radial block shrinkage, and the generic recurrent MLP use the common
  endpoint task; dense typed and MLP allocations are exactly 128 scalars. Ruff
  and strict Pyright pass; 24 focused tests pass. The alternate paired-real/view
  control and clean-commit runner remain; no recovery measurement exists yet.
- 2026-08-14: Item 4 matched controls complete at the implementation/property-test
  level. The physical typed execution is paired-real; its same-budget
  native-complex parameter view matches forward and VJP bitwise and one SGD
  update within `1e-19` absolute / `2e-16` relative tolerance. The observed
  maximum optimizer-step difference was `5.421010862427522e-20`. All 25 focused
  tests pass with Ruff and strict Pyright clean. No controller has yet produced
  a recovery result; the next gate is the clean-commit exploratory runner.
- 2026-08-14: Item 4 exploratory runner implemented but not executed. It gates
  on a clean tracked commit, writes eleven named fresh-entropy roots to a start
  artifact before data/training, compares all six arms, reports normalized as
  well as raw depth-64/128 error, records controller/resource accounting, and
  writes a restricted-load checkpoint plus source-union-output bundle. Ruff,
  strict Pyright, and CLI help pass. This calibration cannot itself satisfy the
  frozen multi-seed confirmation gate.
- 2026-08-14: Item 4 first calibration completed from clean pushed commit
  `81cf88c` and independently verified with committed verifier `200e041`.
  Typed CML recovered five of six classes (`F1=0.8333`, zero illegal), versus
  random `0.3333`, scalar `0.5556` with one illegal and one redundant fragment,
  and dense/group `0.5`. No arm recovered exact support; the base gate failed.
  Typed depth-64 normalized MSE was `0.1047` versus `0.4154` random, `0.2907`
  scalar, and about `2.5e-4` dense/group. Result/checkpoint/bundle hashes begin
  `28c21e2a90f6`, `503f742c006c`, and `9dac8d89d81e`. Next repair the
  zero-deletion proposal score and calibrate group shrinkage before freezing a
  ten-seed follow-up; sample efficiency remains unmeasured.
- 2026-08-14: Item 4 controller ranking repaired after the first calibration.
  Typed events now rank signed identity-deletion deltas across families, then
  exact zero-gate birth RMS only within the selected family; both facts are
  recorded separately. This removes the `1e13` zero-denominator ratios and
  reduces scans from 58 to at most 15 candidates per event. The runner exposes
  group shrinkage explicitly. Ruff and strict Pyright pass; 26 focused tests
  pass. Next clean wind tunnel: 12 sparse events and `lambda=0.01`.
- 2026-08-14: Item 4 second calibration completed from clean pushed commit
  `ef827eb` and independently verified. Group shrinkage `lambda=0.01` ranked
  all six teacher classes first with lower validation and fixed-depth error than
  dense Adam, but later inspection found 55 of 64 blocks remained nonzero.
  Typed recovery remained at five of six (`F1=0.8333`)
  but its repaired evidence stayed finite and used 83 probes. The final six
  events repeatedly proposed replacements for a correct family after rejection
  while an incorrect family survived. Add and property-test post-rejection family
  cooldown before a third exploratory calibration; confirmation and sample
  efficiency remain pending.
- 2026-08-14: Item 4 typed-family starvation repair implemented. A failed
  probation makes that family ineligible for the next five proposal events,
  while retirement delta, whole-atom birth RMS, and validation admission remain
  separate. Events log family index and cooldown expiry; the random controller
  remains uniform. Ruff and strict Pyright pass, all 27 focused tests pass, and
  the no-training CLI smoke passes. Next commit/push and execute calibration
  three from the clean commit with 12 events, cooldown 5, and `lambda=0.01`.
- 2026-08-14: Item 4 third calibration completed and verified from clean pushed
  commit `6c0bc0c`. The starvation bound executed correctly, but typed recovery
  reached three of six classes (`F1=0.5`), equal to random; group shrinkage
  `0.01` ranked all teacher classes first but retained 49 of 64 nonzero blocks.
  The three typed runs used different policies and are not replications.
  Before any frozen comparison, repair work accounting: 110 recorded selector
  probes are candidate blocks, not 440 per-example birth VJPs, and 72 deletion
  interventions are currently omitted. No further typed tuning is admitted
  from this seed without a separately declared mechanistic hypothesis.
- 2026-08-14: Carter rejected the five-event cooldown as proposal ordering
  choreography without a model or evidence model. Calibration three used fresh
  roots rather than replaying the instances that motivated the change, so its
  three-of-six outcome is not a causal comparison with prior five-of-six runs.
  Remove the cooldown code and preserve its bundled execution. Every future
  mechanism change must replay all motivating instance roots before fresh-root
  replication. Next repair resource accounting without changing policy.
- 2026-08-14: Carter authorized new instances of suspicious experiments with
  better evaluation and interpretation. Item 3 is reopened: its old shared arm
  used 16 parameters while the positionwise bank used 480; only cells 0–3
  received gradients, cell 0 lacked carry-in-one exposure, and cells 4–29 were
  untouched. Preserve the result but narrow it to pooled reuse versus absent
  exposure. Add balanced-exposure and transported-cell controls, then run
  multiple new root instances. Item 4 first receives transactional paired-swap
  diagnostics and honest data/work/state accounting.
- 2026-08-14: Live cooldown policy removed while preserving its verified
  `6c0bc0c` execution and source bundle. Ruff and strict Pyright pass; all 26
  focused typed-program tests and the runner CLI smoke pass. The correction
  commit records the third observation without treating cross-root outcomes as
  mechanism attribution and reopens item 3's interpretation.
- 2026-08-14: Carter explicitly moved item 3 ahead of item 4. Preserve the
  already-tested item-4 paired-branch instrument as dormant code, but run no
  item-4 executions until the shared-versus-unshared Fourier recurrence redo is
  implemented, run across recorded and fresh roots, and explained in chat.
