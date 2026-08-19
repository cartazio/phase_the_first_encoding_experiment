# Reboot State

Author: Carter Schonwald

## Canonical execution queue

Read and proceed from `TODO_QUEUE.md`. It owns the ordered task list,
per-task checklists, and execution log. This reboot record supplies operational
context and evidence; it does not silently reorder or duplicate the queue.

## 2026-08-18 — Matched unit/ambient native-complex scale axis implemented

The hierarchical model now exposes `unit_complex` and `ambient_complex` through
one `NativeComplexBlock` implementation. Both treatments have byte-identical
named parameters and buffers under the same seeds and execute the same fixed
unitary rotation, native-complex projections, causal sigmoid attention,
coordinate relation score, optional value rotation, complex gated MLP,
residuals, and magnitude-free decoder interface. The unit arm globally
renormalizes at token entry and after each residual sum; the ambient arm does
not. Focused tests distinguish sigmoid from softmax, prove exact initial-state
matching, preserve the unit norm in the unit arm, preserve nonunit radius in a
zero-update ambient witness, and run loss/backward through both full causal
models.

The ambient comparison adds a live distributional hypothesis: multiplicative
layerwise norm gains may accumulate additively in log-radius and form a
log-normal-like bulk, while radius-sensitive Hermitian logits may drive sigmoid
saturation. No such distribution has been measured yet. The matched experiment
must record per-boundary log norms and increments, sigmoid score/weight
saturation, invalid counts, loss/gradient behavior, and throughput.

## 2026-08-18 — Unit-complex-vector semantics selected and implemented

Queue item 0b now uses globally unit-normalized native-complex Cartesian vectors.
Positive scale is discarded; global complex phase is retained. This state is
neither a coordinatewise unit-phasor torus nor a global-phase projective quotient.
`src/phase_the_first/unit_complex_vector.py` implements the smart constructor,
shared fixed unitary rotation, complex-Gaussian QR sampler with phase correction,
native-complex linear renormalization, and ambient residual addition followed by
one global normalization. Finite, nonzero norms are enforced by a CUDA device-side
asynchronous assertion rather than a tensor-to-host branch. On the RTX 3060,
the fullgraph-compiled valid probe preserved unit norm and the zero probe died
with `cudaErrorAssert`; the disposable process printed the declared invariant.
Ruff, formatting, strict Pyright, and all nine focused properties pass.

The actual model-math representation benchmark is result `63c4775680ca`: a
three-layer phase-coupled block stack with 18 complex projections, Hermitian
attention, phase coupling, radial/phase MLP, residuals, final norm/gauge,
backward, clipping, and AdamW. Across three fresh roots, native/paired throughput
averaged `1.373x` eager and `1.202x` compiled. The older hashes `772f5f01ce75`,
`ecd42146a70d`, and `a90f1ddbe75b` are withdrawn synthetic diagnostics and must
not be cited as model-math measurements.

TurboQuant v1 uses iid-normal QR for a dense real orthogonal rotation. Current
TurboVec has moved to two permutation/sign/block-Hadamard rounds; its older dense
code used ChaCha8 Gaussian QR with diagonal-sign correction. Code reachability
shows the hierarchical suite and separate polar-cone experiment are both live.
The cumulative model now exposes a distinct `unit_complex` transport. Each layer
applies a fixed shared unitary, native-complex Hermitian attention, optional
character-relative score and value rotation, a complex gated MLP, and global
renormalization after both residual sums. The token embedding's scale is erased
on entry and the decoder receives no magnitude channel. The existing polar paths
remain unchanged. Continue by extracting the reusable machinery still embedded
in `polar_cone_and_angle`, then build the matched unit-vector layer experiment.

## 2026-08-16 — Reproducible-execution substrate active; GF257 v2 passes

The working branch is `carters_intern/durable-todo-queue`, HEAD `28725251c654`,
with substantial preserved dirty/untracked work. Do not clean or reset it. The
forward-only `phase_the_first.evidence` package captures current Git (including
untracked status), source closure, command/runtime/distribution inventory, and
typed checkpoint headers; its artifact layer publishes canonical JSON,
content-addressed individual sources, atomic outputs, and deterministic bounded
ZIPs. `phase_the_first.toolchains` invokes the non-building patched-Torch gate.

The actual local Torch admission digest is `ba4c9511eccb`; all 12,404 wheel
`RECORD` entries / 1,992,988,398 installed bytes matched. GF257 fresh result
`55f8cdaab6ab` and linked replay `d22f5dae8f7f` both verify by reconstructing
their bundled source. Their exact scientific identity is `29c6ab501cb0`, while
their execution identities remain distinct. Evidence lives under
`runs/gf257_ntt_recurrence/v2_reproducibility_witness` and
`runs/gf257_ntt_recurrence/v2_reproducibility_replay`.

Repository verification is now strict and non-mutating across `src/`,
`experiments/`, `tests/`, and `scripts/`. Ruff lint/format, strict Pyright, and
all 219 tests passed in 41.98 seconds; before/after Git status and tracked-patch
digests were identical. The 54 formatter failures were fixed globally rather
than grandfathered behind a baseline.

Next: classify active versus historical entrypoints and port or fail-close
them. Do not launch an unmigrated runner. The remaining scientific queue stays
ordered by `TODO_QUEUE.md`.

## 2026-08-15 — Exact GF257 NTT instrument ready for clean-commit execution

Item 3c is implemented as reusable exact GF257 transform and treatment
libraries plus a thin artifact runner and regenerating verifier. Generator `3`
supplies every radix-2 root through order 256. An independent quadratic NTT and
direct cyclic convolution check the iterative factorization; all arithmetic is
int64 residues modulo 257, with no floating optimizer or CUDA claim.

Exact local observations at lengths 2–16 identify one shared butterfly, four
prefix cores, and four cyclically exposure-balanced seen cores. Prefix and
balanced stages four through seven retain separate random invertible
initializations with zero observations. A transported arm copies the shared
computation into eight distinct storage objects. The arbitrary banks use their own true
inverse, so roundtrip success cannot be mistaken for NTT identity. Ruff,
strict Pyright, and 20 focused algebra/control tests pass. Commit and push the
instrument, run a small fresh-root smoke and independently verify it, then run
multiple full fresh-root instances before explaining the item-3c result to
Carter. Item 4 remains dormant.

## 2026-08-15 — Item 3b complete; exact GF257 NTT is active

Item 3b completed through Carter review from clean pushed commit `c4e1c55`.
Three paired v2 replays and three fresh v2 executions all passed dual-state
semantic verification. One learned complex butterfly, under analytic twiddles
and topology, executed four held-out stages at the complex64 arithmetic floor.
Both untied banks broke exactly at their first untouched random core. The claim
is deliberately narrow: reusable butterfly computation, not learned twiddles,
factorization topology, or generic Fourier learning.

The six result hashes begin `ee9430caef72`, `a01875274e6e`, `e83dcdda97da`,
`1ce5a09b708f`, `3d9d51c9b751`, and `a7715834d09f`. Complex128 external-oracle
agreement is about `4e-14`; complex64 factorization error is about `1.9e-7`.
Higher-precision targets explain most paired v1-to-v2 improvement, while
training-loss selection independently protects fresh runs from Adam tail
excursions. Next inspect existing exact GF257 sources and specify item 3c before
implementation. Keep factorization-structure evidence separate from item-5 CUDA feasibility;
item 4 remains dormant.

## 2026-08-15 — Item 3b v2 correction ready for clean-commit smoke

Three verified v1 fresh-root runs established the narrow mechanism: a learned
stage-invariant butterfly under analytic twiddles composes through held-out
logical stages; an untied bank jumps to order-one error exactly at its first
untouched random stage. They also exposed two measurement defects. Fixed-rate
Adam reached the exact shared solution in all three runs but wandered before
the final checkpoint in two; the dense complex64 direct DFT imposed a
`~2.4e-5` length-256 numerical floor.

The v2 instrument preserves training-loss-selected and post-final-update states
and evaluates both. Selection is uniform across trained arms and uses no
evaluation data. The independent DFT now computes in complex128; model storage
and execution remain complex64. Its verifier regenerates selected/final
training objectives and both complete evaluations. Ruff, strict Pyright, 23
focused Fourier identities, CLI preflights, and v1 summarizer compatibility pass.
Commit and push, run a small fresh-root v2 smoke, verify it independently, then
run three full fresh-root v2 instances. Item 3c and item 4 remain untouched.

## 2026-08-14 — Item 3b Fourier runner ready for clean-commit smoke

The held-out-stage Fourier treatment is implemented as libraries plus a thin
artifact runner and semantic verifier. Native complex64 storage and analytic
twiddles are fixed; the learned object is only the two-by-two butterfly core.
Training lengths 2–16 expose physical stages zero through three. Evaluation
lengths 32–256 add stages four through seven, which both independent banks keep
bitwise untouched during training. Exact, shared, prefix-stage, balanced-seen-
stage, and transported arms are separate.

Ruff and strict Pyright pass. Exact DFT/factorization, inverse, Parseval, direct
circular convolution, transport, and held-out-gradient computations pass, with 40
focused calculator/Fourier/artifact tests total. Commit and push the runner,
then run a fresh-root smoke and require checkpoint semantic recomputation before
any full instances.

## 2026-08-14 — Item 3a corrected executions complete; item 3b is next

Pushed commit `90b0d69` contains the balanced calculator recurrence library,
thin runner, independent verifier, and tests; `8212e80` adds the compact result
summarizer. The historical-root replay and three fresh-root full runs completed
and independently verified. Shared, balanced-independent, balanced-cloned, and
transported arms were exhaustive-hard-correct through width 8 and correct on
all 4,096 sampled width-30 pairs in every run. Prefix-only unshared remained
broken beyond its exposed cells.

Verifier commit `44b4a03` additionally restricted-loaded every checkpoint and
recomputed all evaluation and coefficient-recovery metrics for all four runs; each
matched its result artifact. It also corrects teacher-path census and sampled
width-30 wording.

The repaired conclusion has been explained to Carter: the original result was
missing-exposure versus pooled reuse, not recurrence versus memorization.
Balanced training proves all 30 untied cells can learn when all 30 are exposed,
but it consumes 30 times the whole-target queries and pre-exposes the nominal
width-30 positions. Sharing's supported claim is compact finite description and
reuse onto genuinely new positions. Continue with the separate item-3b radix-2
Fourier factorization test; do not expose held-out stages. Item 4 stays dormant.

## 2026-08-14 — Carter moved item 3 ahead of item 4

Start with the latent-carry calculator redo and get its mechanism attribution
right, then run the distinct factored complex Fourier and exact GF257 NTT
recurrence tests. The tested item-4 equal-training branch instrument is dormant
implementation work: preserve it in Git, but do not execute or tune it until
item 3 has been redesigned, run on recorded and fresh roots, and explained to
Carter.

## 2026-08-14 — Item 3 interpretation reopened for new instances

The shared-positionwise calculator artifact remains byte-valid and its outputs
remain observations. Its control was not exposure- or state-budget-matched:
shared used 16 parameters, positionwise used 480; only cells 0–3 trained, and
cell 0 never observed carry-in one. Cells 4–29 were untouched, so their unseen-
width behavior was constructed by absent exposure.

Carter authorized new instances of suspicious experiments with better
evaluation and interpretation. Before revising the calculator conclusion, add
balanced local-exposure and explicit transported/reused-cell controls, run
multiple new root panels, and report per-position input support, coefficient
movement, and physical parameter use. Item 4 likewise proceeds through paired
transactional swap diagnostics rather than scoreboards.

## 2026-08-14 — Carter rejected cooldown; paired replay proposal procedure restored

The five-event cooldown at `6c0bc0c` was fitted to one trace and had no causal
or statistical derivation. Carter rejected the proposal ordering choreography. Its
implementation, CLI axis, event fields, and forced-visitation test are removed.
Calibration three remains preserved with its bundled source. Ruff and strict
Pyright pass; all 26 focused typed-program tests and the no-training runner CLI
pass after removal.

That run used fresh roots instead of replaying the instances that motivated the
change. Its three-of-six result cannot be compared causally with the earlier
five-of-six results. Future mechanism changes must first replay every motivating
instance root with only the mechanism changed, then run fresh roots. Next repair
resource accounting without changing proposal policy.

## 2026-08-14 — Third calibration observation; accounting repair comes next

The clean pushed `6c0bc0c` run completed and independently verified. Typed
family cooldown behaved as coded and recovery was three of six, equal to random
birth/death. Group shrinkage `0.01` ranked all six teacher classes first for
the second consecutive fresh-root run but retained 49 of 64 nonzero blocks.
Report:
`notes/typed_six_of_64_exploratory_result_v1_20260814T215807NYC_af83b6607a90.md`.

Do not tune typed selection again from this seed. First correct resource
accounting: typed `selector_probes=110` means candidate blocks, representing
440 per-example birth VJPs at four probe examples, and the result omits 72
full-panel deletion interventions. Add explicit candidate-block, birth-VJP,
and deletion-intervention fields while preserving the compatibility counter.
Then freeze a comparison designed to distinguish mechanism, task mismatch, and
test mismatch; do not presume a typed-controller promotion result.

## 2026-08-14 — Typed family starvation bound implemented and property-tested

The typed atom controller now gives a rejected family a five-event cooldown,
leaving one full opportunity window for the other slots. Retirement and birth
evidence remain separate; accepted swaps receive no cooldown. Controller events
log family index and exact cooldown expiry. Random birth/death remains uniform.

Ruff lint and strict Pyright pass. All 27 focused typed-program tests pass,
including a forced-rejection check that visits each of six families exactly once
before any retry; the runner CLI smoke passes. Targeted Ruff format-check still
reports broad pre-existing layout drift under the current formatter, so no bulk
format rewrite was admitted. Commit and push this repair from a clean tree,
then run calibration three with 12 events, cooldown 5, and group shrinkage
`0.01` using newly elected named entropy roots.

## 2026-08-14 — Second typed-recovery calibration exposes family proposal ordering stall

The clean pushed `ef827eb` wind tunnel completed with twelve sparse events and
group shrinkage `0.01`. The committed verifier passed result/checkpoint/bundle
hashes, restricted checkpoint loading, all eleven fresh roots, exact
start/result identity, and bundled source integrity. Report:
`notes/typed_six_of_64_exploratory_result_v1_20260814T214648NYC_5628185522d6.md`.

Radial group shrinkage ranked all six teacher classes first with validation MSE
`1.6039e-7`, but later checkpoint inspection found 55 of 64 blocks nonzero.
Typed recovery again stopped at five of six. Its separated evidence is finite
and selector work fell
to 83 probes, but events six through eleven repeatedly attacked already-correct
family-four alias 49 after rejected probations while wrong family-two atom 32
survived. Before another run, add a declared post-rejection family cooldown,
property-test the proposal-state transition, commit and push from a clean tree, then run
one more exploratory calibration. Do not freeze confirmation yet.

## 2026-08-14 — Second typed-recovery wind tunnel ready to commit

The typed proposal defect exposed by result `28c21e2a90f6` is repaired. Events
now select the weakest family by signed identity-deletion delta, then select the
strongest dormant atom inside that family by exact zero-gate RMS. Birth and
retirement evidence are logged separately; no division mixes their units or
explodes at zero. Candidate scans fall from 58 per event to at most 15.

The runner also exposes `--group-shrinkage`. Ruff and strict Pyright pass; 26
focused tests pass. Commit and push before execution. The next declared
exploratory setting is twelve sparse events and group shrinkage `0.01`, versus
eight and `0.001` in the preserved first run. It remains calibration, not a
confirmatory seed.

## 2026-08-14 — First typed-recovery calibration preserved; base gate fails

The clean `81cf88c` exploratory run completed. Typed CML recovered five of six
teacher classes with zero illegal atoms (`F1=0.8333`), beating equal-budget
random birth/death (`0.3333`) and scalar CML (`0.5556`, one illegal sentinel,
one redundant fragment). Dense typed and group shrinkage each reached `0.5` at
128 versus 12 mutable scalars. No support was exact, so this is not a positive
base-gate result. Typed depth-64 normalized MSE was `0.1047`; dense/group were
about `2.5e-4`, and the matched MLP's nonzero fixed point gave `4.6010e7`.

The committed verifier at `200e041` independently passed the result,
checkpoint, start record, roots, sources, and bundle. Evidence report:
`notes/typed_six_of_64_exploratory_result_v1_20260814T213700NYC_3c061de22b90.md`.
Before another run, record birth and deletion evidence separately and replace
the exploding zero-deletion proposal ratio; sweep group shrinkage because
`lambda=1e-3` was indistinguishable from dense. Preserve all current artifacts.

## 2026-08-14 — Clean-commit exploratory runner ready

`experiments/program_recovery/typed_six_of_64/run.py` now orchestrates all six
item-4 arms from one shared endpoint contract. Before any data construction or
training it requires a clean tracked worktree, elects eleven pairwise-distinct
named 256-bit OS-CSPRNG roots, and writes a content-addressed start record.
Explicit replay consumes recorded roots only through `--replay-roots`.

The runner measures clean depth-1..8, fixed depth-64, and fixed depth-128 raw and
normalized errors; support recovery; illegal/redundant selection; mutable state;
optimizer steps; proposal probes; churn; and wall time. It writes a restricted-
load checkpoint, result, individual sources/outputs, and their bundle. Ruff,
strict Pyright, and the no-training CLI help smoke pass. It has not run. Commit
and push this harness, then execute from that clean commit.

## 2026-08-14 — Item-4 matched control implementations are installed

The paired-real typed word now has a native-complex parameter view with the same
twelve real mutable scalars. Its focused property test found bit-exact forward and
VJP equality; one SGD coordinate differed by `5.421010862427522e-20`
(`1.6889360357857395e-16` relative), inside the frozen `1e-19` absolute and
`2e-16` relative optimizer-step tolerances. This is an alternate representation
of the same dictionary, not an extra model arm with hidden capacity.

Typed dense, radial group shrinkage, random birth/death, scalar CML,
paired-real/native-complex representation parity, and the exactly matched MLP
are now implemented. Ruff and strict Pyright pass; 25 focused tests pass. Next
build the clean-commit run harness, perform a cheap exploratory calibration, and
record failures as well as successes. No support-recovery result exists yet.

## 2026-08-14 — Scalar population and continuous controls implemented

The item-4 scalar CML control now physically carries twelve scalar coordinate
keys with matching Adam rows and a four-event contribution ring. Its keep score
matches the Sparsest-Ninja lineage: magnitude times the square root of
mean-per-example task-gradient energy, not the square of an aggregate batch
gradient. Bounded dormant samples receive exact zero-gate probes; accepted
births start at zero with fresh moments/history and protected event age. Probe,
churn, and optimizer-step counts are explicit.

Dense typed Adam, dense radial group shrinkage, and the exactly 128-scalar
generic recurrent MLP now fit through the common endpoint contract. Ruff and
strict Pyright pass; 24 focused tests pass. The exact alternate paired-real/view
control and experiment runner remain before the controls checkbox can close.
No recovery experiment has run.

## 2026-08-14 — Typed intervention and matched-model primitives pass

The item-4 controller library now supports a six-block physically sparse typed
population. Evidence-guided proposals use actual slot-deletion loss and exact
per-example zero-gate block gradients; candidate atoms receive protected live
probation, with their value and Adam rows removed again on rejection. The
random arm shares this live layout and probation machinery but proposes
uniformly. Dormant recipes never allocate model or optimizer tensors.

The scalar-coordinate model separately carries twelve live scalar keys, may
split coherent atoms, and deliberately exposes illegal sentinel execution for
diagnosis. The generic recurrent MLP has exactly 128 mutable scalars, matching
the dense typed supernet. Ruff and strict Pyright pass; 21 focused tests pass.
Static group shrinkage and the scalar population lifecycle remain unimplemented;
no recovery experiment has run.

## 2026-08-14 — Typed word execution boundary implemented

Queue item 4 now has a controller-neutral executable model boundary in
`src/phase_the_first/typed_program_models.py`. `HardTypedWord` owns twelve
mutable scalars as six coherent atom blocks. `DenseTypedWord` exposes all 64
legal blocks, 128 mutable scalars, while using the same six ordered family-slot
composition and recurrent endpoint contract. A dense top-block report is only
a recovery measurement; it does not change the model's allocation.

The underlying recovery library now rejects missing, reordered, or cross-family
hard words, while dense controls may superpose legal whole atoms inside their
own slots. Ruff and strict Pyright pass; 15 focused recovery/model tests pass.
No controller policy has been implemented and no recovery experiment has run.
Next install typed intervention search and genuinely distinct matched controls.

## 2026-08-14 — Fresh execution entropy replaces source-fixed roots

Carter corrected the RNG initialization procedure: every new program execution elects fresh 256-bit
roots from the OS CSPRNG and durably logs the named roots and provenance.
Training/initialization is separate from evaluation, diagnostics, proposals,
and other uses. Matched arms share a training root only for the same logical
random objects. Recorded roots may be explicit replay inputs but never source
defaults.

`src/phase_the_first/randomness.py` supplies root election and validation while
callers own domain names and logging. The Fourier comparison runner now elects
distinct training and evaluation roots on every launch and stores them plus
provenance in a durable start record before training, then repeats them in
result/checkpoint records. The item-4 library names dictionary and dataset roots
distinctly; its eventual runner must elect separate dictionary, training-data,
evaluation-data, controller, and diagnostic roots as used. The completed
`c022b85ecc98` artifact remains preserved with its historical single-root
record.

## 2026-08-14 — Typed six-of-64 substrate passes its first property tests

Queue item 4 is active. `src/phase_the_first/typed_program_recovery.py` now
defines a reusable product-state dictionary with 64 legal two-coordinate atoms,
six typed families, an ordered noncommutative six-atom teacher word,
equivalence-class aliases, nuisances, and eight extra illegal-signature
sentinels. Seed root:
`c2b5342bfeababa188772043970788c9e1e95e404ae2449e13746fbb7fa7ab1d`.
Ruff and strict Pyright pass; ten focused tests prove counts, signature
support, complex-linearity of phase blocks, exact declared alias spans with no
undeclared duplicates, contraction through depth 64, and word-order
sensitivity. The custom Torch build lacks LAPACK SVD, so recurrence contraction
is certified by the induced infinity norm instead.

The common endpoint generator now gives initial states, depths, and target noise
independent named RNG streams. Its support metric credits declared aliases while
penalizing redundant aliases and illegal selections. No controller or recovery
result exists yet. Next implement typed intervention search and the controls
before any claim of CML recovery. Separately, Carter proposed shared FFT
butterflies and exact GF257 NTT factorizations as later recurrence tests; this is
recorded in `POSITIVE_IDEAS.md` and queue item 8, not merged into item 4.

## 2026-08-14 20:20 NYC — Fourier topology control complete; typed recovery next

Queue item 3 completed from clean pushed commit
`7a59aca067b9306840ad65d7a8d174ca03d968ec`. Both arms exactly fit all training
pairs at widths two through four. The shared cell generalized exactly to every
width-eight pair and all samples at widths 9, 16, and 30; the positionwise bank
scored 816/65,536, 17/4,096, 1/4,096, and 0/4,096. Result/checkpoint/bundle
SHA3 prefixes are `c022b85ecc98`, `a8e127e16e96`, and `72e9dbaf5b0b`.
Restricted checkpoint loading and independent artifact rehashing passed.

The run emitted one PyTorch warning because a readout-only coefficient error
converted a gradient-bearing scalar to Python float. A post-run `no_grad`
annotation removes that warning without changing training, checkpoint, or the
preserved result; Ruff, strict Pyright, and 9/9 focused tests pass afterward.
Shared recurrence is promoted for later calculator procedures. The canonical
next executable task is queue item 4, typed six-of-64 program recovery; its
scalar CML control is the Sparsest-Ninja lineage, distinct from the typed-atom
treatment.

## 2026-08-14 — Fourier topology control ready to commit and run

Queue item 3 is active. The working tree contains the shared-versus-positionwise
calculator library change, nine focused tests, comparison CLI, README, and the
current queue/design notes. The comparison deliberately changes coefficient
tying and resulting parameter count while matching latent state, training
panels, optimizer configuration, exposure, and evaluation pairs. Its recorded
OS-CSPRNG root is
`ba2fcca42dce9d0206d7b535a074b5d02631bbf53d94e14e8a719cb2d54d5669`;
model initialization and evaluation operands use separate named SHA3-derived
streams.

Verified before this note: Ruff passed, strict Pyright reported zero errors, and
`tests/test_phase_calculator.py` passed 9/9. The preserved shared checkpoint
rehashed exactly to
`56f43b4ed0b16066baeb7e9e4fa59f501720cb29e6b5c0a41b5a9dd0d829c13b`.
Its result names source commit `bf7c523cbce16b3620052a5a1d271a126c49c801`,
which is not currently resolvable as a local Git object; the content-addressed
source snapshots remain present. No comparison run has started. Next: inspect
and commit this coherent source snapshot, run the comparison only from the clean
commit, verify its restricted checkpoint reload and artifact hashes, then write
the measurement to `EXPERIMENT_JOURNAL.md` and update `TODO_QUEUE.md`.

## 2026-08-11 10:46 NYC — Dense C257 controls finish; projective basis is next

The FP32 `wrapped_linear_matrix_learning_rate_pi` causal control completed all
1,000 updates from source commit `3a6b7b126dbbaa512311d35155e2bed482712bbd`.
Terminal train/IID/OOD BPB was `3.5534415546 / 3.6797395290 /
3.5689254127`; terminal checkpoint SHA3-256 is
`012dcca74f83d391a20643e969cc5d4df3cabd425abf252ac6de9069e9720e05`
and complete-journal SHA3-256 is
`ec3ebc414ed4e735a167098f9421af40ac7b6117ac1a61cf81b46bdbfa5c2bd6`.
Relative to historical wrapped coordinates, LR-only recovered `98.8718% /
97.1151% / 97.5504%` of the combined gradient-plus-LR treatment's
train/IID/OOD improvement.  Its residual gap to the combined arm was only
`0.0057965 / 0.0119118 / 0.0109794` BPB.  Effective coefficient step size is
therefore the dominant recovered mechanism; the gradient-only arm remains the
final clipping/epsilon control rather than a coequal explanation.

The 23,284,836-parameter full 256-character `C257` arm, its support-matched
shuffled-root control, and an exact current-
source fixed, projective-friendly `C2^8` byte-factorization control both
completed 1,000 FP32
updates.  The control's serialized name is `centered_orthogonal_bits` because
its two projective chart representatives are symmetric `-pi/4,+pi/4`; this is
not a claim that the `C257` arm is uncentered.  `C2^8` is admitted only as an
exact, parameter-free, information-complete byte control, not as candidate
geometry.  This statement applies to its codebook and projective-distance
decoder, not to the entire current model: the intervening residual and
attention paths include naked first-harmonic sine/cosine observations.  The
dense `C257` arm is likewise an ordinary `S1` character representation, not the
homogeneous projective `C257` candidate.  Their serialized
model/runner source hashes, optimizer, decoder initialization, seed, data,
schedule, exposure at every step, and terminal checkpoint bytes passed the
fail-closed comparison gate.  The `C2^8` control's terminal train/IID/OOD BPB is
`3.5682334384 / 3.6558575420 / 3.5469617412`; full-character is
`3.9792399852 / 4.0558031567 / 3.9700853340`, worse by `0.4110065468 /
0.3999456147 / 0.4231235928`.  Its validation-trajectory trapezoidal mean is
also worse by `0.3050349876` IID and `0.3351768703` OOD.  The overcomplete
full spectrum is not promoted.

The shuffled dense control's terminal train/IID/OOD BPB is
`4.0610029452 / 4.1213064092 / 4.0508467635`, worse than the structured
full-character arm by `0.0817629600 / 0.0655032525 / 0.0807614295`.  Its
validation-trajectory trapezoidal mean is worse than the structured arm by
`0.0401287897` IID and `0.0413561671` OOD.  Thus the `C257` character representation has
measurable value beyond dense support and identical per-lane marginals, but not
enough to rescue the ordinary-`S1` representation.  Both dense arms learn
faster than the `C2^8` control from steps 25 through 100; the control overtakes
them by step 125 and retains a large terminal advantage.

The `C2^8` control journal/checkpoint SHA3-256 is
`18198275cd56fd6c14de2e057a76f15572c3eb6fada19196b020a6fb821f94d8` /
`df646acf9a6858141dfffb993aa97dc7803922e88499aa8fe8d8ae8d9ab379ac`;
full-character is
`d224c2ca004a6e91505462d7c202b2f93dd8aa305e5edd4dc357804410656d38` /
`7b7858437b3b7784d8be46c756bf9cfb741e4efae88dd3d012b1d351304b2b02`;
shuffled is
`17d1576d130d9f14248be2def957ec3c62e36a480efccd8cbedabeee0d1a4a20` /
`6b778cc02b251da7a46ff72f292fc18993e2a7ef1db1dc490558d80df33b2481`.
All three passed the fail-closed admission gate, including terminal checkpoint
byte rehashing.  The content-addressed three-arm result and
sources-union-output bundle are under
`results/phase_prime_byte_input_comparison/` with hashes `5f534040db2b` and
`f4057e863663`; the earlier two-arm artifacts with hashes `fc390ce6aba0` and
`0fe6f63002ea` remain valid.  Separately, the mathematically complete real
`C257` basis is 129 bins (DC plus 128 conjugate pairs), not 129 attention lanes;
its projective complex-cone update distributions have CPU proofs but are not yet a
language-training result.

## 2026-08-11 08:00 NYC — Wrapped coordinate match is terminal; phase calculator induced

The FP32 `wrapped_linear_matched_effective_step` 1K run completed from source
commit `22d57cb027506392319c5a1dcfa09ad15760eebf`; its compiled preflight
returned zero and checkpointed as SHA3-256
`91449f0244d9a12c17a1f8f926c18b24eb60e65c4b10739059906b1a4b1b0123`.
At matched step 650 its train/IID/OOD BPB was
`3.8421419513 / 3.9199495116 / 3.8198446208`, versus sine FP32 IID
`3.9270562878`, historical wrapped FP32 IID `4.3841323474`, and Euclidean FP32
IID `3.8920506811`.  Terminal train/IID/OOD was
`3.5476450513 / 3.6678276981 / 3.5579459669`, only
`+0.0096462 / +0.0027544 / +0.0011037` behind sine FP32, while improving on
historical wrapped FP32 by `0.5137879 / 0.4128967 / 0.4482134`.  The
matrix-only pi gradient/LR treatment therefore recovered essentially the entire
coordinate deficit.  The worker returned zero, stderr is empty, gradients stayed
finite, steady throughput was about 15.4K targets/s, and terminal checkpoint
SHA3-256 is
`ab5a802074b2303f2e6e7581b66f096c89c3928f4628e0c65573f1cbf03a2871`.
Restricted loading of preflight and terminal checkpoints passed.  All 23,255,975
matrix angles remained on the principal half-circle (`max |theta|=1.13284`),
with minimum wrapped-seam distance `2.00876`; no angle came within `0.1` of the
seam.  The successful treatment therefore did not rely on seam crossings.

The committed FP32 phase-circuit calculator at `bf7c523` trained a shared
Fourier cell only from whole-addition outputs at widths two through four, with
all intermediate carries latent.  Terminal training loss was `1.5809255e-7`;
the induced cell passed all eight local cases, all 65,536 eight-bit operand
pairs, and 4,096/4,096 samples at widths 9, 16, and 30.  A fresh checkpoint-only
evaluation reproduced every metric.  The primary checkpoint is
`runs/phase_circuit_calculator/phase_fourier_end_to_end_addition_adder_checkpoint_v1_20260811T075700NYC_56f43b4ed0b1.pt`
(full SHA3-256
`56f43b4ed0b16066baeb7e9e4fa59f501720cb29e6b5c0a41b5a9dd0d829c13b`);
the source+checkpoint+result bundle is
`phase_fourier_end_to_end_addition_adder_bundle_v1_20260811T075700NYC_8655c93fce83.zip`.
Next calculator controls: unshared per-position cells, then multiplication and
division circuits without silently baking their algorithms into the topology.

## 2026-08-09 06:08:26 NYC — Circle-input/basic-decoder treatment is terminal

The requested 10K treatment completed successfully. Board key:
`primephase_root257_singleton_repeated_input_historical_xavier_learned_projective_bit_output_float32_compiled_10k_seed1847293651__2026-08-09_00-58-18_NYC`;
loaded source commit `621091b9cc1f09628ec317f054c9139dc770eb0a`.
The board is `complete`, return code is zero, all 10,000 measurements and 401
validations parse, stderr is empty, and the terminal checkpoint restricted-load
passed. Journal SHA3-256 is
`87b8e82d58ea9aa296d320bc5f9973cc254340774bfacc34f16c8334b08b344c`;
terminal-checkpoint SHA3-256 is
`80872d6fe22e6409400c1eb179fe09dc3939459184c69d496ddb032c3d9f78f3`.

Terminal train/IID/OOD BPB is `2.7280803028 / 3.1513639076 /
3.0129022096`. The decisive equal-update comparison is step 750: repeated
root-257 input with the historical decoder gives IID `7.01531`, while the
matched binary-input/historical-decoder control gives IID `3.80589`. Circle
input learns eventually but is much slower per update. Full trajectory and
scope are in
`notes/root257_repeated_input_historical_projective_terminal_v1_20260809T060826NYC_2c4d9335ddea.md`.
The GPU is free. No next treatment has been selected in the newest stamped
notes; do not infer or launch one without Carter's live direction.

## 2026-08-09 01:06:24 NYC — Exact circle-input/basic-decoder run is live

The requested treatment is genuinely running, not merely launched. Preserve
this identity: board key
`primephase_root257_singleton_repeated_input_historical_xavier_learned_projective_bit_output_float32_compiled_10k_seed1847293651__2026-08-09_00-58-18_NYC`,
loaded source commit `621091b9cc1f09628ec317f054c9139dc770eb0a`, full journal under
`logs/productofmadnese/` with the board key plus `__admitted_10k.ndjson`, and
dashboard `http://127.0.0.1:6015/`.

The compiled preflight passed return code zero, finite metrics, exact treatment
metadata, and restricted checkpoint loading; its checkpoint SHA3-256 is
`c4060e6622820d31f5524c302f148b1a9870fb18b3667ce1c64d6c0c6998a790`.
At 01:06 NYC the full worker was healthy through step 116 with zero parse
errors, empty stderr, and about 15.6K target bytes/second. Step-100 train/IID/OOD
BPB was `9.6087161071 / 9.4057289902 / 9.4567130667`; the step-116 train sample
was `9.2329230081`. The historical Xavier observer starts with logit RMS near
10 and correspondingly bad early BPB, but the first 100 steps descend rapidly.
Continue monitoring every-25 validation, finite gradients, checkpoints, board
state, and journal integrity; do not start a second GPU workload.

## 2026-08-09 00:56:19 NYC — Circle-input/historical-decoder cell admitted

Carter's next cell is now exact and source-verified: map the 256 bytes to roots
1 through 256 of the order-257 input circle, repeat that byte phase across 260
mutable lanes, retain the three semantic facts, and decode with the historical
basic Phase joint categorical head. The head is a learned `526 -> 8` observer
over all final residual phases, fixed projective eight-bit byte geometry, joint
eight-ray distance, and one 256-way categorical loss. It is not the future
direct-last-eight categorical head. Historical Xavier-normal initialization
with gain `sqrt(2)` is explicit at commit `c3b246d`.

Decoder-only CUDA eager/compiled parity passed with gradient cosine `1.0` and
relative L2 `2.9456e-8`. Full 11-block parity passed as a finite, loss-close,
strongly aligned comparison: weighted loss differed by `3.8380e-7`, gradient
cosine was `0.9999490380`, gradient relative L2 was `0.0101115881`, and
post-step parameter relative L2 was `0.0007373206`. This is not bitwise
equivalence. Exact evidence is in
`notes/root257_repeated_input_historical_projective_admission_v1_20260809T005619NYC_899f9cd982e8.md`.

Next: commit this admission snapshot, verify tracked cleanliness, then run only
`launchers/launch_productofmadnese_root257_singleton_repeated_input_learned_projective_output.py`
through pinned `uv run --active --no-sync`. Monitor the board through compiled
preflight, restricted checkpoint verification, transition to the admitted 10K
worker, step one, every-25 validation, and dashboard parse integrity. Do not
start another GPU workload concurrently.

## 2026-08-09 00:42:02 NYC — Positive mass stopped; categorical control is next

Carter explicitly terminated the positive-mass circular run. The complete
process tree is gone and the GPU is free. Board state is `failed`; dashboard
state is `interrupted` with last step 4,893 and zero parse errors. The partial
journal has 4,893 contiguous measurements and all 196 expected validations,
but no completion record. Last validation train/IID/OOD BPB was
`6.0088963351 / 6.0015866487 / 5.9961504239` at step 4,875. Exact hashes and
restricted-checkpoint evidence are in
`notes/root257_positive_mass_partial_terminal_v1_20260809T004202NYC_04111ac02868.md`.

Carter disambiguated the next cell: retain the ordered 256 byte points at roots
1 through 256 of the order-257 input circle, then use the historical basic
Phase joint categorical decoder. That decoder is the learned 526-to-8 phase
observer followed by the fixed projective eight-bit 256-way categorical distribution;
it is not the future direct-last-eight decoder. Historical source commit
`bc3a57b` initialized the observer matrix Xavier-normal, while the currently
prepared branch initializes it to zero. Make initialization explicit and use
the historical Xavier treatment before parity, admission, and launch.

## 2026-08-08 23:41:20 NYC — Live run remains healthy through step 1,250

The immutable positive-mass worker from source commit `4fb55a0` remains active.
At step 1,250 its train/IID/OOD BPB was `6.8018959554 / 6.7961353546 /
6.7945697294`; same-step summed cosine was `6.7943328464 / 6.7961326952 /
6.7907444409`. IID is now equal within `0.0000027` BPB, while positive mass
remains `0.0038253` worse OOD and has still collapsed more strongly
(`0.9966993` versus `0.9935030` coherence). Dashboard state is active with zero
parse errors. Continue the 10K row; this is not terminal evidence.

The prepared projective-output input-isolation cell remains unlaunched. Do not
run its full-model eager/compiled CUDA parity until the current worker releases
the GPU; after release, parity is the mandatory next gate before admission and
launch.

## 2026-08-08 23:37:12 NYC — Positive-mass 1K milestone confirms chorus regime

The positive-mass run is still active from source commit `4fb55a0`. At step
1,000 its train/IID/OOD BPB was `6.8853990359 / 6.8757734899 /
6.8740074420`, slightly worse than the summed-cosine cell's same-step
`6.8639665579 / 6.8622300155 / 6.8586642195`. Concentration, coherence,
entropy, and logit RMS are also nearly identical between the two direct heads,
matching the aligned-voter collapse analysis. Continue monitoring; do not
reinterpret this milestone as completion or stop the 10K row without Carter.

Current worktree remains the prepared projective input-isolation branch at
commit `4b5198a` or later documentation-only descendants. It has not launched
and must wait for the live worker to release the GPU before its full-model CUDA
parity gate.

## 2026-08-08 23:34:55 NYC — Projective input-isolation branch prepared, not launched

Two concurrent entities must remain separate. The loaded positive-mass trainer
still runs from commit `4fb55a0` on its original branch and board key ending
`2026-08-08_23-13-06_NYC`; at 23:34 NYC it was healthy through step 903, with
step-900 IID/OOD BPB `6.8864644726 / 6.8879099071`. The current worktree is now
the next treatment branch:
`carter/wip/productofmadnese/root257-singleton-repeated-input-learned-projective-output`.

Shared launcher/output-codebook provenance is commit `422dfd7`; the dedicated
top-level launcher is commit `4336c4a`. Ruff, format checking, strict Pyright,
six focused unit tests, all launcher help paths, the six-cell root-257 smoke,
and a non-launching exact-row probe passed. No projective-control board row or
process exists. Do not run its CUDA parity or launch it while the positive-mass
10K worker occupies the RTX 3060; finish the GPU gate and stamped admission only
after that device is free.

## 2026-08-08 23:27 NYC — Chorus-collapse mechanism proved; baseline continues

The live positive-mass run remains active from source commit `4fb55a0`, board
key ending `2026-08-08_23-13-06_NYC`. Its direct voters rapidly aligned, making
the positive mixture approach the exact one-harmonic limit and track the
retired summed-cosine decoder within roughly hundredths of a BPB. This is mode
collapse through exchangeability, not destructive interference. Exact proof,
equal-step table, telemetry, and primary paths:
`notes/root257_positive_mass_exchangeable_chorus_analysis_v1_20260808T232527NYC_982c4e244bbf.md`,
full SHA3-256
`982c4e244bbf910960aaa6f0260c6d14fa1f5d0e5ac8eb261c7523967047926c`.

At 23:27 NYC the run was healthy at step 475: train BPB `7.0259976047`, IID
`7.0205664513`, OOD `7.0204364156`, gradient norm `0.7315989137`, shared
concentration `1.1539381742`, and voter coherence `0.9906033874`. Continue it
unless Carter explicitly terminates it. Future symmetry-breaking candidates
must be separate branches and cannot silently mutate this baseline.

## 2026-08-08 23:21 NYC — Direct category-mass 10K run is live

The direct positive category-mass cell is genuinely running from source commit
`4fb55a005f08758db6f931915073ad3e7ae2ada1`, board key ending
`2026-08-08_23-13-06_NYC`. Its compiled FP32 preflight passed finite metrics,
exact axes and hashes, and restricted checkpoint loading. The preflight
checkpoint SHA3-256 is
`888f383a9fc342a77b6d589fb708893a1d4d468abde2218cc32879eb223567aa`.
Dashboard `http://127.0.0.1:6015/` shows the admitted journal active with zero
parse errors.

At step 50, train/IID/OOD BPB were respectively `7.2333075558`,
`7.2295110682`, and `7.2375357031`; shared concentration was `1.0151575804`,
category entropy `5.3416185379`, residual-voter coherence `0.9732447863`, and
steady throughput about 14,347 target bytes/second. Continue monitoring every
25-step validation, finite gradients, concentration/entropy/coherence, journal
parse integrity, checkpoints, and board state. Do not kill or relaunch this row
without an explicit new Carter instruction.

Current branch HEAD can include later documentation-only commits; the running
trainer remains the immutable `4fb55a0` source. The per-lane trust/precision
idea was added afterward to `POSITIVE_IDEAS.md` and is not part of this run.

## 2026-08-08 23:12 NYC — Relaunch direct normalized category mass

Current treatment, in plain language: each of 263 final residual phases emits a
full 256-byte circular distance-mass vector; those vectors sum pointwise; the
resulting category mass is normalized directly. Multimodality remains in the
categorical distribution until sampling or argmax. The stable centered
`logmeanexp` implementation is mathematically this same computation, not phase-location
averaging. `softmax(beta*C)` is a different future branch; the double-nested
design remains outside the present grid. Governing clarification:
`notes/root257_category_mass_combination_clarification_v1_20260808T230933NYC_95b42d00c7be.md`,
full SHA3-256
`95b42d00c7bed9309e2dd2f06fb41624e4c2eb66f2a8cbe738d5b072b5b7dd27`.

The board row ending `2026-08-08_23-03-47_NYC` is a deliberately interrupted
compile: one start plus eleven build heartbeats, zero measurements, zero
validations, zero checkpoints, and no full run. Preserve it as `failed`; do not
compare it as model quality. Next action is to commit this clarification, verify
tracked cleanliness, and relaunch the same direct-mass treatment through
`launchers/launch_productofmadnese_root257_singleton_positive_circular_votes.py`
using pinned `uv run --active --no-sync`, FP32 compilation, physical cap 10,
every-step measurement, validation every 25, and dashboard
`http://127.0.0.1:6015/`.

## 2026-08-08 23:00 NYC — Positive-mass circular decoder admitted, not launched yet

Carter corrected the next decoder identity after the summed-cosine cell was
killed: keep singleton bytes and repeated fixed root-257 input, but let every
one of the 263 final phases emit full-support positive circular category mass,
sum that mass, and normalize globally. This is the direct accumulated-positive-
vote interaction cell, not the learned projective-bit control, equal-soft-ballot
normalization, two-neighbor pro-rata interpolation, class-run packing, or the
later double-nested design.

Implementation commit `cdf1a2b` is on
`carter/wip/productofmadnese/root257-singleton-positive-circular-votes`. The
content-addressed admission is
`notes/root257_singleton_positive_circular_votes_admission_v1_20260808T230014NYC_52199fced424.md`,
full SHA3-256
`52199fced424f74f00185281be1127f58c302ef42e877869e7ba71ada30bcc96`.
The head uses stable centered log-mean-exp logits, a learned positive shared
concentration initialized at one, FP32 compiled execution, physical cap 10,
logical batch 41 by sequence 257, every-step measurement, validation every 25,
and independent logarithmic checkpoints.

Pre-admission Ruff, formatting, strict Pyright, numerical smoke, five unit
tests, decoder-only CUDA parity, and full 11-block CUDA parity passed. Full-model
eager/compiled loss was exactly `5.621910095214844`; gradient cosine was
`0.9999995232`, relative L2 `3.369802e-4`, and maximum absolute difference
`4.524481e-7`. No experiment-board row or trainer exists yet. Commit this
admission/journal snapshot, verify tracked cleanliness, then launch only through
the top-level positive-vote UV launcher and monitor its one-step preflight.

## 2026-08-08 22:40 NYC — Summed-cosine cell killed; other decoder is next

Carter terminated the first circular diagonal at step 2,918 because its direct
summed-cosine decoder decisively underperformed. Terminal partial measurements:
train `6.41715`, step-2,900 IID `6.43839`, OOD `6.42816`. The board is `failed`
with forced-termination code `0xFFFFFFFF`; dashboard state is `interrupted`,
last step 2,918, zero parse errors. The journal and 42 checkpoints remain; last
checkpoint step 2,896 hashes to
`46aeefb60142765bdd92aeca50d2d159ee8fe3cc2a50e8844c30a83b4a553eed`.

Next cell, descriptively: preserve the repeated root-257 input across 260
mutable lanes plus three semantic facts, but restore the previous learned
`526 -> 8` phase projection and joint projective-bit byte decoder. This changes
only the output parameterization relative to the killed diagonal and directly tests the
root-257 input hypothesis. It requires its own
`carter/wip/productofmadnese/...` branch, admission, board row, preflight, and
run identity.

## 2026-08-08 22:38 NYC — Plain identity and grid boundary

The live run is still the same uninterrupted first circular-grid diagonal:
singleton bytes use repeated root-257 input across 260 mutable lanes plus three
semantic facts; all 263 final phases directly cast same-harmonic cosine votes;
the votes sum to one resultant before a 256-way softmax. There is no learned
output projection. The board/run commit remains `67b3a4c`; later documentation
commits do not change that loaded process.

The exact forward/backward rank-two factorization and equal-step evidence are in
[Direct First-Harmonic Root-257 Readout Has a Two-Coordinate Error Channel](notes/root257_direct_readout_rank_two_analysis_v1_20260808T2217NYC_2ecc3248adf0.md),
SHA3-256
`2ecc3248adf00a222847eeca1403911e6dd27f19d60957c578a41472337896cd`.
Continue walking the existing stamped grid after this run. Carter explicitly
placed double-nested/double-parallel amplification outside the current grid; do
not rename any positive-vote, projected-voter, harmonic, or existing diagonal
cell after it.

## 2026-08-08 21:58 NYC — Root-257 admitted 10K run is live

The active treatment is genuinely running, not waiting at a launcher or
one-step smoke test. Preserve and monitor this exact identity:

```text
branch: carter/wip/productofmadnese/root257-singleton-summed-circular-logits
run commit: 67b3a4c156b2d03d91408a9fd617014bc7196445
board key: primephase_root257_singleton_fixed_repeated_input_direct_summed_circular_logits_learned_raw_inverse_residual_scale_float32_compiled_10k_seed1847293651__2026-08-08_21-56-37_NYC
board: runs/productofmadnese/experiment_board.json
journal: logs/productofmadnese/<board-key>__admitted_10k.ndjson
dashboard: http://127.0.0.1:6015/
worker PID recorded by board: 44040
full-run start: 2026-08-08 21:56:59 NYC
```

The replacement preflight passed at commit `67b3a4c`: train BPB
`7.7175646093`, IID `7.6978650789`, OOD `7.7037523051`, gradient norm
`1.9868688583`, and scale `0.003802280873`. Its checkpoint restricted-loaded
at step one with SHA3-256
`625c2a76dc3041ebe3620aec096730151691e37633a59948511d78294532263a`.
The board stores the exact arguments, source/data/codebook hashes, journal hash,
validation step, and `restricted_load: passed`, then transitioned to `running`.

The first attempt, board key ending `2026-08-08_21-45-39_NYC`, is durable failed
evidence rather than a model failure. It completed the same numerical step but
the launcher's restricted verifier rejected four enum globals in checkpoint
metadata. `dataclasses.asdict` retained the enum objects even though their
`str` inheritance made the journal JSON look primitive. Commit `67b3a4c`
replaces every persisted config representation with the tested
`checkpoint_config_record()`. The regression checkpoint has zero globals from
`torch.serialization.get_unsafe_globals_in_checkpoint` and loads with
`weights_only=True`; Ruff format/check, strict Pyright, and all three selected
UV unit tests passed. Do not weaken the loader or erase the failed row.

At the 1,000-update comparison point (22:12 NYC), the full run reported train
BPB `6.863967`, IID `6.862230`, OOD `6.858664`, gradient norm `0.897488`,
normalized coherence `0.991568`, resultant `260.782/263`, learned scale
`0.005132204`, and effective concentration `1.338388`. It had consumed
10,537,000 target bytes / `0.123531` effective passes; steady throughput was
about 15,592 targets/second. Measurement is every update, validation every 25,
publication about every two seconds, and checkpoints follow the independent
logarithmic schedule. These values are trajectory only. Continue monitoring
finite metrics, validation slope, scale/coherence, process liveness, dashboard
parse errors, and terminal restricted checkpoint verification. Do not fork the
next treatment until this admitted cell reaches a verified terminal board state
or has a preserved, diagnosed failure.

## 2026-08-08 21:42 NYC — First treatment admitted; launch is next

The active branch remains
`carter/wip/productofmadnese/root257-singleton-summed-circular-logits`.
Verified model/oracle commit `f6bbb0a` implements the independent root-257 input
and summed circular output axes. Commit `df9eed8` adds the named
`learned_raw_inverse_residual` scale parameterization, codebook hashes, atomic experiment
board, UV-only treatment launcher, UV-active dashboard launcher, and board unit
tests. The tracked tree was clean after `df9eed8`; generated prepared-input data
and the uncommitted Haskell oracle package remain deliberately excluded.

The immutable admission is
[Root-257 Singleton Summed-Circular Treatment Admission](notes/root257_singleton_summed_circular_admission_v1_20260808T214141NYC_55098ac6ddb9.md),
SHA3-256
`55098ac6ddb9656f66fc5dc75a735fa1e2b1e487b716a57703066c01b23cc29c`.
It fixes FP32 compiled Euclidean execution, fixed repeated root-257 input, direct
all-263-residual summed circular output, learned raw scale initialized `1/263`,
seed `1847293651`, 10,000 updates, 105,370,000 target bytes, every-step
telemetry, validation every 25 updates, and logarithmic checkpoints.

All math and implementation gates passed: NumPy maximum error `5.55e-15`, the
real Cabal/GHC test maximum error `5.44e-15`, safe-thread CPU model smoke, exact
CUDA readout eager/compiled comparison, and exact 11-block CUDA loss with global
gradient relative L2 `7.50e-6`. The pinned custom Torch CPU wheel has a proven
parallel reduction defect (up to exact `32x` duplicate work); the launcher
therefore records and enforces `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` while
the model runs on CUDA. Carter explicitly deferred clean/portable Haskell import
style until after launch.

Immediate continuation: commit this non-treatment admission/archive descendant,
launch `launchers/launch_productofmadnese_dashboard.py`, then launch
`launchers/launch_productofmadnese_root257_singleton_summed_circular_logits.py`
through the pinned `uv run --active --no-sync` environment. Verify the board row
exists before worker start, the one-step preflight completes and restricted-loads
its checkpoint, then allow the admitted 10K run to begin. Dashboard target is
`http://127.0.0.1:6015/`; board target is
`runs/productofmadnese/experiment_board.json`.

## 2026-08-08 21:00 NYC — Active product-of-madness continuation

### Goal

Run the root-257 / circular-vote / semantic-class-run experiment product grid,
track every admitted treatment carefully, and preserve complete stamped design,
branch, provenance, board, journal, checkpoint, and result state. The grid size
and per-treatment update count are provisional; every treatment must be fully
named and live on exactly one dedicated branch.

### Governing artifacts, newest correction first

- [Product-of-Madness Treatment Identity and Branch Computation](notes/productofmadnese_treatment_identity_v1_20260808T205840NYC_5cd746626d91.md),
  SHA3-256
  `5cd746626d91a05afe6fa35a3c7e2209228e14b905f57822f1fbd38a749d1ca1`.
- [Root-257 Input/Output Axes and Exact Resultant Computation](notes/root257_input_output_axes_and_resultant_v1_20260808T205328NYC_f8c90e0bde94.md),
  SHA3-256
  `f8c90e0bde94b602cccb8621b7362932293cae2814c999f9557139921217a2c1`.
- [Root-257 Vote-Aggregation Product Grid](notes/root257_vote_aggregation_grid_v1_20260808T205040NYC_8d309cbae072.md),
  SHA3-256
  `8d309cbae07205243c207001cf75f826d3de10c6458b486cd02dc2f567f7c92c`.
- [Wrapped-Byte and Semantic-Class-Run Product Space](notes/rotary_class_run_product_space_v1_20260808T202037NYC_cfad55eabd48.md),
  SHA3-256
  `cfad55eabd484eec666563170be7ba14e69f016d85a3346a5fd68f0b50b03037`.

The newer treatment-identity note supersedes firm-count and old branch-namespace
language in its parents without erasing their product-space content.

### Hard accepted design decisions

- Branch per treatment:
  `carter/wip/productofmadnese/<descriptive-treatment-slug>`.
- Root 0 of the 257 roots of unity is null/nope/padding/unavailable.
- Literal byte `b` uses root `b+1`, for roots 1 through 256.
- Input and output encoding, trainability, sharing, residual use, output kernel,
  aggregation, scale, segmentation, packing, and output unit are independent
  axes.
- Root-257 input may repeat coherent byte phases in parallel; echoes are not
  presumed wasted. Available exposure is expected to be sufficient to learn
  coherence.
- Summed circular logits and accumulated positive circular votes are separate
  treatments, not one prematurely chosen parameterization.
- The summed circular treatment admits an exact `O(R+V)` resultant reduction:
  `A=sum cos(phi_j)`, `B=sum sin(phi_j)`,
  `V(x)=kappa*(A*cos(theta_x)+B*sin(theta_x))`, then byte softmax.
- Learned input/output codebooks are independent options. The preferred learned
  geometry starts from uniform root-257 and learns 257 positive normalized gaps,
  preserving order, wrapping, root-0 null, and collision freedom.
- Singleton byte and semantic-class-run packing are separate treatments. Packed
  runs retain ordered literal bytes, explicit width/mask, and root-0 padding.
- Every output slot remains an exact-byte distribution unless a separately named
  holistic next-run metric treatment is admitted.
- Use UV always. Use native Windows. Do not commit generated corpus data.

### Current treatment and branch

```text
treatment: root257-singleton-summed-circular-logits
branch: carter/wip/productofmadnese/root257-singleton-summed-circular-logits
design HEAD before model edits: 49ad122
```

This first executable cell currently means:

```text
source unit: singleton byte
input: 260 repeated fixed root-257 byte phases + 3 existing semantic facts
output: all 263 final residual phases cast summed oriented-circular votes
aggregation: sum candidate logits, then ordinary 256-way softmax
implementation: exact resultant reduction, no 263-by-256 materialization
scale: one positive global scale, proposed initialization 1/263; not yet admitted
precision/runtime: FP32, compiled, pinned patched Torch, UV
```

### Exact working-tree frontier

No product-grid treatment has launched yet. Two model files contain uncommitted,
unverified implementation work:

- `src/phase_the_first/phase_codebooks.py`: added `ROOT257_ORDER = 257` and
  `root257_ordered_byte_codebook()`, mapping bytes to roots 1 through 256.
- `src/phase_the_first/prime_phase_language_model.py`: added independent named
  input/output enums, repeated-root input, direct summed circular resultant
  output, positive log-scale parameter initialized to `1/263`, and readout
  telemetry fields. This edit has not yet passed Ruff, Pyright, CPU/CUDA tests,
  or eager/compiled comparison and must not be represented as working.

Generated directories remain deliberately untracked:

```text
data/phase_prime_inputs_v1/
data/qwen3_pretrained_inputs_v1/
```

### Next implementation steps

1. Finish threading input/output treatment enums through
   `prime_phase_training.py`, checkpoint primitives, CLI, metadata, and launcher.
2. Return readout telemetry through the compiled objective and log coherence,
   concentration, logit RMS, entropy, and scale every update.
3. Add exact tests: 257-root identity, root-0 exclusion, repeated layout, independent
   input/output cells, explicit-vote versus resultant equality, probability sum,
   gradients, and checkpoint configuration.
4. Run UV Ruff, Ruff format-check, strict Pyright, CPU forward/backward, CUDA
   smoke, and FP32 eager/compiled loss-gradient agreement.
5. Fix the treatment's admitted exposure and scale in a stamped treatment record;
   commit verified source and top-level launcher on this treatment branch.
6. Build the durable experiment board before launch. A row exists before its
   process starts and records treatment, branch, commit, axes, admitted exposure,
   seed, state, paths, timestamps, return code, metrics, and hashes.
7. Launch through UV, verify finite first measurements and dashboard visibility,
   then monitor through terminal completion. Only afterward fork the next named
   treatment branch.

### Evidence boundary

The earlier completed pretrained-input Qwen run remains valid evidence but is not
a product-grid treatment. Its dashboard remains `http://127.0.0.1:6014/`. Do not
conflate its tokenizer/input-embedding result with the unrun root-257 hypotheses.

## Goal and continuation point

The 1,000-update pretrained-input micro-Qwen3 FP32 treatment is complete and
green. Continue from its durable journal and dashboard for comparisons or the
next explicitly authorized treatment; do not relaunch or alter its artifacts.

## Carter corrections

- Use UV always.
- Preserve work in descriptively named branches and atomic commits; no data may
  evaporate.
- Read the repository files and notes rather than inventing state.
- Bullshit is banned: experimental claims require code, hashes, processes, or
  measurements.
- Prefer FP32 for this run if it fits; the micro model is small enough.

## Verified state

- Active branch: `carters_intern/qwen3-pretrained-embedding-1k`.
- PrimePhase debt was preserved in commits `b24f682` and `f760848`.
- Runtime-library debt was recorded in commit `48d4a47`.
- Repository continuity files were preserved in commit `8acf0fa`.
- The wrapped-linear FP32 run completed 1,000 updates before Qwen integration.
- Pinned environment:
  `C:\tmp\phase_prime_1k_worktree\.venv`; Torch
  `2.14.0a0+gitb1b3de0`, CUDA 13.3, Git `b1b3de07761d51bdaedde6ecb192761e40712cff`.
- `uv run --active --no-sync` selects that pinned environment without replacing
  it.
- Hugging Face Hub 0.36.2, safetensors 0.8.0, and Transformers 4.57.6 are
  installed in the pinned environment.
- Integrated source originated from the preserved worktree
  `C:\tmp\phase_prime_1k_worktree`, branch
  `carters_intern/qwen3-three-inputs-1k`, HEAD `ac975fc`; the original worktree
  remains unchanged.
- Prepared-input manifest SHA3-256:
  `df34f39c0d1093445174a94ae84e21569ff9682ca0469c96d4c2d1793f2e81b8`.
- Accepted run:
  `qwen3_nano_pretrained_embedding_math_scifi_l12_w352_i1179_1k_seed5024853525237355514__2026-08-08_19-10-49_NYC`.
- It completed step 1,000 in 299.77 seconds wall time with terminal BPB 1.8290
  train, 1.9414 IID validation, and 1.8039 OOD validation.
- Dashboard: `http://127.0.0.1:6014/`; the accepted run is indexed complete
  with zero parse errors. Commits `6398c25` and `67b52b3` add its launcher and
  NDJSON journal compatibility.

## Decisions and evidence

- Run the pretrained-input treatment, not the raw-byte arm. The implemented
  path compacts active Qwen source token IDs, stores selected frozen embedding
  rows, projects 1,024 dimensions to width 352, and trains a fresh nano
  backbone and untied decoder.
- Use full FP32. It removes precision as a confound and should fit the RTX 3060
  at this model scale.
- Record measurements every update, publish approximately every two seconds,
  validate every 25 updates, and schedule checkpoints independently on the
  logarithmic grid.
- Generated corpus/token/embedding artifacts remain data, not Git source.

## Rejected approaches

- Do not execute the experiment from a frozen `runs/source_snapshots` tree.
- Do not invoke a hard-coded Python executable directly; invoke through UV.
- Do not launch the existing byte-only Qwen launcher.
- Do not conflate measurement, validation, and checkpoint cadence.
- Do not deserialize arbitrary checkpoint pickle code.

## Remaining explicit debt

- Generated prepared-input directories remain deliberately untracked data:
  `data/phase_prime_inputs_v1/` and `data/qwen3_pretrained_inputs_v1/`.
- The shared typed experiment-runtime extraction remains open in
  `DEBT_JOURNAL.md`.
- Not all local branches are pushed. Do not claim otherwise; push only after
  Carter explicitly requests that Git operation.

## Admission gate

The accepted run passed every gate: prepared manifest hashes verified; source
and launcher were committed; UV selected the pinned patched Torch/CUDA runtime;
the FP32 eager/compiled loss-gradient comparison passed; all 1,000 measurements
and terminal validations were finite; and the dashboard indexes the NDJSON
journal without parse errors.

## First commands after restart

```text
git status --short --branch
git log -6 --oneline --decorate
uv run ruff check <changed Qwen paths>
uv run pyright <changed Qwen paths>
nvidia-smi
```
