# Design Journal

Author: Carter Schonwald

Newest entries go first. Entries describe proposed or accepted design decisions,
not measurements. Keep each entry to one to three paragraphs; longer designs
belong in timestamped, content-addressed files under `notes/`, referenced here
by a stable descriptive link.

## 2026-08-18 — Unit versus ambient scale is one matched native-complex axis

The first layer comparison uses one native-complex block implementation and two
persistent-scale policies. The `unit_complex` arm globally L2-normalizes at
token entry and after each attention and MLP residual sum. The
`ambient_complex` arm keeps the same inputs, fixed unitary rotations, sigmoid
Hermitian attention, complex MLP, parameters, initialization, residuals, and
decoder interface, but performs none of those normalizations. Both arms retain
global complex phase and use no separate magnitude channel at readout.

The ambient arm may develop a multiplicative radius process: layerwise positive
norm gains add in log-radius coordinates and could produce a log-normal-like
bulk. Raw Hermitian sigmoid logits also scale with query/key radii, so radial
spread may couple to gate saturation. This is a hypothesis, not a selected
distributional model. Measure per-boundary log norms, log-norm increments,
sigmoid saturation, finite/overflow counts, loss, gradients, and throughput.
The Hermitian content score is invariant to a shared unitary rotation of its
projected query and key; sigmoid alone does not make the complete attention
module radially symmetric, especially because coordinate modulation is a
separate score term.

## 2026-08-18 22:47 NYC — Persistent phase state is a native-complex unit vector

Each token state is `u in C^d` with one global constraint `||u||_2 = 1` across
the selected feature axis. Positive input scale is absent; global phase remains
observable. Thus the state is the complex sphere `S^(2d-1)`, not the
coordinatewise torus `(S^1)^d` and not `CP^(d-1)`. Tensor storage is `[..., d]`;
the mathematical column-vector action `u' = Q u` executes as `F.linear(u, Q)`.

The sphere is not closed under addition. Complex weights and intermediate
activations instead live in the ambient vector space `C^d`; a nonunitary map or
residual computes there and then globally renormalizes its nonzero result. A
unitary map stays on the sphere directly. Finite, nonzero norms are enforced in
compiled CUDA by a device-side asynchronous assertion, not a host synchronization
or fabricated fallback. Learned/derived gains and scalar cross-writes remain
later extensions, not fields of the first state.

## 2026-08-18 21:54 NYC — Cartesian complex semantics no longer inherit the polar timing penalty

The historical `55.5` versus `25.1` updates/second smoke compared an ordinary
paired-real tensor block with an equal-total-parameter native complex-polar
block. It did not compare two Cartesian realizations of the same model math.
The corrected benchmark uses one three-layer phase-coupled block stack with 18
complex projections, Hermitian attention, phase coupling, radial/phase
feed-forward operations, residuals, final normalization/gauge, a fixed VJP,
clipping, and AdamW. Native `complex64` and explicit float32 real/imaginary pairs
differ only at each complex-linear projection.

Native complex is therefore the default semantic reference for Cartesian
complex algebra, not a representation rejected by the old polar timing. A
paired-real semantic lowering remains useful as a compiler/backend treatment:
on the admitted official nightly, native complex wins in both eager and compiled
execution even though Inductor warns that it does not generate complex operators.
Do not introduce a project-local paired-real complex dtype merely to reproduce
semantics PyTorch already expresses; earn it with a compiled lowering that
beats or unlocks operations unavailable to native complex.

## 2026-08-18 20:28 NYC — Phase-native layers may quotient radial scale before rotation

Phase-native does not mean that bare angles must be the storage format. For a
nonzero real or complex vector `v = r u`, the proposed layer semantics may act
on the unit direction `u` and collapse the positive radial factor `r`. This is
the important difference from TurboQuant: its index preserves a scalar norm
because retrieval must reconstruct magnitude, while a neural layer has no mass-
conservation requirement and need not return its incoming scale. The internal
bulk operation can therefore be a shared random orthogonal/unitary rotation
`u -> Q u`. In a strict angle-only treatment, the layer may transiently lift
`theta` to `z = exp(i theta)`, compute `w = Q z` (or `z Q` along the selected
tensor axis), retain `theta' = arg(w)`, and discard every output magnitude
`|w_j|`. Unitarity of the internal operation does not oblige the persistent
state to retain the rotated vector's magnitudes. Keeping a unit direction,
reprojecting to coordinatewise phase, adding a learned/derived output gain, or
writing scale into a separate scalar channel are distinct treatment axes.

A globally unit-norm vector on a real or complex hypersphere must not be
identified with the existing coordinatewise unit-complex torus. Nevertheless,
`arg(Q exp(i theta))` is a lawful nonlinear torus endomap: `Q` need not itself
preserve coordinatewise unit magnitude because phase projection is an explicit
part of the layer. Angles are the persistent state in that treatment;
real/imaginary or Cartesian coordinates may be transient implementation values.
The refactor must expose direction/rotation/projection independently of storage,
then test the sphere, complex-sphere, and projected-torus realizations explicitly.
The 1,828-line polar cone/angle experiment currently entangles these semantics
with corpus, training, checkpoint, and CLI code; reusable layer/state machinery
belongs in library modules while the experiment harness remains outside them.

## 2026-08-16 — Usable information density is the project objective

The project asks how an LLM-type model can carry and use more information per
declared unit of resource. Phase state, compact operators, structured routing,
and algebraic recurrence are candidate mechanisms rather than ends. Every
density claim must fix an empirical numerator and a denominator such as
parameters, stored bytes, activation/state bytes, memory traffic, or compute;
decoder, routing, and representation-transfer costs remain inside the budget.
The primary behavioral numerator is decent held-out bits per byte together with
high completion coherence. Raw code-space cardinality without held-out use is
not an information-density result; exact reconstructive and compositional tests
are mechanism evidence in service of the applied target.

## 2026-08-16 — Repository conformance has no grandfathered red state

The current Python tree must pass one direct Ruff lint/format and strict Pyright
gate; pre-standard files do not receive hash-pinned formatting exemptions.
Repository verification runs the complete test suite with bytecode, pytest
cache, and temporary outputs redirected to scratch, and fails if an exact Git
status/patch witness differs afterward. The gate protects scientific work from
workflow friction; it is not a compatibility layer or an archival policy.

## 2026-08-16 — Evidence publication is a typed, replayable boundary

New evidence-producing entrypoints must capture their own current local Git
state and explicit content-hashed source closure before work, then recapture
both at publication. Dirty execution is permitted only when the declared source
bytes are published individually and bundled; a status or patch digest alone is
not reconstructive. Verification-only outputs use `evidence_snapshot`, while
continuable optimizer state uses `resume_checkpoint` with explicit parent
identity. Historical formats receive no compatibility layer.

Shared evidence code owns canonical JSON, content-addressed naming, atomic
publication, deterministic bounded bundles, strict inverse header validation,
and source reconstruction. Scientific verification executes the verified
bundled implementation, not current checkout imports. The custom-Torch gate is
read-only and non-building: it binds project/lock/source commit, wheel bytes,
installed origin/files, and Triton into a path-independent admission identity;
`uv run --no-sync` is admitted only after that check passes.

## 2026-08-15 — Exact GF257 NTT separates factorization structure from optimization and hardware

Item 3c uses the primitive generator `3` of `GF(257)` and exact roots of every
power-of-two order through 256. Independent quadratic direct definitions check
the radix-2 forward transform, inverse, and circular convolution. CPU residues
use int64 only for safe exact products and reductions; compact storage and CUDA
lowering remain item 5 and cannot inherit a factorization-structure conclusion.

The reusable butterfly is identified by exact finite-field system
identification from local stage observations at lengths 2–16, then executed at
lengths 32–256. Compare analytic, one shared inferred core, separately inferred
logical-prefix cores, a cyclic seen-stage-balanced bank, and the shared core
copied into eight independent storage slots. Prefix and balanced banks receive
separate fresh random invertible initializations; stages four through seven get
zero observations. Report exact mismatch counts, first-divergent stage,
coefficient identity, inverse-from-direct, true roundtrip, convolution, and
all exposure/resource counts. No floating surrogate participates in the
conclusion.

## 2026-08-15 — Fourier selection and external oracle are explicit axes

Fixed-step optimizer endpoints are not automatically treatment outputs. Each
trained Fourier arm selects the pre-update state with minimum fixed-panel
training objective, without reading evaluation data, while the post-final-
update state and its complete evaluation remain in the same checkpoint. The
verifier regenerates training panels and objectives for both state sets.

The independent direct DFT computes in complex128 even when the learned
mechanism executes in complex64. Training consumes the correctly rounded
complex64 target; evaluation compares complex64 predictions and the analytic
factorization directly against the complex128 reference. Roundtrip and Parseval
remain complementary checks, not substitutes for phase-sensitive agreement.

## 2026-08-14 — First Fourier recurrence treatment holds out entire stages

The first item-3b treatment uses native complex storage and analytic radix-2
twiddles while learning only the shared two-input/two-output butterfly core.
Train complete transforms at lengths 2, 4, 8, and 16; lengths 32, 64, 128, and
256 add genuinely uninstantiated logical stages. Learned twiddle schedules and
paired-real storage are later orthogonal axes, not bundled into this result.

Compare an exact analytic oracle, one learned shared core, an ordinary
stage-specific prefix bank, a cyclically balanced bank over only the four seen
stages, and the learned shared core copied into fresh untied stage storage.
Stages four through seven remain untouched in both independent banks. Report
parameter/query/application budgets and test direct DFT agreement, inverse,
Parseval, circular convolution, and error after every stage. Use separate fresh
OS-CSPRNG roots for initialization, training panels, and evaluation panels.

## 2026-08-14 — Recurrence tests hold out instantiated positions or stages

Balanced exposure across every physical cell is an optimization diagnostic,
not an extrapolation control: it can determine whether an unshared bank learns
the shared local computation when every cell is taught, but it cannot support a claim about
new positions. A recurrence claim requires executing the learned finite computation at
positions or factorization stages that were not instantiated or queried during
training. Transporting one learned cell into fresh untied storage is a separate
executable check of inference reuse.

Cyclic placement bundles two mechanisms: balanced teacher-role exposure and
interface pressure. Every physical cell must communicate with many neighboring
cells and occupy the output-anchored final-carry role, suppressing the
position-specific latent carry gauges that a prefix-only bank may co-adapt.
Describe this as translation augmentation inducing an interoperable local
protocol, not as marginal exposure matching alone.

Apply the same boundary to factored Fourier and NTT tests. Seen-stage balanced
controls may diagnose optimization, but held-out radix-2 stages remain
physically unexposed. Parameter count, target queries, local applications, and
wall time are reported separately; exposure matching is not mislabeled compute
matching.

## 2026-08-14 — Calculator, FFT factorization, and NTT are distinct tests

The latent-carry calculator, factored complex Fourier transform, and exact
GF257 NTT share a question about reuse of the same local computation at greater composition
depth, but they are different experimental entities. The calculator tests a
full-adder cell reused across positions. The FFT test reuses radix-2 butterfly
structure across additional stages and lengths, with twiddle provision as an
explicit axis. The NTT mirrors factorization in exact arithmetic through length
256 and must not be treated as CUDA evidence.

Each produces separate artifacts and conclusions. A result from one may
motivate another but cannot stand in for it. Item 3 runs in that order before
typed program recovery resumes.

## 2026-08-14 — Exploratory engineering outcomes are not biological failures

An exploratory execution produces an observation. A declared gate may be met
or unmet; the outcome may expose a bad test, a bad mechanism-task match, an
accounting defect, or a useful mechanism. Do not collapse those entities into
“the model failed” or treat one engineering probe like organismal fitness.

Mechanism attribution requires multiple paired replays of every motivating
instance with one variable changed, followed by multiple fresh-root
replications. Independent cross-examiners attack attribution and test match
before any interpretation changes. Cross-seed differences alone are not causal
evidence.

## 2026-08-14 — Typed recovery requires a new paired experiment

Item 4 is a protocol redo, not another replication of the old treatment. A
sparse event is a paired counterfactual: clone identical model and optimizer
state, train the unchanged incumbent and one-swap candidate on identical data
for identical steps, then compare them on an admission panel. Rejection retains
the trained incumbent, not the stale pre-event state. Birth evidence is scored
in the replacement context, not beside the atom it proposes to replace.

An exhaustive one-swap pass is a non-interventional diagnostic: it ranks the
controller's chosen swap against every legal swap from the same state but does
not choose the retained branch. Admission data are adaptive and cannot be
reported as final evaluation. Final short-depth evaluation uses an untouched
panel; depths 64 and 128 reuse the same initial states. All diagnostic branches,
target queries, and retained versus discarded training work are counted.

## 2026-08-14 — RETRACTED: family cooldown is not program evidence

The five-event family cooldown introduced at `6c0bc0c` is retracted. Five came
only from the number of other slots. It was event-order choreography fitted to
one trace, not causal evidence about a live atom or dormant candidate. Carter
rejected it in chat, and the live implementation is removed.

Calibration three used fresh roots, not the earlier motivating roots, so its
three-of-six recovery cannot measure the cooldown's effect. Any future policy
change motivated by an unmet gate must first replay every motivating root with
only that policy changed, then use fresh roots to test generalization.
Cross-seed outcome differences are not mechanism attribution.

## 2026-08-14 — Calculator sharing result requires exposure-matched controls

The preserved shared-versus-positionwise calculator execution used 16 shared
parameters versus 480 positionwise parameters. Only positionwise cells zero
through three received gradients; cells four through twenty-nine were untouched.
The least-significant cell also never observed carry-in one, while the shared
cell pooled carry contexts across positions. Its unseen-width result therefore
demonstrates reusable parameter tying under pooled exposure, not a matched
recurrence-versus-memorization mechanism comparison.

Revalidation needs multiple new instances and separates two mechanisms:
balanced local input support at trained positions, and transport/reuse at new
positions. Report coefficient movement and input-triple exposure per position.
Preserve the old execution and narrow its interpretation; do not erase it.

## 2026-08-14 — Typed CML separates retirement evidence from birth evidence

Typed population events no longer divide birth RMS by a clipped deletion cost.
They first rank live family slots by the signed held-probe loss change under
actual identity replacement, selecting the most harmful or least helpful live
atom for retirement. Within that family only, dormant whole atoms are ranked by
exact per-example zero-gate RMS. The event records both quantities separately.

Protected probation and held-out validation still decide whether the swap is
admitted. This keeps causal units and physical dimensions distinct, eliminates
the zero-denominator score explosion, and reduces a full 58-candidate scan to at
most the 15 dormant alternatives in one family.

## 2026-08-14 — Typed recovery begins with an exploratory wind tunnel

The first item-4 execution is calibration, not confirmation. Every arm sees the
same noisy depth-one-through-eight endpoints and clean validation panels. Fixed
depth-64 and depth-128 panels report normalized MSE alongside raw MSE and
maximum error because the contractive teacher makes vanishing raw target energy
a misleading success criterion.

The run charges mutable real scalars, optimizer steps, selector probes, accepted
births, scalar churn, and wall time. It may tune constants or expose a broken
task. It cannot satisfy the preregistered median-F1/exact-recovery or sample-
efficiency gates; those require a separately frozen multi-seed follow-up.

## 2026-08-14 — Paired-real typed execution has a native-complex reference view

The recovery dictionary's physical execution is the paired-real realization.
A native-complex parameter view of the same six coherent blocks supplies the
alternate semantic reference with the same twelve real mutable scalars. It does
not add atoms, state channels, gates, or capacity. Representation admission
requires equal forward values and VJPs plus optimizer-step agreement within
`atol=1e-19`, `rtol=2e-16`; the tolerance covers arithmetic ordering rather than
a semantic approximation.

## 2026-08-14 — Scalar CML preserves its coordinate-level population representation

The scalar-coordinate control carries twelve live scalar keys, Adam moments,
and a four-event newest-aligned Hamming history of mean-per-example task-gradient
energy. Retirement ranks `|w| * (sqrt(v_hat) + epsilon)`. Each collection
samples a bounded dormant candidate set, scores those candidates with exact
zero-gate probes, protects newborn coordinates for a declared event count, and
charges every probe and optimizer step.

This arm may split the two coordinates of a typed atom and may admit an illegal
sentinel. That is the intended scalar-selection failure mode, not a bug to filter
away. Dense Adam, dense radial block shrinkage, and the generic recurrent MLP
share the endpoint task; the MLP and dense typed model each own exactly 128
mutable scalars.

## 2026-08-14 — Typed CML probes interventions; scalar CML may break atoms

The typed controller keeps exactly six live two-coordinate blocks. Dormant
atoms retain immutable recipes but no values, gradients, or optimizer moments.
Retention is the measured loss change when a compositional slot is replaced by
identity. Birth evidence is the RMS of exact per-example zero-gate gradients
for a dormant whole block, followed by protected live probation and validation
before admission.

The random birth/death control shares live allocation, optimization, probation,
and acceptance mechanics but proposes uniformly. The scalar-coordinate lineage
instead owns twelve individually addressable scalars; it may split a valid
block or select an illegal-signature sentinel, and those failures remain visible
in support metrics. Its population lifecycle is still pending implementation.

## 2026-08-14 — Typed recovery has six ordered family slots

The common item-4 model composes exactly six family slots in declared order.
A hard sparse word owns one coherent two-coordinate atom in each slot; dense
and group-shrinkage controls may superpose multiple whole legal atoms within a
slot. No controller may reorder families or move an atom across its declared
family boundary. Empty slots are representable for causal deletion probes.

This model boundary contains no controller policy. Typed CML must earn changes
through whole-block remove/birth interventions, the random control receives the
same event budget, and scalar CML selects individual basis coordinates so its
unit of selection remains visibly different. Reporting the largest dense block
per family does not turn a 128-scalar dense allocation into a sparse controller.

## 2026-08-14 — Execution seeds are fresh, named, and domain-separated

Every new program execution elects fresh 256-bit roots from the operating-system
CSPRNG and logs the complete named roots and entropy provenance. Training and
model initialization share only the root required to match the same logical
random objects across arms. Evaluation, diagnostics, controller proposals, and
other non-training randomness use separately elected roots; deterministic
substream derivation happens only beneath the owning root.

Recorded roots are replay inputs, not source defaults. Historical artifacts
retain the seed-selection procedure under which they actually ran. In particular, the completed
shared-versus-positionwise result remains evidence from its recorded single-root
execution, while future launches of that runner use separate fresh training and
evaluation roots.

## 2026-08-14 — Typed recovery starts with an operator word, not a model app

The first six-of-64 substrate is a reusable product-state operator library. Its
phase-pair, scalar, carrier, and control channels remain distinct; each atom owns
a coherent two-coordinate parameter block plus a declared read/write signature.
The 64 legal atoms span six families. A teacher composes one atom from each
family as an ordered noncommutative word, while rotated bases of the same
two-dimensional operator span carry explicit equivalence-class identities.

Eight illegal-signature sentinels are outside the legal dictionary and fail
before execution. They diagnose untyped controllers; they are not extra legal
atoms smuggled into the advertised 64. The current CPU float64 paired storage is
an inspectable recipe representation, not yet the paired-real experimental arm.
Controller policy, lifecycle, persistence, and experiment orchestration remain
outside the atom library.

## 2026-08-14 — Fourier recurrence control changes only coefficient tying

The latent-carry calculator comparison trains the shared recurrent Fourier cell
and an unshared position-indexed cell bank on the same complete addition panels
at widths two through four. Both arms use the same scalar carry interface, two
outputs per bit, Adam configuration, initialization stream, training exposure,
threshold decoder, and evaluation pairs. The intentional difference is one
`2 x 8` coefficient table reused at every position versus one independent table
per position; parameter count is therefore an explicit treatment consequence,
while recurrent state width stays matched.

Report exact fit on trained widths separately from width-eight exhaustive and
widths 9, 16, and 30 sampled evaluation. Positions beyond the training range in
the unshared bank remain initialized but untouched. Thus unseen-position failure
is the memorization control's intended topology test, not missing training data
to be silently repaired.

## 2026-08-11 — Block AttnRes attends over accumulated layer outputs

The Block AttnRes arm follows the paper's layer-output recurrence rather than
mixing old residual states: attention and feed-forward are the 34 individual
layers, four outputs form each completed block, and the final short block gives
nine block summaries.  Every layer softmax-attends over the token embedding,
completed block sums, and—except at a block start—the evolving current partial
sum; a final learned mixer aggregates the embedding and all nine completed
blocks.  Pseudo-queries initialize exactly at zero, so source weights begin
uniform.  Phase coupling belongs to the attention-layer output, not a hidden
extra residual edge.  This is distinct from the static two-back simplex.

Each mixer adds one real C257-basis covector and one phase-pair-shared RMS gain,
for 13,510 parameters and 20,040,413 total.  The covectors receive an explicit
`1e-5 * mean(abs(query))` L1 term; all regularizer components and configuration
are checkpointed separately.  The paired RMS gain adapts the paper's RMSNorm
without giving real and imaginary coordinates arbitrary independent scales.
Reference: <https://arxiv.org/pdf/2603.15031>.

## 2026-08-11 — Train the half-prime candidate without side embeddings

The exact 20,026,903-parameter candidate trains in FP32 by default on the same
guarded byte-corpus partitions as the dense controls, but its compiled graph
accepts bytes and targets only: it never constructs the ignored semantic or
open-arc facts.  Its objective is byte cross-entropy plus an explicit
`1e-4 * mean_k |z_k|` radial group-L1 term over informative bins `k=1..128`;
the real DC sink is excluded.  Every checkpoint records consumed sampler and
RNG state, primitive model/training configuration, critical source and corpus
hashes, both fixed codebook hashes, Git identity, precision, optimizer groups,
and the likelihood and regularizer measurements separately.  The independent
two-back simplex remains a named two-parameter arm rather than entering base.
The project pins Torch to Carter's fork at full Git commit
`b1b3de07761d51bdaedde6ecb192761e40712cff`, whose patched Inductor behavior is
a mandatory data-integrity dependency until the fix is upstream.  The wheel is
a local build/cache artifact—not repository content—while uv records the source
commit and the canonical repository owns its installed environment.

## 2026-08-11 — Two back-skips complete one three-path residual simplex

A named projective-model arm mixes the current residual with its two preceding
states as `x_mix = (1-w1-w2)*x + w1*x[-1] + w2*x[-2]`.  The implementation uses
`softmax([0,a,b])`, so two learned logits determine all three nonnegative
weights and their sum is exactly one without clipping.  The triangle inequality
bounds the mixed norm by the same convex combination of source norms.  It
initializes at weights `[0.95,0.025,0.025]` and leaves the deterministic base
architecture unchanged.

## 2026-08-11 — Restrict the prime representation to two exact halves

The language candidate remains `C257`; neither 129 nor 514 becomes its semantic
modulus.  Its spectral restriction keeps `k=0..128`, DC plus one representative
of every conjugate pair `k <-> 257-k`.  Its projective restriction represents
each retained character by
`theta[r,k] = pi*(r*k mod 257)/257` in the half-circle fundamental domain
`[0,pi)`.  Operators observe only the doubled invariant
`a[k]*exp(2*i*theta[r,k])`, never naked first-harmonic sine or cosine.  These
observations are exactly the 257-dimensional real `C257` Fourier frame: one DC
coordinate plus 128 real pairs.

Learned bin radii receive radial group L1.  The sole DC coordinate is one signed
real coefficient at fixed phase zero, not a padded complex lane: blocks may use
it as a mutable per-token signal sink, while terminal normalization, readout,
and informative radial L1 exclude it so terminal DC perturbations are exactly
logit-null.  The `C514` oriented lift explains chart carries and the old
full-circle perfect shuffle, but it is not an input embedding or model domain.
The rejected dense controls remain ordinary-`S1` evidence; the candidate must
keep the half-prime interpretation and doubled observation map through
attention, feed-forward transport, and readout.  A literal two-root guard band
around a chosen chart seam is a separate noise arm: it sacrifices exact `C257`
completeness and must rotate the seam across repeats to distinguish guard-band
robustness from an arbitrary coordinate advantage.

## 2026-08-11 — Sample complex update cones around Adam

One homogeneous Fourier bin denotes the complex value
`z = a exp(i theta)`, with gauge `(-a, theta+pi) ~ (a, theta)`.  Adam supplies
the ordinary complex displacement `Delta z`, which is both the axis and natural
scale of an update cone.  Candidate zero is the exact Adam displacement; other
candidates sample a nonnegative radius and a wrapped angular offset around
`Delta z / |Delta z|`, then retract to the compact projective chart.  At a zero
displacement the axis must come from recorded optimizer momentum or an explicit
isotropic proposal—never an invented fixed direction.

Radial L1 is the phase-symmetric complex group penalty and uses the proximal
map `z <- max(1 - tau/|z|, 0) z` after a proposed step.  Continuous Gaussian,
clipped/truncated Gaussian, and lattice/discrete-Gaussian cone distributions are distinct
experiment arms.  The existing greedy best-of-k rollback is a capability-search
heuristic; a small full-table calculator may separately use a
Metropolis-Hastings forward/reverse proposal correction.  Clipping,
state-dependent Adam scaling, and changing optimizer moments all enter that
proposal density and may not be silently treated as symmetric.

The first trainer arm therefore uses fixed-probe greedy rejection, not Hastings.
It samples one global parameter-space cone around the exact AdamW displacement,
keeps AdamW as candidate zero, and makes zero displacement absorbing rather than
adding an unrecorded kick.  Clipped-Gaussian and centered-binomial marginals are
separate seeded distributions; the latter is only RLWE-like as a discrete noise marginal,
with no ring or cryptographic claim.  Probe-sampler and proposal RNG states are
checkpointed so resume reproduces the proposal sequence exactly.

## 2026-08-11 — Projective C257 induces a rotary two-cover

The projective-friendly root coordinate is `theta_r = pi*r/257`, so its doubled
observable is the ordinary character `exp(2*i*theta_r) = exp(2*pi*i*r/257)`.
The oriented half-angle lives in `C514`: after 257 generator steps it reaches
the same ray with opposite sign, and after 514 it returns.  `C514` is justified
only as the canonical coordinate two-cover whose `C2` sign is gauge; the
semantic quotient remains prime-order `C257`.  In a chosen chart this sign is a
rotary carry: addition reduces modulo 257 and flips the oriented lift exactly
when it crosses the modulus.

Projectivizing the old full-circle coordinate instead applies the automorphism
`r -> 2*r mod 257`.  Ordering those rays multiplies by `2^-1 = 129` and yields
the near-antipodal perfect shuffle `0,129,1,130,...,127,256,128`.  Its lift bit
alternates except at the one seam forced by an odd cycle.  This is Gray-like,
not a standard Hamming Gray code unless the remaining coarse index is itself
Gray encoded.

## 2026-08-11 — Full C257 bank controls the 129-bin real-spectrum basis

The full-spectrum control assigns the 256 nontrivial complex characters of
`C257` to 256 byte-input phase lanes, followed by the existing three semantic
fact lanes and four zero-initialized lanes.  Its complex Gram matrix is
`257 I - 1`: every byte has equal norm and every distinct pair has the same
inner product.  This dense control is an ordinary `S1` representation, not a
projective one: it fixes unit amplitude while the residual and attention expose
naked first-harmonic sine/cosine observations, which change sign under
`theta -> theta+pi`.  The attention score also has a doubled harmonic, but that
does not make its first-harmonic content, value, and residual paths gauge
invariant.  Because each phase is exposed through both sine and cosine,
characters `k` and `257-k` are a real-conjugate pair.  The natural
real Fourier candidate therefore uses the 129 bins `k=0..128`: the trivial/DC
character plus one representative of each of the 128 nontrivial conjugate
pairs.  The 256-character arm is an overcomplete full-spectrum control, not the
minimal attention-facing basis.  This is a basis count, not an attention-tensor
width or a commitment to 129 ordinary real scalars.  The projective candidate
must instead store a homogeneous unit `(a, theta) ~ (-a, theta+pi)` and expose
only its gauge-invariant real observations `(a cos(theta), a sin(theta))`
throughout its operators; changing only the embedding table would not suffice.
Any learned real amplitude `a` receives explicit named L1 pressure, while a
fixed phase-only basis adds no learned real magnitude.  Compact phase noise is
modeled as wrapped group
diffusion and measured by circular/projective geodesic error: compactness bounds
state drift and the quotient absorbs gauge flips, while the sparse amplitude can
collapse an unreliable direction toward zero.  It does not prevent large-noise
aliasing, which remains an explicit robustness threshold rather than an assumed
benefit.

Lane assignments describe only the embedding's initial condition.  Every one
of the 263 residual lanes is mutable from the first block, and every attention
carrier slot receives learned content turns computed from all 526 sine/cosine
residual observations.  No lane remains reserved, and no persistent workspace-
capacity claim follows from sparse versus dense initialization.  The current
attention implementation expands the residual to 481 direct-plus-character
carrier slots; neither 263 nor 481 is the count of independent real `C257`
Fourier bins.

The first causal screen changes only byte input.  Its serialized
`centered_orthogonal_bits` arm is the fixed, projective-friendly `C2^8`
byte-factorization control:
eight independently recoverable prime-order binary coordinates exactly encode
the 256 byte values without learned embedding parameters.  `centered` names
only its symmetric projective chart representatives `-pi/4,+pi/4`; it does not
assert that the `C257` arm is uncentered.  This non-`C257` construction is a
minimal information-complete control, not a candidate geometry.  Its codebook
and projective-distance decoder are projective-friendly; the intervening
first-harmonic residual model is not globally gauge-invariant.  The screen
retains the learned 526-to-8
phase readout and projective phase-distance decoder, FP32, seed/data/schedule,
and a named matrix treatment at the existing 23,284,836-parameter tier.  A
one-step compiled preflight precedes the 1,000-update screen; only evidence
against the `C2^8` control can promote it to the 10,000-update training
tier.  No spectral-entropy penalty is applied: the fixed complete bank has
neither a regularizer coefficient nor the constant-embedding degeneracy of the
mod-97 learned-codebook prior.
The support-matched control independently permutes roots 1 through 256 within
each of the 256 full-spectrum lanes using a fixed recorded seed.  It exactly
preserves every lane's root marginal, input support, parameter count, and decoder
while breaking the character homomorphisms and regular-simplex Gram-matrix identity.
Comparing these two dense arms distinguishes algebraic structure from merely
filling the residual; a subsequent 129-bin arm tests removal of conjugate
duplication without confusing that question with the dense-control result.

## 2026-08-11 — Certify the learned adder by exact half-grid recovery

The trained Fourier full-adder becomes a reusable exact circuit only when every
learned coefficient lies within a declared tolerance of the unique analytic
half-integer Walsh coefficient table.  Certification rounds to quantum `1/2`,
rejects excessive displacement, and rejects any other half-grid circuit rather
than treating task accuracy as identity.  The certified checkpoint records the
source checkpoint and hash, maximum displacement, tolerance, exact coefficient
match, source hashes, Git state, and FP32 evaluation.

Exhaustive agreement on all eight `(left, right, carry_in)` rows is the induction
step for arbitrary finite-width ripple addition; the zero initial carry is the
base case.  Exhaustive eight-bit and sampled wider evaluations remain useful
implementation diagnostics, but they are not substituted for that proof.  The
archive bundles the original learned checkpoint, certified checkpoint, result,
and exact source snapshots so both the training result and its reconstitution
remain independently inspectable.

## 2026-08-11 — Factor the wrapped pi treatment into two causal axes

The recovered wrapped-linear result is now split into independent FP32 controls:
`matrix_learning_rate_pi` multiplies only compact-matrix angle LR by `pi`, while
`matrix_gradient_pi` multiplies only their gradients before global clipping.
`matched_effective_step` remains the combination and `shared_angle_step` remains
the historical control.  All ordinary phase offsets and nonmatrix parameters
retain the base learning rate and unmodified gradients in every arm.

LR-only tests whether effective coefficient displacement explains the recovery.
Gradient-only tests the otherwise mostly Adam-scale-invariant gradient factor's
effect through global clipping and optimizer epsilon.  The same seed, data
sequence, FP32 precision, schedule, and terminal evaluation make the four arms
an exact causal panel rather than new hyperparameter searches.

## 2026-08-11 — Phase calculator starts with a learned Fourier full adder

The first calculator cell gradient-trains two outputs over all eight Fourier
characters of the three input bits `(left, right, carry)`, then reuses that one
cell as a ripple-carry circuit.  Exhaustive local and eight-bit evaluations plus
sampled unseen widths separate successful cell composition from training loss.
The stronger `end_to_end_addition` arm removes local carry labels and trains the
same shared cell only from whole-addition answers at widths two through four;
every intermediate carry is latent.  An unshared per-position circuit remains
the memorization control for later topology-ablation work.

The runner snapshots its sources and records their hashes, Git commit and dirty
fingerprint, seed/config, FP32 precision, learned coefficients, checkpoint hash,
and evaluation results.  It emits individual content-addressed artifacts plus a
ZIP containing sources, checkpoint, and result, so later evaluation does not
depend on the live worktree.

## 2026-08-11 — FP32 is the default epistemic baseline

PrimePhase training and its suite launcher now default to FP32.  Reduced
precision remains an explicit throughput treatment: BF16 was faster on the RTX
3060, but it is not silently mixed into geometry experiments while numerical
faithfulness is itself under study.  Every run continues to record its actual
parameter/compute/loss dtype, so an explicit BF16 arm remains reconstitutable.

## 2026-08-11 — Dancing versus shuffling isolates wrapped optimizer coordinates

The next matrix cell is FP32 `wrapped_linear_matched_effective_step`.  It keeps
the executed wrapped coefficient map `w=theta/pi` and changes only how its
matrix angles enter AdamW: multiply their recovered pre-clip gradients by
`pi`, and multiply only their learning rate by `pi`.  Ordinary phase offsets,
compact amplitudes, biases, and readout parameters retain the historical base
learning rate.  This is distinct from globally raising LR and from the
historical `shared_angle_step` control.

The cell tests whether wrapped-linear's FP32 deficit is mostly optimizer
coordinate scale: `dw/dtheta=1/pi` shrinks both its contribution to global
gradient clipping and its effective post-Adam coefficient movement.  A failure
to approach the sine-centered FP32 trajectory rejects that simple explanation
and points toward the wrapped seam, gradient history, or another interaction.
The separate BF16 forward-resolution repair remains a correctness fix, not a
causal axis in this FP32 comparison.

## 2026-08-10 — Packet boundaries by grapheme, emission by byte

Accepted (Carter, live): class-run packet tokenization segments at grapheme
boundaries — encoding-aware by construction, which discharges the CP1252
classifier-on-UTF-8 debt at the boundary layer — while the packet
microdecoder emits raw bytes, whose 256-symbol alphabet is total. Words and
graphemes remain emergent spellings, never enumerated vocabulary classes; a
novel character at test time is a new byte spelling, not a missing row. The
closed-alphabet caveat of character-level emission (a 147-code-point corpus
alphabet has no row for an unseen character) is thereby scoped away, and all
measured byte-BPB panels remain directly comparable.

## 2026-08-09 00:56:19 NYC — Circle input keeps the historical Phase decoder exact

The admitted input-isolation cell uses the ordered 256 byte points at roots 1
through 256 of the order-257 circle, repeated across the 260 mutable input
lanes, while retaining the historical basic Phase output parameterization unchanged. That
output parameterization is the learned `526 -> 8` observer over sine/cosine of all 263 final
phases, followed by fixed centered orthogonal projective byte arrangements,
the joint norm of eight projective-ray distances, and one 256-way categorical
loss with logits `-4 * distance`.

“Historical” includes Xavier-normal observer weights with gain `sqrt(2)` and a
zero bias. The direct-last-eight categorical head remains a distinct future
treatment. Full identity, CUDA parity, and the runtime admission boundary are
in [the treatment admission](notes/root257_repeated_input_historical_projective_admission_v1_20260809T005619NYC_899f9cd982e8.md),
SHA3-256
`899f9cd982e8943569e3c41a518d7d4fb6ebd053d757d5537ce811bb1141c770`.

## 2026-08-08 23:34:55 NYC — Next cell isolates repeated root-257 input

After both direct circular output parameterizations converged toward the same exchangeable
one-harmonic chorus, the next information-gaining singleton cell keeps the
repeated fixed root-257 input but restores the established learned
`526 -> 8` projective-bit output head. This is the `I1×O0` input-isolation
control: it tests root-257 input/attention geometry without requiring direct
residual voters to remain multimodal.

The dedicated branch is
`carter/wip/productofmadnese/root257-singleton-repeated-input-learned-projective-output`.
Its board identity names the projective codebook, learned observation,
eight-ray joint distance, fixed four-logits-per-radian scale, and the fact that
the schema's root-257 scale argument does not apply. Preparation is not
admission: full-model FP32 CUDA eager/compiled agreement and a one-step
preflight remain mandatory after the live GPU run releases the device.

## 2026-08-08 23:27 NYC — Aligned positive voters collapse exactly to one harmonic

The direct positive-mass decoder is richer than a summed cosine only while its
263 voters retain distinct modes. If all voter phases align, its
`logmeanexp_j(kappa*cos(phi_j-theta_x))` reduces exactly to one oriented cosine
with concentration `kappa`; the retired summed-cosine decoder has the same
family with effective concentration `scale*263`. Equal trust, one shared
concentration, common roots, and one common target make that chorus an easy
permutation-symmetric solution even though the backbone weights themselves are
not initialized identically.

The exact limit, entity separation, full equal-step table through step 275, and
later-cell consequences are preserved in
[Exchangeable Positive Circular Voters Collapse Back to One Harmonic](notes/root257_positive_mass_exchangeable_chorus_analysis_v1_20260808T232527NYC_982c4e244bbf.md),
SHA3-256
`982c4e244bbf910960aaa6f0260c6d14fa1f5d0e5ac8eb261c7523967047926c`.
Per-lane trust/precision is not automatically a fix: its parameterization and
initialization must actually break exchangeability.

## 2026-08-08 23:12 NYC — Category mass remains categorical through sampling

Each of the 263 residual readouts first emits a complete 256-category distance-
mass vector `m_j(x)`. The direct-mass cell combines these vectors pointwise as
`C(x)=sum_j m_j(x)` and normalizes only afterward:
`p(x)=C(x)/sum_y C(y)`. It never averages readout phases and decodes a midpoint.
Multiple modes remain multiple categorical alternatives until sampling; greedy
decoding selects their maximum. Nearby clusters can still merge when the
distance kernel is too broad, which is a kernel-concentration effect.

The implementation's centered `logmeanexp` logits are exactly the stable log of
that normalized accumulated mass; division by the fixed voter count cancels.
Direct normalization of `C` and `softmax(beta*C)` are distinct combination-function
cells and must retain separate branches and runs. The later double-nested design
remains outside this grid. Full equations, independent axes, and the preserved
interrupted-preflight facts are in
[the category-mass combination clarification](notes/root257_category_mass_combination_clarification_v1_20260808T230933NYC_95b42d00c7be.md),
SHA3-256
`95b42d00c7bed9309e2dd2f06fb41624e4c2eb66f2a8cbe738d5b072b5b7dd27`.

## 2026-08-08 23:00 NYC — Positive circular mass preserves multiple voter modes

The next circular decoder converts each final residual phase's oriented cosine
affinity into full-support positive mass before aggregating voters:
`w_j(x)=exp(kappa*cos(phi_j-theta_x))`, then `p(x)` is globally normalized
`sum_j w_j(x)`. This is a circular radial kernel because
`exp(kappa*cos(delta))` is proportional to
`exp(-kappa*d_chord(delta)^2/2)`. Unlike the retired signed-score sum, opposing
or multimodal voters cannot destructively erase one another before category
decoding; all voter/candidate affinities retain nonzero signed cross-entropy
feedback.

The admitted concentration is one learned positive global `kappa`, initialized
at one and excluded from weight decay. Global positive-mass normalization,
per-voter equal-soft-ballot normalization, and exact two-neighbor barycentric
votes are distinct aggregation/kernel cells. The last has local support and is
not silently substituted for this full-support treatment. Exact scope, runtime,
proofs, and gates are fixed in
[the positive circular vote admission](notes/root257_singleton_positive_circular_votes_admission_v1_20260808T230014NYC_52199fced424.md),
SHA3-256
`52199fced424f74f00185281be1127f58c302ef42e877869e7ba71ada30bcc96`.

## 2026-08-08 22:38 NYC — Direct summed circular output is rank two

The active direct summed-cosine output head factors exactly through one complex
resultant: all 256 logits and their backward error depend on only two aggregate
coordinates. Repeating 263 direct output voters therefore increases coherent
amplitude but does not create independent categorical feedback channels. This
fact applies to the current summed-logit output cell; it does not invalidate
root-257 input geometry or other circular readouts. The proof and equal-step
comparison are preserved in
[Direct First-Harmonic Root-257 Readout Has a Two-Coordinate Error Channel](notes/root257_direct_readout_rank_two_analysis_v1_20260808T2217NYC_2ecc3248adf0.md),
SHA3-256
`2ecc3248adf00a222847eeca1403911e6dd27f19d60957c578a41472337896cd`.

The measured diagonal cell was terminated at step 2,918 after remaining far
worse than the learned projective decoder. Retire this direct summed-cosine
decoder as an underperforming cell; do not infer that repeated root-257 input is
dead until the input-isolation cell runs with the established decoder.

Carter's later double-nested/double-parallel amplification idea is explicitly
outside the currently planned grid. It is not an alias for accumulated positive
votes, projected circular voter banks, multiple output harmonics, or the active
diagonal treatment. Walk the stamped grid first; specify the double-nested
architecture separately later.

## 2026-08-08 — First root-257 singleton treatment admitted

The first named product-grid cell is admitted as a compiled FP32, Euclidean,
fixed-root-257 singleton treatment: 260 repeated input byte phases plus three
semantic facts, all 263 final phases voting through direct summed oriented
circular logits, and a learned raw-resultant positive scale initialized at
`1/263`. Its measurement run is explicitly 10,000 updates / 105,370,000 target
bytes with every-update telemetry, validation every 25 updates, and independent
logarithmic checkpoints. The one-update run remains a gate, never a result.

The exact axes, exposure, numerical evidence, CPU-runtime constraint, preflight
contract, board schema, paths, and dashboard are fixed in
[Root-257 Singleton Summed-Circular Treatment Admission](notes/root257_singleton_summed_circular_admission_v1_20260808T214141NYC_55098ac6ddb9.md),
SHA3-256
`55098ac6ddb9656f66fc5dc75a735fa1e2b1e487b716a57703066c01b23cc29c`.

## 2026-08-08 — Product-of-madness treatments are branch-identical

Every admitted product-space treatment has a complete descriptive identity and
exactly one branch under `carter/wip/productofmadnese/`. Grid sizes and update
counts are planning values until an individual treatment record fixes them;
causal-axis changes create new treatments rather than inheriting unnamed
launcher defaults. The stamped governing correction is
[Product-of-Madness Treatment Identity and Branch Computation](notes/productofmadnese_treatment_identity_v1_20260808T205840NYC_5cd746626d91.md).

## 2026-08-08 — Root-257 byte circles and semantic-class-run product space

The accepted byte coordinate uses roots 1 through 256 of the 257 roots of unity;
root 0 is the typed null/nope/padding state. The initial singleton treatment
repeats the byte root across mutable residual phases, uses the same coordinate
for oriented circular output votes, sums every candidate's residual votes, and
then applies an ordinary 256-way softmax. Projective output remains a lossy
diagnostic because it identifies antipodes.

Singleton segmentation, class-run packing, width/order representation,
structured parallel per-byte output, holistic run distance, fact layout, vote
scaling, and residual use are independent axes. Their controlled panels, branch
topology, verification gates, and unresolved choices are recorded in the fully
stamped root design:
[Wrapped-Byte and Semantic-Class-Run Product Space](notes/rotary_class_run_product_space_v1_20260808T202037NYC_cfad55eabd48.md).
Summed circular logits, normalized accumulated positive votes, scale parameterizations, and
singleton/run output units remain independent experimental cells rather than a
single prematurely selected readout; the explicit matrix and per-cell branches
are in the stamped
[Root-257 Vote-Aggregation Product Grid](notes/root257_vote_aggregation_grid_v1_20260808T205040NYC_8d309cbae072.md).
Input and output encodings are independent axes; fixed versus learned root
locations, shared versus untied geometry, exact resultant computation, the
bounded 16-to-32-cell factorial, 10,000-update admission rule, and coherence
telemetry are specified in
[Root-257 Input/Output Axes and Exact Resultant Computation](notes/root257_input_output_axes_and_resultant_v1_20260808T205328NYC_f8c90e0bde94.md).

## 2026-08-08 — Experiment mechanics are one reusable runtime

Model experiments should not independently implement provenance, measurement
publication, validation cadence, checkpoints, resume, compilation visibility,
or detached process launch. Those mechanisms form one typed runtime; a model
adapter supplies its batches, loss, evaluation, and model-specific metadata.
The evidenced extraction work and its executable discharge test are tracked in
the [Debt Journal](DEBT_JOURNAL.md).

## 2026-08-07 — Fresh prime phase-coordinate model is active

The active build is the newly initialized
[Fresh Prime Phase-Coordinate Model](notes/fresh_prime_phase_coordinate_model_v4_20260807T161059NYC_0e572f64474b.md),
not checkpoint augmentation. It uses a 263-phase residual, 11 blocks, independent
`13 * 37` attention geometry, a 577-wide phase SwiGLU, and batch 41. Initial
residual lanes are eight centered-orthogonal byte phases, word-in-sentence,
sentence-in-paragraph, one seven-way CP1252 class phase, and 252 zero-reference
workspace phases. Every residual lane is mutable from the first block.

Exact context-window position is a separate angle supplied directly to Q and K
at every block as `theta_t = (pi/2)(t+1)/259`; it is not rectangularized through
a learned sine/cosine adapter. Document hierarchy and byte class are initial
token facts only. The output is one joint 256-way byte distribution with no
active coordinate objective. Intrinsic angle parameters are circular and compact
gains remain compact; ordinary mixers remain honestly Euclidean rather than being
mislabeled as phase weights.

## 2026-08-07 — Direct state plus small character convolutions

The 481-wide attention carrier contains all 263 residual phases directly plus 218
derived phases from three- or five-tap integer character convolutions. Distinct
head dilations expose different coordinate scales; layer-specific center rotations
spread coverage through depth. The original phases remain present, so the carrier
is an injective embedding rather than a learned compression.

Pack each 37-lane head with both kinds of state: three heads receive `21 + 16` and
ten receive `20 + 17` direct/convolved lanes. Q and K share the same carrier frame
inside a head before receiving their learned turns.

## 2026-08-07 — Active checkpoint-compatible soft-coordinate treatment

The first build is specified in
[Checkpoint-Compatible Soft Coordinate Treatment](notes/checkpoint_soft_coordinate_treatment_v1_20260807T113411NYC_ccd2869dfeb2.md).
It fixes the treatment at three soft outputs—sequence, word-in-sentence, and
sentence-in-paragraph—while preserving the existing joint-byte decoder. The
exact 0–255 semantic classification table and the precise `sequence_q` map
remain explicit unresolved choices; neither may be silently invented during
implementation.

## 2026-08-07 — Hierarchy ratios are soft signals

The model consumes each hierarchy coordinate only as a value `q` in the open
unit interval. Although corpus preparation may construct `q` from a rational
formula such as `(i + 1) / (k + 2)`, the representation does not preserve an
unreduced numerator/denominator pair and does not promise exact recovery of
unit size. The coordinate supplies graded placement and completion pressure:
larger values suggest that the active word, sentence, or paragraph is closer to
completion. A separate response-progress coordinate is not part of the active
treatment.

## 2026-08-07 — Keep word position within sentence

The first semantic-coordinate treatment omits character-within-word progress
but retains word position within the current sentence. Expose that position as
one soft open-interval coordinate. Source sentence length shapes its training
trajectory, but neither sentence length nor the generating rational's
denominator is represented as a separate exact field.

Generation predicts and feeds back the next soft hierarchy value.
Sentence-within-paragraph remains the coarser accompanying field. Explicit sine
and cosine replicas and response-level progress are not in the first treatment.

## 2026-08-07 — Train coordinate lookup inside the prefix

Represent prefix elements as byte-plus-rational-coordinate records. A training
example may then append a coordinate query whose requested completion is the
byte or span already stored at that position in the prefix. The query target is
looked up from observed context; it is not a requested generation length.

Sample query positions throughout each prefix and score exact returned content.
This directly trains whether the coordinate representation supports addressing,
routing, and copying. The first treatment uses only causal coordinate fields;
soft completion progress is a separate signal rather than part of the lookup
address itself.

## 2026-08-07 — Separate literal-byte identity from semantic source position

The current model's document ordinal and within-document byte offset are not a
semantic document hierarchy. A typed source-geometry product may eventually
include character-within-word, word-within-sentence, and
sentence-within-paragraph coordinates. The first treatment omits the character
field and retains raw soft interval values without explicit sine and cosine
replicas.

The model predicts the next soft hierarchy values alongside the byte and feeds
those values back during generation. No exact sentence extent is required as a
separate field, and no response-progress coordinate is emitted. For
checkpoint-compatible work, literal
prediction remains byte-level. The concrete follow-up is tracked in
[Positive Ideas](POSITIVE_IDEAS.md).
