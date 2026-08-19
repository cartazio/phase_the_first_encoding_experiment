# Positive Ideas

Author: Carter Schonwald

Newest entries go first. Keep each entry to one to three paragraphs. When an
idea needs more room, put the full treatment in a timestamped,
content-addressed file under `notes/` and leave a stable descriptive link here.
An entry records a possibility, not an implemented mechanism or empirical
result.

## 2026-08-18 20:28 NYC — TurboQuant rotation distribution as a phase-layer bulk primitive

TurboQuant normalizes each Euclidean vector, applies one shared random
orthogonal rotation, and obtains a data-oblivious coordinate law: each rotated
coordinate has a concentrated Beta distribution approaching `N(0, 1/d)`, with
near-independence in high dimensions. Its purpose is scalar quantization. The
phase-model hypothesis is different: quotient a layer input by positive radial
scale, rotate its unit direction in bulk, and exploit the resulting structured
coordinate distribution as the native per-layer operation. Quantization is not
required for this hypothesis. A strict angle-only arm may instead use the
induced map `theta -> Arg(Q exp(i theta))`: the unitary is an internal bulk
operation and all output coordinate magnitudes are deliberately discarded.

Fixed versus resampled versus learned rotation, dense Haar versus structured
fast rotation, real sphere versus complex sphere versus unitary-then-phase
projected torus, rotation sharing granularity, row/column application axis,
zero-coordinate policy, and output-scale policy are separate axes. First
compare lawful matched layer maps and distribution/information-flow statistics;
only afterward ask whether layout factorization or nonresonant GPU resource
orbits improve throughput. The coprime bank-orbit microbenchmark remains a
separate falsifiable systems experiment, not evidence that this model primitive
works.

## 2026-08-14 — Factored Fourier transforms as recurrence tests

Train one shared butterfly family on small transforms, then execute more
factorization stages at unseen lengths. Compare it with a per-stage unshared
memorization bank while keeping analytic versus learned twiddle schedules,
complex versus paired-real storage, and shared versus stage-specific cells as
separate axes. Test forward/inverse agreement, Parseval, convolution, and error
growth rather than only endpoint MSE.

An exact radix-2 NTT over GF257 is the sharp companion: its multiplicative group
has order 256, so transform lengths through 256 admit exact roots and exact
factorization identities. This connects recurrence generalization to the later GF257
CUDA screen without turning a factorization-structure result into a hardware claim.

## 2026-08-09 00:35:10 NYC — Fast-scrambling router, not lane consensus

Treat structured routing as a fast-mixing problem: local neighbor updates have
long commute times, while an expander-like or butterfly schedule can give every
routed lane global influence in logarithmic depth. Preserve identities while
transporting them. Reversible pairwise group couplers and permutations should
scramble support without averaging values into another coherent chorus. A
particularly concrete layout uses a 256-lane routed subregister with an exact
eight-stage butterfly and keeps the remaining seven lanes as named facts,
controls, or auxiliary registers; a deterministic sequence of sparse matchings
is an alternative when all 263 lanes participate.

Two notions of slow mixing must remain separate. The live positive-mass run
shows slow optimization escape from an exchangeable voter chorus; a fast
routing graph addresses architectural information propagation but does not by
itself break that parameter symmetry. The treatment therefore needs both a
large-gap routing topology and nonexchangeable roles or observations. Admission
should measure routing-graph spectral gap or diameter, layerwise Jacobian
support growth, lane-to-output Jacobian rank/singular values, voter coherence,
and gradient reach to the input register. This is a future routing treatment,
not a reinterpretation of the live run.

## 2026-08-09 00:29:38 NYC — Group-valued routing highway around nonlinear compute

Use the group circuit as a structured routing shortcut rather than requiring
the entire block to be a group action. A group-valued branch transports,
permutes, or couples named phase registers around the ordinary attention/MLP
compute branch; the following layer receives both branches and blends the
routed state back into computation. This is not the existing identity residual:
the shortcut itself learns where information moves while preserving its group
computation, and it gives the final categorical loss a short gradient path into routing.

For circular state, do not average raw wrapped angles. Either merge tangent
increments at a shared base phase, use a guarded geodesic interpolation, or
retain both route and compute observations until the next layer chooses between
them. The clean boundary treatment uses phase-coded byte bits in the first
eight input lanes, a direct joint 256-way categorical decoder on the last eight
output lanes, no learned global output observer, and a small routed register
that bypasses each MLP. Fixed versus learned routing topology, continuous gate
parameters, merge function, merge location, and whole-state versus register-only
routing remain separate axes. This is future design work, not part of the live
positive-mass run.

## 2026-08-08 23:27:53 NYC — Coprime clocks rotate ranked voter roles

Break fixed-lane symmetry by assigning each physical voter a deterministic role
that cycles with context position and, if intermediate readouts exist, inference
depth. A simple schedule is `r(j,l,t)=(j+a*l+b*t) mod K`; paired mod-3 and mod-7
clocks give 21 recurrent role states without permanently making one lane the
first or loudest voter. Context size/position and layer depth are separate clock
axes and must not be silently identified.

Two meanings of "rank position" remain distinct. Candidate-rank roles mean
first-choice, second-choice, and later categorical alternatives, but ordinary
single-target cross-entropy directly labels only the winning byte; lower ranks
need an explicit list/set or latent-assignment mechanism. Future-position roles mean
predicting bytes at `t+1`, `t+2`, and later offsets; those roles have direct
training labels, the offset-one ballot decides the next byte, and deeper ballots
can serve auxiliary or speculative prediction.

Clocking alone is a gauge/no-op if it only permutes identical voters and then
undoes that permutation before summing. A real treatment must attach material
role differences—role-specific learned observations, horizons, trust
`alpha_r`, precision `beta_r`, or abstention—and prove that its schedule changes
the executed gradient computation. Candidate rank, future offset, context clock,
depth clock, modulus, and role parameterization are independent axes. This is a
future design, not part of the live positive-mass baseline.

## 2026-08-08 23:23:40 NYC — Break exchangeability among circular category voters

The direct positive-mass baseline gives all 263 residual lanes identical readout
semantics: fixed uniformly spaced byte roots, unit lane trust, one shared
concentration initialized at one, and the same target-category objective. The
network's emitted phases are not uniformly or identically initialized—Euclidean
matrices use Xavier-normal weights and circular offsets are random uniform—but
the output parameterization remains permutation-symmetric across lanes. This makes a
coherent chorus an especially easy solution.

The live baseline's early trajectory supports, but does not prove, that failure
mode: voter coherence moved from `0.46326` at step one to above `0.98` by step
100 while shared concentration moved only `1.0 -> 1.03085`, and BPB remained
above seven. Future cells should break readout exchangeability explicitly while
preserving positive categorical mass: per-lane normalized kernels with seeded
nonidentical `beta_j`, separately normalized positive trust `alpha_j`, or
lane-specific projected voter banks. Equal versus symmetry-broken
initialization is itself an axis; do not initialize new per-lane parameters
identically and then mislabel the treatment diversified. Avoid a generic
diversity penalty that forces incorrect disagreement; specialization should be
expressed as precision, trust/abstention, or distinct learned observations.

## 2026-08-08 23:19:34 NYC — Per-lane categorical trust and kernel precision

Let each residual readout lane emit its own circular category kernel
`m_j(x)=alpha_j*K_beta_j(d(phi_j,theta_x))`. Here positive `alpha_j` is the
lane's relative vote strength or trust, while positive `beta_j` is its
selectivity or inverse bandwidth. This is a later treatment axis, not the live
equal-trust/shared-concentration baseline.

To keep the two meanings identifiable, normalize each lane's kernel before
combination: `q_j(x)=softmax_x(beta_j*cos(phi_j-theta_x))`, then
`C(x)=sum_j alpha_j*q_j(x)` and normalize `C` categorically. Otherwise changing
`beta_j` changes both sharpness and total emitted mass. Only relative
`alpha_j` values survive final normalization, so parameterize or constrain them
accordingly—for example, a softmax over lane trust or positive weights with
mean one. Preserve shared versus per-lane concentration, fixed versus learned
trust, and the final category-mass combination function as separate grid axes.

## 2026-08-07 — Minibatch-level document-coordinate dropout

On a configured fraction of training minibatches, replace the entire available
document-coordinate bundle with its zero/unavailable state. Sample one decision
for the whole logical batch and reuse it across every physical microbatch; never
let gradient accumulation silently change the training distribution. The model
should be able to reason without provenance—document coordinates are optional
help, not mandatory substrate. This is not part of the first prime
phase-coordinate run. The bundle can grow from the currently implemented
word-in-sentence and sentence-in-paragraph facts to later paragraph,
document-position, and document-identity coordinates without changing the
dropout distribution.

## 2026-08-07 — Intern idea: predicted coordinate readouts

Explore whether explicitly predicting structural coordinates provides useful
training pressure, and if so compare circular regression, categorical readout,
phase-derived categorical scoring, and multi-character codes. This is an
assistant-originated future experiment, not part of the active architecture.
The active model already receives explicit sequence position, so a predicted
sequence-coordinate objective must earn its complexity empirically.

## 2026-08-07 — Soft coordinate trajectories as writing-style control

Use generated hierarchy-coordinate trajectories as continuous style controls.
Accelerating word-in-sentence progress can encourage terse sentences; slowing
it can encourage longer clauses. Sentence-in-paragraph progress can similarly
shape paragraph density and rhetorical cadence. At generation time, blend the
model's predicted coordinate with a requested style trajectory rather than
imposing an exact word or sentence count, preserving the coordinates' intended
soft-vibe semantics.

## 2026-08-07 — Intern candidate experiment stack

The following assistant-originated candidates remain plausible but are not
Carter-locked first-treatment requirements: explicit sine/cosine replicas after
the raw interval-coordinate baseline; Unicode-codepoint or grapheme adapters;
chapter and part hierarchy recovery; and a trained sentence segmenter used only
if the lazy deterministic splitter shows a material failure.

Architecture candidates include antipodally neutral phase-only voters when a
true zero magnitude is unavailable, multi-byte token packing, coordinate-output
consistency objectives, self-feedback schedules for predicted hierarchy values,
and larger coordinate-addressed lookup panels. These stay independently
selectable so a useful candidate can graduate without dragging the whole stack
into one treatment.

## 2026-08-07 — Soft hierarchy and completion coordinates

Treat hierarchy coordinates as smooth positional and completion-pressure
signals, not exact symbolic encodings of a unit's intended size. A source ratio
such as `q = (i + 1) / (k + 2)` shapes the training value, but the model receives
only `q` in the open interval: low means early, middle means underway, and
values nearer one encourage completing the current structural unit. Recovering
the original numerator or denominator is not part of the claim.

## 2026-08-07 — Coordinate-addressed in-context lookup

Attach a rational coordinate to each byte in a prefix, then append a query for
one of the prefix coordinates and train the requested completion to reproduce
the byte or span stored there. Sampling many query positions turns ordinary
source context into direct supervision for coordinate lookup, routing, and
copying without requiring a separately labeled retrieval corpus.

This lookup task does not require completion-budget metadata. Its first
treatment can omit within-word coordinates and query only incremented coarser
coordinates. Soft hierarchy progress can coexist with lookup but is not an
assumption of the lookup task.

## 2026-08-07 — Semantic source coordinates over the byte checkpoint

Keep the completed 200k checkpoint byte-level. A later corpus adapter can parse
each document as Unicode and attach soft open-interval hierarchy coordinates
for character-within-word, word-within-sentence, and
sentence-within-paragraph, then broadcast each character coordinate back onto
its constituent UTF-8 bytes. Unavailable outer levels—chapter, part, and
section—remain zero. This preserves the checkpoint's 256-way byte distribution while
making the added coordinates describe writing structure rather than flattened
byte offsets.

The full 11.45 GB corpus contains about 26.48 million multibyte Unicode
codepoints, so byte position and character position are not universally equal.
Two separate future treatments remain worth testing: a deliberately lossy
extended-ASCII collapse as a cheap adapter, and a true codepoint or grapheme
token stream. Neither should be silently folded into checkpoint continuation.
