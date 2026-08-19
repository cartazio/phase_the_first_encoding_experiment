# Phase Vectors as Learned Representations of Transformation Algebras

Author: Carter Schonwald

Status: Research thesis and experiment map; mathematical facts, architectural
hypotheses, and implemented repository behavior are distinguished below.

Versioning: Git history is authoritative; this filename intentionally carries
no timestamp or draft number.

## Thesis

The project objective is to understand how an LLM-type model can carry and use
more information per declared unit of model resource. A phase-first transformer
is one candidate route: it may do more than preserve exact token identity or
route information through angular lanes. A vector of phases can support learned
actions of the transformation algebras that underlie symbolic calculation.

“Information density” is not a free-standing capacity claim. Each experiment
must state the behavior through which usable information is observed and the
fixed denominator—parameters, stored bytes, activation state, memory traffic,
or compute—including decoding and routing costs. The primary applied behavior
is decent held-out bits per byte together with highly coherent completions;
exact mechanism probes explain how a candidate may achieve it. Exact code-space
cardinality without held-out use does not establish increased density.

The strongest version of the hypothesis is:

> Technical training can induce approximately compositional group, groupoid,
> monoid, or category actions in a phase-valued latent state, while scalar state
> carries payloads and controls which transformations apply.

Routing is then not the primitive. It is a consequence: states which transform
compatibly become easy to align, compare, compose, and direct through attention.

This thesis contains three distinct claims which must not be conflated:

1. **Identity scaffold.** A high-margin phase code preserves exact symbol
   identity.
2. **Relational routing.** Relative phase provides useful addresses, roles, or
   attention affinities.
3. **Transformation representation.** Learned phase-state transformations
   approximately respect the composition operation of a symbolic algebra.

Success at an earlier level does not establish a later one.

## Mathematical substrate

### Phase vectors

A phase vector is a point on a torus:

\[
z=(e^{i\theta_1},\ldots,e^{i\theta_d})\in\mathbb T^d=(S^1)^d.
\]

Componentwise multiplication makes \(\mathbb T^d\) an abelian group. Bundles of
phase coordinates can therefore carry many one-dimensional characters at once.
Relative phase,

\[
z\,\overline w=e^{i(\theta_z-\theta_w)},
\]

directly exposes a group difference without choosing an absolute angular
origin.

### Representation versus action

Terminology matters here.

- A map \(\rho:G\to\operatorname{Aut}(\mathbb T^d)\) is a group action on the
  phase torus.
- It is a linear representation when the lifted state is treated as a real or
  complex vector space and every \(\rho(g)\) is linear.
- Arbitrary learned phase nonlinearities are not automatically representations.
  They earn that name only to the extent that they satisfy

\[
\rho(gh)=\rho(g)\rho(h).
\]

A learned model may satisfy this only approximately. The residual

\[
\varepsilon(g,h)=\lVert\rho(gh)-\rho(g)\rho(h)\rVert
\]

is therefore an experimental observable, not decorative terminology.

### Cyclic and abelian structure

For a cyclic group \(C_n=\langle r\mid r^n=1\rangle\), a phase coordinate can
carry the character

\[
\rho_k(r)z=e^{2\pi i k/n}z.
\]

Multiple coordinates carry multiple frequencies. Products of cyclic groups
and finite abelian groups are consequently native first targets for a phase
architecture.

### The dihedral example: rotations and mirrors

The earlier proposal to rotate or mirror phase coordinates is precisely the
geometry of the dihedral group. Let

\[
r(z)=e^{2\pi i/n}z,\qquad s(z)=\overline z.
\]

Then

\[
r^n=1,\qquad s^2=1,\qquad srs=r^{-1}.
\]

Complex conjugation is antilinear over \(\mathbb C\), but it is an ordinary
reflection in the lifted real plane \((\cos\theta,\sin\theta)\). Thus the same
operation is a real orthogonal representation of \(D_n\).

This is a particularly clean first noncommutative test because the defining
relations use native phase operations: rotation, conjugation, and composition.

### Permutation-plus-phase actions

The coordinatewise unit-modulus state is closed under monomial unitary maps:

\[
z\longmapsto D_gP_gz,
\]

where \(D_g\) is diagonal with unit-complex entries and \(P_g\) permutes phase
coordinates. Composition is noncommutative because permutations move the
diagonal phases:

\[
D_gP_gD_hP_h
=D_g\left(P_gD_hP_g^{-1}\right)P_gP_h.
\]

This realizes semidirect-product structure while remaining exactly inside the
phase torus.

By Cayley's theorem, every finite group has a faithful permutation action on
itself. Therefore permutation actions on a sufficiently wide phase vector can
represent any finite group. The regular representation may be inefficient, but
it proves expressive reach; learned smaller representations are the interesting
compression problem.

### General unitary actions and the amplitude boundary

General unitary matrices preserve global complex norm but do not preserve unit
magnitude in every coordinate. A purely amplitude-free torus state is therefore
not closed under arbitrary unitary mixing.

There are three materially different architectural choices:

1. Restrict exact phase actions to diagonal rotations and permutations.
2. Apply general unitary mixing and retract each coordinate to the circle,
   accepting that retraction breaks exact linear composition.
3. Extend the state with scalar/radial information or use a complex unit sphere,
   allowing richer unitary representations.

The repository's phase/scalar split gives option 3 a natural place to grow, but
it does not yet implement general unitary representation layers.

### Beyond groups

Not every calculation step is invertible.

- Algebraic equivalences and reversible rewrites naturally form groupoids.
- Simplification, evaluation, and normalization often form monoids.
- Typed transformations between different kinds of objects are better modeled
  as categories or typed algebras of operators.

Accordingly, “learned representation theory” is the sharp entry point, while
“learned actions of transformation algebras” is the broader architectural
thesis.

## Transformer interpretation

One plausible residual state is

\[
x=(z,s),\qquad z\in\mathbb T^{d_\phi},\quad s\in\mathbb R^{d_s}.
\]

### Direction quotient is not radial mass conservation

There is a second lawful phase-like state space which must remain distinct from
the coordinatewise torus. For a nonzero vector over the reals or complexes,

\[
v=r u,\qquad r=\lVert v\rVert>0,\qquad \lVert u\rVert=1,
\]

a layer may act on the direction class `[v] = {alpha v : alpha > 0}` rather
than conserve `r`. The native bulk map can then be

\[
u' = Q u,\qquad Q^\mathsf{T}Q=I
\]

in the real case, or `Q* Q = I` in the complex case. Discarding the incoming
radius is permitted because a neural layer need not conserve physical mass.
The output may remain a unit direction, be normalized after a nonlinear map,
receive a new learned or derived gain, or cross-write a scalar magnitude; these
are different layer cells.

In particular, an angle-only residual can use a dense unitary internally without
retaining its magnitudes. With coordinatewise phase `theta`, define

\[
z=\exp(i\theta),\qquad w=Qz,\qquad \theta'=\operatorname{Arg}(w).
\]

The persistent output is only `theta'`; every coordinate magnitude `|w_j|` is
quotiented away. Row-vector notation uses `w = z Q` instead. Row versus column
selects the tensor axis and storage convention, not a different semantic law.
An explicit policy is required at an exactly zero output coordinate, where
`Arg` is undefined.

This sphere/projective semantics is not automatically `T^d`: a unitary or
orthogonal rotation preserves global norm but generally not unit magnitude in
every coordinate. The projected map `theta -> Arg(Q exp(i theta))` is nevertheless
a lawful nonlinear endomap of the torus away from its declared zero policy;
phase projection, rather than `Q` alone, returns it to `T^d`. Naked angles,
unit-complex pairs, and Cartesian vectors are possible persistent or transient
realizations, not interchangeable semantic claims. The TurboQuant-inspired
treatment must preserve this distinction while testing whether random rotation
supplies a useful bulk coordinate distribution.

The roles are not required to be exclusive, but the working decomposition is:

- **Phase state:** identity, relational role, transformation state, binding,
  scope, and compositional control.
- **Scalar state:** semantic payload, values, confidence, gates, and information
  which is not naturally periodic.

A technical calculation can then be interpreted as follows:

1. Input symbols initialize high-margin phase states.
2. Operators select learned generators or generator mixtures.
3. Layer updates compose their actions on phase state.
4. Relative-phase attention detects compatible roles or transformation
   differences.
5. Scalar gates select, modulate, or record the resulting calculation.
6. A mixed decoder predicts both symbolic identity and semantic continuation.

Candidate native operations include:

- componentwise phase multiplication and division;
- conjugation and coordinate permutation;
- scalar-controlled rotations;
- relative-phase products \(z_q\overline{z_k}\);
- tensor products or structured mixing between phase banks;
- periodic nonlinear tangent updates;
- phase-to-scalar and scalar-to-phase cross-writes.

### Phase-steered real attention

The first explicit coupled-attention primitive orients a real payload with one
phase and reads it from another phase's oriented frame.  For real payload
\(r_j\), value phase \(\theta_j\), receiver frame \(\phi_i\), and routing
weight \(a_{ij}\), its two signed aggregates are

\[
\sum_j a_{ij}r_j\cos(\theta_j-\phi_i),
\qquad
\sum_j a_{ij}r_j\sin(\theta_j-\phi_i).
\]

Equivalently, form \(r_j e^{i\theta_j}\), sum the routed complex values, and
express the result in the receiver frame by multiplying by
\(e^{-i\phi_i}\).  The real component is the signed projection along the
frame; the imaginary component is the signed transverse coordinate.  A common
rotation of value and frame changes neither coordinate.

This is not persistent amplitude in the phase residual.  The payload and both
projected coordinates are ordinary real intermediates; phase state remains on
the torus.  With softmax routing the operation is a signed weighted mean.  A
literal unnormalized sum requires a different routing normalization or an
explicitly retained routing mass.

After phase-native and real-native routing, a typed output projection mixes the
two aggregates:

\[
\begin{pmatrix}
\Delta\theta\\
\Delta x
\end{pmatrix}
=
\begin{pmatrix}
W_{P\leftarrow P} & W_{P\leftarrow R}\\
W_{R\leftarrow P} & W_{R\leftarrow R}
\end{pmatrix}
\begin{pmatrix}
m_P\\
m_R
\end{pmatrix}.
\]

The four matrices are real-valued output mixers.  The phase row emits tangent
angles which act multiplicatively on phase state; the real row emits ordinary
additive residuals.

Input codebooks may remain inside a restricted arc or hemisphere for separation
and numerical margin while hidden computational phases range over the full
torus. A distinguished all-zero-angle state can serve as a reference gauge, but
learned claims should preferentially depend on relative phase.

For a branchless implementation, phase should ultimately be stored as
unit-complex pairs rather than naked angles. The current repository stores
angles and retracts them into \([-\pi,\pi)\); that works, but it retains a chart
boundary which an explicit group-action arm need not have.

## Why technical mathematics is a natural training distribution

Technical text repeatedly exposes transformation structure which generic prose
rarely makes exact:

- modular arithmetic supplies cyclic groups;
- signs and parity supply products of \(C_2\);
- variable renaming and index rearrangement supply permutation actions;
- rotations, reflections, and basis changes supply matrix groups;
- algebraic equality supplies reversible rewrite groupoids;
- evaluation and simplification supply monoid actions;
- binding and scope supply typed transformations;
- long derivations reward stable composition across depth.

The corpus should contain at least two distinct streams:

1. **Historical scan/OCR stream.** Old mathematical books provide notation,
   hierarchy, layout, corruption, page geometry, and provenance coordinates.
2. **Clean symbolic stream.** TeX, XML, formal proofs, or generated derivations
   preserve exact operators and provide reliable calculation targets.

OCR noise is useful evidence about robustness, but corrupted equations are not
ground truth for learning exact algebra. The streams should be tagged and
evaluated separately rather than silently concatenated.

Useful discovery collections include the
[University of Michigan Historical Mathematics Collection](https://quod.lib.umich.edu/u/umhistmath/),
the [Project Gutenberg mathematics bookshelf](https://www.gutenberg.org/ebooks/bookshelf/102),
[Numdam](https://www.numdam.org/?lang=en), and scanned books exposed through the
[Internet Archive](https://archivesupport.zendesk.com/hc/en-us/articles/360016405152-Books-and-Texts-A-Basic-Guide).
Source, edition, format, and rights metadata must be recorded per artifact; a
collection landing page is discovery evidence, not a substitute for item-level
provenance.

## What exists in this repository

The following are verified implementation facts, not projections from this
note:

- `phase_scalar_hybrid.v0` has one amplitude-free phase residual and one
  Euclidean scalar residual.
- At width 256 it allocates 168 phase coordinates and 88 scalar coordinates.
- Tokens enter through typed token-identity, sequence, provenance, and flag
  phase banks; the scalar input begins at zero.
- Phase attention scores cosine-relative alignment and emits a bounded circular
  tangent update.
- A periodic tangent MLP provides nonlinear phase updates coupled to scalar and
  attention-coherence state.
- Cross-writes move observed phase information into the scalar stream.
- Phase state is stored as angles and explicitly retracted after increments.
- `coupled_phase_scalar_attention.v0` is a reusable, causal attention component
  with paired phase/real routers, phase-steered real values, signed local-frame
  aggregates, and four independently learnable output paths.  It accepts the
  current angle-backed residual type but performs its phase arithmetic through
  sine/cosine pairs.
- The Qwen-nano phase arm changes the input embedding but otherwise uses ordinary
  real Qwen-style blocks.

The repository does **not** yet contain:

- explicit learned group generators;
- permutation, monomial-unitary, or general unitary phase-action layers;
- a homomorphism or equivariance objective;
- group-word datasets or length-extrapolation evaluation;
- evidence that the current phase layers discover a group representation.

The coupled-attention component is not yet selected by a language-model
architecture key, does not yet transport immutable sequence/provenance frames
across an edge, and does not yet implement the structured torus-automorphism
bank.  Existing `phase_scalar_hybrid.v0` checkpoints therefore retain their
original semantics.

The contribution-damped-L2 optimization experiment is orthogonal to this
thesis. Its result neither supports nor refutes phase representation learning.

## Experiment ladder

### 0. Algebraic implementation identities

Before training, implement exact reference actions and property-test their
relations:

- \(C_n\): \(r^n=1\);
- \(D_n\): \(r^n=s^2=1\), \(srs=r^{-1}\);
- \(Q_8\): quaternion multiplication table;
- \(S_n\): permutation composition and inverse;
- monomial actions: closure and associativity.

The oracle should operate on exact finite group elements. Floating latent
actions are graded against it.

### 1. Group-word benchmark

Generate sequences of named group generators and ask the model to predict the
resulting element or its action on an object.

Start with:

1. cyclic groups \(C_n\);
2. products \(C_m\times C_n\);
3. dihedral groups \(D_n\);
4. the quaternion group \(Q_8\);
5. small symmetric groups such as \(S_4\) and \(S_5\).

Train on words of length at most 8. Evaluate lengths 8, 16, 32, and 64, plus
held-out generator combinations. Exact accuracy and relation satisfaction are
primary; cross-entropy is secondary.

Matched arms should include:

1. ordinary real transformer;
2. fixed real high-margin code control;
3. diagonal/componentwise phase model;
4. phase plus learned permutations/conjugation;
5. phase/scalar model with structured unitary actions;
6. equally sized unstructured complex or two-real-channel control.

Match parameters, training tokens, context, and approximately FLOPs. Use at
least three recorded seeds for any ranking claim.

### 2. Synthetic symbolic calculations

Add expression generation with exact interpreters:

- modular arithmetic and parity;
- variable-renaming equivalence;
- algebraic rewrite traces;
- delimiter and environment closure;
- matrix-index permutations;
- reversible rewrites separated from irreversible normalization.

Split by expression depth, identifier alphabet, numeral combinations, and
rewrite length. The point is extrapolation under composition, not memorization
of the finite training table.

### 3. Formal and textbook mixtures

Mix clean formal sources, TeX/XML textbooks, and historical OCR only after the
synthetic benchmark can tell whether the intended mechanism exists. Retain
document, page, section, equation, and source-coordinate metadata so hierarchical
phase coordinates can be evaluated rather than merely present.

## Measurements which can establish the thesis

BPB remains useful, but it is insufficient. Record:

- exact group-product or action accuracy;
- generalization as generator-word length increases;
- defining-relation violation rate;
- homomorphism residual \(\varepsilon(g,h)\);
- equivariance error under controlled input transformations;
- exact equation, delimiter, and environment completion;
- variable-renaming generalization;
- phase-state recoverability by depth;
- causal ablations of phase and scalar paths;
- whether relative-phase alignments correspond to operator or binding roles;
- throughput and memory costs at matched quality.

A compelling result is not simply lower training loss. It is stable exactness or
length extrapolation at matched BPB and compute, accompanied by low composition
error and causal dependence on the structured phase path.

## Falsification and controls

The representation claim should be weakened or rejected if:

- homomorphism error remains high despite successful training loss;
- accuracy collapses immediately beyond trained word lengths;
- a fixed real code matches every phase benefit;
- an unconstrained two-real-channel model matches structured phase actions;
- the phase path can be ablated without changing exact symbolic behavior;
- apparent group structure disappears under seed replication;
- gains arise only from extra parameters, FLOPs, context, or cleaner data.

Conversely, preserving symbol identity without compositional generalization
supports the identity-scaffold claim but not the representation claim.

## Immediate concrete target

The smallest decisive next artifact is a dihedral group-word experiment:

- exact oracle for \(D_n\);
- native phase rotation and reflection actions;
- equal-budget real and two-channel controls;
- training words of length 1–8;
- evaluation through length 64;
- exact product accuracy and \(srs=r^{-1}\) residual by depth.

It is small enough to debug exhaustively, noncommutative enough to distinguish
phase addition from genuine action composition, and directly realizes the
original rotation-and-mirroring intuition.
