# Coordinate-state contract for the phase transformer

Author: Carter Schonwald

Status: revised v12 contract. V2 supersedes the sequence-only relation claim in
V1: type separation never authorizes information ablation. Result artifacts
bind this immutable contract, the exact source, the executable coordinate-law
preflight, and the explicitly absent schema constructors.

## Two coordinates, never one

```text
SequenceCoordinate
  stream_position : natural
  arrival_time     : Missing | ObservedTime

ProvenanceCoordinate
  = MissingProvenance
  | LocatedProvenance {
      document_id,
      section       : Missing | Present(parent-local ordinal),
      paragraph     : parent-local ordinal,
      line          : paragraph-local ordinal,
      byte          : line-local ordinal
    }
```

This is the target ADT. Current v12 implements `SequenceArrival(ordinal,
relationResidues)` and located paragraph/line/byte provenance only. Document ID
remains categorical `ProseDocument` metadata; section, arrival time, and missing
provenance constructors are absent and must be reported as such.

`SequenceCoordinate` answers where/when a token occurs in the model's causal
stream. `ProvenanceCoordinate` answers where a token is putatively located in a
source. They are `cannot-link`: adjacency, equal increments, or corpus
construction never makes them the same value or type.

A generated token always has sequence placement. It may have missing, uncertain,
or multiple provenance. A retrieved/spliced stream can advance sequence position
while provenance jumps between documents.

The v11 corpus makes document byte offset and tensor order almost perfectly
correlated inside every sampled window. Its token codec calls document offset
`position`, and its relative-coordinate attention consumes the legacy
source-coordinate tensor at every block. The v12 nested treatment does not
consume either alias: it constructs `SequenceArrival` and `SourceProvenance`
explicitly. Legacy `coords` fields remain only for older comparison codecs and
must not affect the nested codec or attention relation.

## Provenance is a nested product of local phase cells

Document identity is categorical metadata, not an ordinal and never a phase
difference. Each ordered child is encoded in its parent's local angular chart.
For a level with declared capacity `M`, ordinal `n`, and harmonic `k`, the cell
anchor is

\[
  E_{M,k}(n) = \exp\left(2\pi i k\frac{n}{M}\right).
\]

The half-open local cell is `[n/M, (n+1)/M)`. Its lower-boundary representative
preserves the distinguished all-zero-angle path. A provenance path is the typed
product of its paragraph, line, and byte cells; it is not flattened into one
angle. This retains nesting without losing deep levels to the precision of one
cumulative phase.

Initial 32-lane context layout:

```text
8  four sequence clocks (mod 67, 71, 73, 79), two characters each
4  paragraph CRT clocks (mod 97, 101), two characters each
4  line-within-paragraph cell harmonics
8  token-local flags
8  byte-within-line cell harmonics
```

The v12 corpus path represents only `LocatedProvenance`; missing provenance is
not silently encoded as ordinal zero. A future generated-token path must use
zero radius in the provenance banks for `MissingProvenance`, while ordinal zero
retains nonzero radius at zero angle. That extension is deliberately not
pretended to exist yet.

## Both honest distances reach attention

Sequence position uses its own multi-frequency phase code. It is exact runtime
state, not a learned prediction target. Source provenance is also honest current
input, including where it is locally predictable or correlated with sequence
order. Separating their types must not hide either one.

Attention consumes the typed product

```text
AttentionCoordinates {
  sequence   : SequenceArrival,
  provenance : SourceProvenance
}
```

and receives both pairwise displacement families:

```text
sequence:    delta over moduli 67, 71, 73, 79
provenance:  paragraph delta over CRT 97 x 101,
             line-within-paragraph delta mod 127,
             byte-within-line delta mod 127
```

The provenance displacement is vector-valued and parent-scoped, not collapsed
into one scalar tree distance. Paragraph displacement is always valid inside the
current one-document rows. Line displacement is valid only for pairs in the
same paragraph; byte displacement is valid only for pairs in the same line.
Invalid child characters contribute the identity rotation, contribute zero to
the learned relation feature, and have explicit `sameParagraph`/`sameLine`
validity bits. Thus a local reset is never dressed up as a large modular
distance.

Full-coordinate multidimensional relational RoPE multiplies each complex
query-key interaction by characters drawn from both displacement families.
Across the multi-head state, every configured relation character participates.
The tensor and native Hermitian conventions use conjugate signs that yield the
same real score within floating-point tolerance. The same parent-scoped product
remains available to the learned coordinate score and the unitary branch of
value transport; that branch is mixed with ordinary attention by a learned
scalar. The treatment screen is locked to `phase_coupled_rotate` in every
forecast arm. Removing rotary or nonlinear phase coupling is a later
smoke/ablation study, not a variable in the first screen.

The initial offline prose corpus has no arrival-time observations. Runtime v12
has no arrival-time field; artifacts report `missing_unrepresented` rather than
inventing timestamps or pretending a `Missing` constructor is implemented.

Window-local sequence positions are `0..L-1`, preserving the same forward local
order as the quoted source span. Byte targets are sliced at
`[start+1:start+L+1]`; provenance forecast targets are independently sliced at
`[start+H:start+H+L]`. Neither coordinate is reconstructed from the other.

## Nontrivial provenance emission

One-step provenance is mechanically determined by current provenance and visible
bytes under the deterministic parser. Sequence arrival is likewise exactly `+1`.
Neither is acceptable evidence that the model learned where/when.

V12 therefore predicts provenance at a declared horizon `H>1`; the first screen
uses `H=8`. From hidden state `h[t]`, a tied coordinate head emits
`ProvenanceForecast`, a mixed-state counterpart over the same four nested
codebooks for token `t+H`:

\[
  h_t \longmapsto \widehat P_{t+H}.
\]

For each residue bank, logits are obtained by the Hermitian affinity of a learned
complex query with the fixed input codebook. A softmax posterior is re-encoded as
its character expectation:

\[
  \mu_m=\sum_n p_m(n)E_m(n).
\]

A point mass reproduces the pure source phase code exactly; uncertainty contracts
inside the unit disk. Current `TokenEncodingInput` accepts discrete
`SourceProvenance`, not `ProvenanceForecast`, so the first v12 experiment grades
the mixed emission without pretending feedback exists. A later codec extension
may queue `mu[t]` and inject it at `t+H`; positions before `H` receive explicit
unknown provenance, never wraparound.

The byte head remains

\[
  h_t^{(final)} \longmapsto \widehat b_{t+1}.
\]

Training reports byte NLL and separate paragraph-CRT, line-local, and byte-local
provenance losses. Sequence arrival has no learned loss. Aggregate objective
components are never used as substitutes for the individual measurements.

## Triviality controls

Predicting document offset modulo a constant is exactly `+H`. Predicting one-step
line and paragraph transitions while receiving true current provenance is also a
deterministic transducer over visible bytes. Therefore the primary arm:

- gives relative attention both separately typed distance families;
- applies full-coordinate multidimensional RoPE in every treatment arm;
- scores parent-local provenance at horizon `H=8`;
- evaluates exact ordinal/cell decoding, not phase MSE alone;
- reports innovation-conditioned and continuation-conditioned exact accuracy,
  predicted-innovation rate, innovation precision/recall, and the deterministic
  no-unseen-boundary baseline separately from aggregate accuracy;
- contains no feedback until the horizon audit proves nontrivial innovation.

Sequence prediction is not implemented in this screen. If added, it is an easy
clock-law diagnostic only and cannot serve as evidence that provenance was
learned.

## Parameter-matched first screen

Every arm instantiates the coordinate emitter with the same names, shapes,
initial values, optimizer groups, root, samplers, and validation panel. Backbone
and emitter are separate optimizer and gradient-clip groups in every arm. This
is necessary: including a detached probe's head gradient in a global clip norm
would indirectly rescale the backbone and destroy observational parity. V12 has
no feedback controller; adding one is contingent on positive forecast evidence.

```text
dormant_head
  emitter present but disconnected; byte baseline and random forecast floor

detached_probe
  emitter learns from stop-gradient block-1 state; measures decodability

auxiliary_forecast
  the same horizon loss trains emitter and block 1; tests representation shaping
```

After nontrivial forecast improvement is established, add parameter-matched
`predicted_feedback`, `oracle_feedback`, and `extra_lag_feedback` arms rather than
smuggling feedback into the first result.

At least 1,000 optimizer updates per arm. Checkpoints at 100/250/500/1000 are
learning-curve evidence, not architecture rankings. Differences below `0.0001`
bpb are equal. One deterministic root supports mechanism screening only.

## Required laws

- `SequenceArrival` cannot be passed where `SourceProvenance` is required.
- Parent-local ordinals reset exactly at hierarchy boundaries.
- Random window starts preserve source provenance but reset sequence position.
- Changing provenance at fixed sequence state leaves sequence-relation channels
  exact while changing provenance-relation channels, and conversely.
- Full-coordinate rotary covers every declared sequence and provenance
  character in every treatment block without changing query/key radii.
- Different paragraphs invalidate line and byte characters; different lines
  invalidate byte characters; valid pairwise characters have conjugate symmetry.
- Point-mass coordinate emission equals the source coordinate code.
- Predicted phase-resultant radii do not exceed the source-code radius.
- Horizon target at `t` is exactly source provenance at `t+H`.
- Perturbing token `j` cannot change emitted/controller states at positions `<j`.
- The current forward/emitter graph contains no target-provenance tensor.
- Sequence arrival is independently encoded and has no prediction head/loss.
- The `H=8` innovation rate over a no-unseen-boundary rollout is audited before
  training.
- All screen arms have identical parameter names, shapes, initialization, and
  sampler draws.
- One dormant and detached optimizer update leaves every non-emitter parameter
  bit-identical.
- Screen artifacts materialize zero test documents and no test sampler seed.
- Exact-zero norm and complex-weight paths have finite gradients. Cartesian
  query/ray/value paths have nonzero recovery gradients at zero; a purely radial
  observable chooses no arbitrary phase direction at the exact apex.
- Every nested result binds this contract by version, path, and SHA3-256; it
  serializes absent coordinate constructors instead of aliasing them to zero.

## Evidence boundary

This document is a contract, not proof that a run satisfied it. Each nested run
executes the synthetic coordinate-law preflight and serializes its individual
results before training. CPU and CUDA preflights are also run externally against
the exact source hash before the screen. The result separately binds source,
contract, corpus, ledger, split IDs, model kind, parent-mask policy, and rotary
policy. A passing smoke run proves plumbing only; one deterministic root at
1,000 updates remains mechanism-screen evidence, not an architecture ranking.

## Explicitly deferred schema laws

`MissingProvenance != Present(0)` remains a required generated-token extension,
not an implemented v12 corpus law. Section identity, document-aware packed rows,
an arrival-time ADT, and the `H=1` parser-rollout diagnostic are likewise
deferred. Their absence is serialized; none may be inferred from ordinal zero.
A recoverable missing-state design needs a separate presence/radius logit so
amplitude can be born without assigning a fictitious phase at radius zero.
