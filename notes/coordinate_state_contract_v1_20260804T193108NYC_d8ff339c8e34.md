# Coordinate-state contract for the phase transformer

Author: Carter Schonwald

Status: v12 contract. The implemented claims below are backed by strict typing,
CPU/CUDA laws, and an end-to-end plumbing run; scientific behavior remains
unknown until the declared 1,000-update screen completes.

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

`SequenceCoordinate` answers where/when a token occurs in the model's causal
stream. `ProvenanceCoordinate` answers where a token is putatively located in a
source. They are `cannot-link`: adjacency, equal increments, or corpus
construction never makes them the same value or type.

A generated token always has sequence placement. It may have missing, uncertain,
or multiple provenance. A retrieved/spliced stream can advance sequence position
while provenance jumps between documents.

The present v11 corpus makes document byte offset and tensor order almost
perfectly correlated inside every sampled window. Its token codec calls document
offset `position`, and its relative-coordinate attention consumes the legacy
source-coordinate tensor at every block. V12 must remove both aliases.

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
8  independent sequence clocks
4  paragraph-within-parent CRT cell harmonics
4  line-within-paragraph cell harmonics
8  token-local flags
8  byte-within-line cell harmonics
```

The v12 corpus path represents only `LocatedProvenance`; missing provenance is
not silently encoded as ordinal zero. A future generated-token path must use
zero radius in the provenance banks for `MissingProvenance`, while ordinal zero
retains nonzero radius at zero angle. That extension is deliberately not
pretended to exist yet.

## Sequence placement is an independent phase clock

Sequence position uses its own multi-frequency phase code and is the only
coordinate admitted to relative-coordinate attention. It is exact runtime state,
not a learned prediction target. The initial offline prose corpus has no
arrival-time observations; v12 must serialize arrival time as `Missing`, not
invent timestamps from token order.

Window-local sequence positions are `0..L-1`. Byte targets are sliced at
`[start+1:start+L+1]`; provenance forecast targets are independently sliced at
`[start+H:start+H+L]`. Neither coordinate is reconstructed from the other.

## Nontrivial provenance emission

One-step provenance is mechanically determined by current provenance and visible
bytes under the deterministic parser. Sequence arrival is likewise exactly `+1`.
Neither is acceptable evidence that the model learned where/when.

V12 therefore predicts provenance at a declared horizon `H>1`; the first screen
uses `H=8`. From hidden state `h[t]`, a tied coordinate head emits the same nested
phase-state type for token `t+H`:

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
inside the unit disk. The first v12 experiment grades this emission before adding
feedback. A later feedback arm may queue `mu[t]` and inject it at `t+H`; positions
before `H` receive explicit unknown provenance, never wraparound.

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

- gives relative attention only sequence coordinates;
- scores parent-local provenance at horizon `H=8`;
- evaluates exact ordinal/cell decoding, not phase MSE alone;
- reports boundary and distance/hazard metrics separately from ordinal accuracy;
- compares against a deterministic no-unseen-boundary rollout;
- contains no feedback until the horizon audit proves nontrivial innovation.

Sequence prediction remains an intentional easy clock-law diagnostic. It cannot
serve as evidence that provenance was learned.

## Parameter-matched first screen

Every arm instantiates the coordinate emitter with the same names, shapes,
initial values, optimizer groups, root, samplers, and validation panel. V12 has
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

- `SequenceCoordinate` cannot be passed where `ProvenanceCoordinate` is required.
- Missing provenance and present ordinal zero encode differently.
- Parent-local ordinals reset exactly at hierarchy boundaries.
- Random window starts preserve source provenance but reset sequence position.
- Relation features are invariant to provenance changes at fixed sequence state.
- Point-mass coordinate emission equals the source coordinate code.
- Predicted phase-resultant radii do not exceed the source-code radius.
- Horizon target at `t` is exactly source provenance at `t+H`.
- Perturbing token `j` cannot change emitted/controller states at positions `<j`.
- Learned-feedback graphs contain no target-provenance tensor.
- Sequence arrival is independently encoded and has no prediction head/loss.
- The `H=1` mechanical parser baseline is exact; it is never scientific evidence.
- The `H=8` innovation rate over a no-unseen-boundary rollout is audited before
  training.
- All screen arms have identical parameter names, shapes, initialization, and
  sampler draws.
- Screen artifacts materialize zero test documents and no test sampler seed.
