# Root-257 Vote-Aggregation Product Grid

Author: Carter Schonwald

Created: 2026-08-08 20:50:40 America/New_York

Status: accepted refinement of the product-space method. This note adds axes and
controlled cells without altering the immutable stamped parent design.

Parent design:
`rotary_class_run_product_space_v1_20260808T202037NYC_cfad55eabd48.md`.

## Correction

Do not choose one output-vote law by argument before measurement. Summed signed
logits and normalized accumulated positive votes are distinct cells in the
experiment product space. The algebraic properties of one cell do not invalidate
the other; they state what that cell tests.

## Fixed root-257 byte geometry

Root 0 is null/nope/padding/unavailable. Literal byte `b` uses root `b+1`:

```text
theta(b) = 2*pi*(b+1)/257,  b in 0..255
```

Every exact-byte output scores roots 1 through 256 only. Input and output use the
same code. The initial direct treatment repeats the byte root across 260 mutable
residual lanes and preserves the existing three word/sentence/class fact lanes.
All 263 final residual phases may participate in output.

## Vote-kernel axis

For output residual phase `phi_j` and candidate byte root `theta_x`:

`K0 — oriented cosine`

```text
v_j(x) = kappa * cos(phi_j - theta_x)
```

`K1 — positive circular bump`

```text
w_j(x) = exp(kappa * cos(phi_j - theta_x))
```

`K2 — oriented shortest-arc distance`

```text
v_j(x) = -kappa * d_circle(phi_j, theta_x)
```

`K3 — projective diagnostic`

Use the existing antipodally identified ray distance. This is deliberately
lossy for a single root-257 byte channel and is never silently substituted for
an oriented exact-byte kernel.

## Aggregation axis

`P0 — softmax of summed signed votes`

```text
V(x) = sum_j v_j(x)
p(x) = exp(V(x)) / sum_y exp(V(y))
```

With `K0`, the sum has a resultant first-harmonic interpretation. Parallel
repetition controls coherent resultant magnitude and therefore selectivity.

`P1 — normalize accumulated positive votes`

```text
W(x) = sum_j w_j(x)
p(x) = W(x) / sum_y W(y)
```

With `K1`, residual circles act as positive circular particles. Multiple
clusters can allocate probability mass to multiple byte neighborhoods.

`P2 — softmax of transformed aggregate`

```text
A(x) = aggregate_j distance_or_affinity(phi_j, theta_x)
p(x) = softmax_x(transform(A(x)))
```

This contains joint norms and other nonlinear aggregate laws. Every transform
must be named because it changes geometry and selectivity.

`P3 — learned projection before voting`

Observe all residual phases through sine/cosine, project to a smaller set of
vote phases and optional weights, then apply a named `K* + P*` law. This is a
readout-bottleneck axis rather than direct residual voting.

## Scale axis

The product grid records scale independently:

```text
S0 raw sum
S1 divide by sqrt(number of active voters)
S2 divide by number of active voters
S3 fixed kappa
S4 learned positive kappa
S5 per-voter compact positive kappa_j
```

Scale choices are not cosmetic. For adjacent root-257 bytes, one aligned cosine
vote differs by `1-cos(2*pi/257)`. Coherent repetition changes that gap in direct
proportion to the number and scale of active voters. Every run records initial
and measured logit RMS and effective concentration.

## Packing/output-unit axis

`U0 — singleton byte`

One transformer token owns one byte and produces one next-byte distribution.

`U1 — class-run packing with parallel byte readouts`

One transformer token owns an ordered maximal semantic-class run. Root 0 pads
inactive slots, explicit width/mask defines ownership, and each active output
slot produces one exact-byte distribution using a selected `K* + P*` cell.

`U2 — holistic next-run distance`

One structured prediction is compared with an entire variable-width next run.
This requires a separately accepted metric and does not share results with the
parallel factorized byte-output cell.

## Direct first grid

Hold root code, repetition, residual width, depth, corpus, split, seed, FP32,
optimizer, exposure, compile mode, and logging fixed:

| Cell | Unit | Residual use | Kernel | Aggregation | Purpose |
|---|---|---|---|---|---|
| `R257-SL` | singleton | direct 263 voters | `K0` | `P0` | Coherent signed-logit/resultant arm |
| `R257-PV` | singleton | direct 263 voters | `K1` | `P1` | Positive multimodal particle-vote arm |
| `R257-PJ` | singleton | direct 263 voters | `K3` | named `P2` | Lossy projective diagnostic |
| `R257-CR-SL` | class run | parallel byte slots | `K0` | `P0` | Packed-run signed-logit arm |
| `R257-CR-PV` | class run | parallel byte slots | `K1` | `P1` | Packed-run positive-vote arm |
| `R257-CR-H` | class run | holistic | unresolved | unresolved | Later structured-distance arm |

Do not run the entire Cartesian product blindly. Admit cells in an information-
gaining order and branch every cell separately.

## Branches and run order

```text
1. carters_intern/root257-singleton-summed-circular-logits
2. carters_intern/root257-singleton-positive-circular-votes
3. carters_intern/semantic-class-run-corpus-analysis
4. carters_intern/root257-class-run-parallel-summed-logits
5. carters_intern/root257-class-run-parallel-positive-votes
6. carters_intern/root257-class-run-holistic-distance
7. carters_intern/root257-projective-diagnostic
```

The first two singleton cells establish whether aggregation law matters before
packing changes sequence units. Corpus analysis fixes run boundaries, width cap,
overflow, and masking before either class-run model exists. Holistic and
projective cells remain later diagnostics.

## Shared admission gate

Each implemented cell must prove:

- root 0 is never a literal-byte target and roots 1 through 256 are injective;
- input/output byte code identity and exact denominator 257;
- voter count, active masks, aggregation equation, and scale are in provenance;
- probabilities are finite, positive where required, and sum to one;
- eager/compiled forward loss and gradients agree in FP32;
- BPB is normalized by exact owned source bytes;
- all source, split, semantic-index, code, log, and checkpoint hashes are durable;
- no generated corpus data is accidentally committed.
