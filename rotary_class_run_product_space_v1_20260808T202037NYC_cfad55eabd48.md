# Wrapped-Byte and Semantic-Class-Run Product Space

Author: Carter Schonwald

Created: 2026-08-08 20:20:37 America/New_York

Status: proposed experiment design and execution plan. Accepted statements below
come from Carter's 2026-08-08 interactive direction. Provisional choices must not
silently become implementation law.

## Purpose

Separate the axes currently compressed into phrases such as "rotary encoding,"
"class-run token," and "parallel readout." The experiments test whether ordered
continuous phase coordinates cooperate with phase attention better than the
current centered binary byte code, first for singleton bytes and then for
maximal semantic-class runs.

The causal claim is geometric: the model repeatedly uses circular projections,
cosine phase differences, and learned harmonic attention. An ordered wrapped
byte coordinate may therefore provide selectivity more economically than eight
independent binary phase decisions. This is a hypothesis, not yet a result.

## Accepted wrapped byte coordinate

The coordinate uses the 257 roots of unity with conceptual labels `0..256` and
wrap endpoint 257 equal to root 0. Root 0 is the typed non-byte sentinel:
null/nope/padding/unavailable. Bytes occupy roots 1 through 256 in byte order:

```text
p(b)     = b + 1,                         b in 0..255
theta(b) = 2*pi*p(b)/257 mod 2*pi
```

Consequently byte 255 occupies root 256, while root 257 wraps to the non-byte
root 0. The stored byte candidate table has 256 rows, but the ambient geometry
is `Z/257`. A packed representation may store a 257-row table including the
sentinel; byte softmax always scores roots 1 through 256 and never treats root 0
as a byte candidate.

Earlier denominator-256 and endpoint-256 interpretations are retracted. The
257th root is semantically useful rather than wasted: it separates absence from
every literal byte, including byte zero.

The initial treatments use the same wrapped byte coordinate on the input and
output sides. The principal readout is oriented circular, not projective.

## Current baseline geometry

The current PrimePhase model initializes eight residual lanes with a fixed
centered-orthogonal bit code. Its output head observes all 263 residual phases
through sine/cosine, projects them to eight learned output phases, measures each
candidate with `projective_ray_distance`, takes the norm over eight slots, and
uses negative scaled distance as a 256-way categorical logit.

The explicit projective quotient is confined to that output distance:

```text
d_ray(theta, phi) = min(d_circle(theta, phi), pi - d_circle(theta, phi))
```

It identifies antipodes. PrimePhase attention itself contains an oriented first
harmonic plus a learned second harmonic; it is not globally projective.

## Independent axes

### A. Source segmentation and transformer token packing

`A0 — singleton byte`
: One source byte is one transformer token. Width is identically one. This is
  the first and simplest treatment.

`A1 — maximal semantic-class run`
: One transformer token owns one maximal consecutive run under the fixed CP1252
  semantic classifier. Exact source bytes and run width are preserved. This is
  packing, not a flat learned subword vocabulary.

The run classifier currently distinguishes undefined/unavailable, letter,
number, functional whitespace, punctuation, symbol, control, and other. Whether
the run tokenizer uses all eight classes literally or the coarser four run kinds
already used by the semantic index is an unresolved axis; the two definitions
must not be conflated.

### B. Token payload representation

`B0 — one wrapped byte phase`
: A singleton token carries `theta(b)`.

`B1 — ordered packed byte phases`
: A run token carries the ordered sequence
  `(theta(b_0), ..., theta(b_{w-1}))` plus explicit width `w`. Packing must remain
  exactly reversible. Inactive slots use root 0; active byte slots use roots
  1 through 256. Width or an equivalent exact mask remains explicit so padding
  cannot participate in byte loss or attention by accident.

`B2 — categorical exact-run identity`
: A corpus-active run string is one categorical ID. This was discussed but is
  not the active interpretation: it creates a potentially enormous vocabulary,
  needs train-only construction and byte fallback, and discards the intended
  compositional byte geometry.

### C. Width and within-run order

Run width is explicit even though it is derivable from the payload. Candidate
width encodings include an exact bounded categorical value, integer/binary
coordinates, or a smooth circular/open-arc coordinate. The selected encoding
must preserve exact masking and must state whether nearby widths are intended to
be geometrically nearby.

Within-run byte order is not supplied by a bag of phase votes. It needs either
fixed residual slots, a typed intra-run position coordinate, or another ordered
packing law. Maximum supported run width and overflow splitting are empirical
design choices to make only after measuring the training corpus.

### D. Residual initialization

`D0 — designated byte lane plus workspace`
: Place the singleton wrapped byte phase in a typed lane, retain the hierarchy
  and semantic facts, and leave remaining phases as mutable workspace.

`D1 — packed byte slots plus facts and workspace`
: Place the ordered bytes of a class run into typed residual slots, encode width
  and class separately, and place root 0 in unused slots with an exact mask.

`D2 — full-residual rotary code`
: Repeat the byte root across many residual phases in parallel. Repetition may
  begin as coherent echoes; all lanes are mutable from the first block and can
  diverge under learned turns. Carter sees no inherent downside to testing this
  repetition. The exact reservation or additive law for hierarchy/class facts
  remains an explicit layout choice.

### E. Output unit and factorization

`E0 — next singleton byte`
: Produce one categorical distribution over the next source byte. This is the
  output law for the singleton experiment.

`E1 — structured next class run`
: Predict next-run class and width, then predict each owned byte with an oriented
  circular byte readout. Byte slots may be evaluated in parallel while every
  individual readout remains a one-byte distribution. Slots beyond target width
  are masked and contribute no byte loss.

`E2 — holistic next-run distance`
: Compare one predicted structured run object against complete candidate or
  target runs with a joint distance. Carter identified this as a plausible but
  trickier arm. It is parked until the structured parallel-byte arm establishes
  corpus statistics and a sound metric over unequal widths.

### F. Circular versus projective byte kernels

`F0 — oriented circular`
: Candidate evidence depends on the directed wrapped difference, for example
  `cos(phi - theta(b))` or an oriented shortest-arc kernel. This distinguishes
  antipodes and is the accepted principal kernel.

`F1 — projective diagnostic`
: Apply the current antipodal quotient. A single wrapped phase then aliases byte
  pairs separated by 128. It cannot be the sole exact-byte channel. It remains a
  diagnostic arm only when other oriented channels can break that alias or when
  the expected information loss is itself the measurement.

### G. Use of output residuals

`G0 — learned projection`
: Observe all output residual phases through sine/cosine and project to one or
  more byte-readout phases. This uses all residuals as features while retaining
  a small readout bottleneck.

`G1 — residual phases as byte votes`
: Treat multiple output residual phases as circular votes over byte candidates.
  For candidate byte root `x`, accumulate its residual votes and then apply one
  ordinary softmax across the 256 candidate totals:

  ```text
  V(x) = sum_j v_j(x)
  p(x) = exp(V(x)) / sum_{y=1}^{256} exp(V(y))
  ```

  The initial circular vote may be `v_j(x) = kappa_j*cos(phi_j-theta(x))`.
  Parallel repetition then contributes coherent selectivity. Vote scaling,
  normalization, and fixed versus learned `kappa` are recorded sub-axes; they
  must not be hidden inside an implementation default.

`G2 — parallel ordered byte slots`
: For a packed run, dedicate output slots or heads to ordered byte positions.
  Each active slot produces one circular byte distribution; width masks inactive
  slots. Every readout is byte-local even though the run is emitted in parallel.

Carter's phrase "use all the output residuals" establishes that `G1` and/or
`G2` belong in the product space; it does not yet select their aggregation law.

### H. Position geometry

Transformer token ordinal remains an ordinary context coordinate. A packed-run
treatment additionally has cumulative source-byte offset, within-run byte
position, and run width available as distinct quantities. Variable byte span per
token is normal and does not itself require a byte-budgeted context window.

The experiment must state which of these quantities are model-visible. BPB and
split ownership always use exact source bytes regardless of positional choices.

### I. Objective and normalization

Singleton loss is ordinary next-byte categorical cross-entropy. Structured-run
loss must report its factorization explicitly: class loss, width loss, and the
sum of active per-byte losses. The primary comparable metric is always

```text
BPB = total negative log2 probability assigned to owned source bytes
      / total owned source bytes
```

Auxiliary class or width objectives must be reported separately and must not be
silently folded into byte BPB. Sampling and validation must conserve exact bytes
and preserve the established train/IID/OOD document splits.

## Proposed controlled panels

### Panel 1 — wrapped singleton byte

Required accepted choices: `A0 + B0 + D2 + E0 + F0 + G1` with the same wrapped
root-257 coordinate on input and output. Hold corpus, document splits, byte
exposure, seed, residual width, depth, attention, optimizer, FP32 precision,
compilation, validation cadence, and logging fixed against the existing
PrimePhase panel. Record the exact fact-lane layout, vote scaling, and logit RMS
before launch.

The conservative `D0 + G0` projected treatment remains a separate control if it
is later useful; do not mix it into this direct repeated-vote arm.

### Panel 2 — semantic-class-run packing with parallel byte output

Required choices: `A1 + B1 + E1 + F0 + G2`. Measure run statistics first, then
fix the semantic-run partition, maximum packed width, overflow law, width code,
class target, byte-slot layout, masks, and model-visible source positions.

This panel tests packing and structured parallel output. It must not introduce a
corpus-active exact-run vocabulary or holistic run metric without becoming a
separate treatment.

### Panel 3 — holistic next-run distance

Use `A1 + B1 + E2` on its own branch after Panel 2. The metric must define class
mismatch, unequal widths, byte substitutions, insertions/deletions, padding, and
normalization. Circular byte substitution cost alone is insufficient to define
distance between variable-length runs.

### Diagnostic panel — projective byte readout

Use `F1` only on a separate branch and record the expected antipodal equivalence.
If no oriented side-channel exists, verify the byte-`b`/byte-`b+128` alias before
training and treat it as a deliberate lossy control.

## Branch topology

Each implemented arm gets a descriptive branch. Proposed names are:

```text
carters_intern/root257-singleton-circular
carters_intern/root257-singleton-residual-votes
carters_intern/semantic-class-run-parallel-byte-readout
carters_intern/semantic-class-run-holistic-readout
carters_intern/root257-projective-diagnostic
```

The currently created branch `carters_intern/ordered-257-byte-rotary` has the
correct denominator but not the accepted sentinel/vote treatment name and must
be renamed before model work.
Generated corpora remain untracked data; source, launchers, tests, manifests,
and design records are committed atomically on the relevant branch.

## Execution plan

1. Commit this product-space record before editing model code.
2. Rename the current branch to the accepted root-257 singleton arm.
3. Resolve Panel 1's residual initialization and vote aggregation explicitly.
4. Implement a named encoding/readout treatment without changing the baseline
   default; prove wrapping, injectivity, antipodal distinction, and exact input/
   output codebook identity.
5. Run Ruff, Ruff format-check, strict Pyright, CPU forward/backward, CUDA smoke,
   and FP32 eager/compiled loss-gradient agreement through UV.
6. Launch the 1,000-update compiled FP32 singleton treatment with every-step
   measurements, validation every 25 steps, independent checkpoints, build
   activity, exact source hashes, and the durable dashboard.
7. On a new analysis/implementation branch, measure semantic-class-run width and
   frequency distributions on training spans only. Record the chosen run
   partition, cap, and overflow law before generating artifacts.
8. Build and verify the reversible packed-run corpus. Prove source-byte
   conservation, split isolation, padding masks, width recovery, and fallback.
9. Implement and launch the parallel per-byte run output arm on its own branch.
10. Consider residual-vote, projective diagnostic, and holistic run-distance
    arms only as separately named treatments.
11. Prepend measured outcomes to `EXPERIMENT_JOURNAL.md`; record accepted design
    laws in `DESIGN_JOURNAL.md`; record shared-runtime or tokenizer debt in
    `DEBT_JOURNAL.md`; update `REBOOT.md` after each admitted launch.

## Required measurements

- train, IID validation, and OOD validation BPB by owned source byte;
- exact source bytes and transformer tokens seen;
- bytes-per-token distribution for packed runs;
- class and width accuracy/loss when present;
- run overflow/fallback rates;
- parameters and active residual/readout lanes;
- compile latency, update latency, throughput, and peak GPU memory;
- gradient norm, finite-value checks, eager/compiled agreement;
- code, corpus, split, semantic-index, prepared-input, and checkpoint hashes.

## Unresolved choices requiring Carter confirmation

1. Panel 1 exact layout: whether the three hierarchy/class facts reserve three
   non-repeated lanes or act as typed offsets on repeated byte roots.
2. Panel 1 vote scale: raw sum, width-normalized sum, square-root-normalized sum,
   and fixed versus learned positive `kappa`.
3. Run boundary table: eight literal CP1252 classes or the semantic index's four
   coarser run kinds.
4. Width representation, maximum packed width, and overflow splitting.
5. Whether packed-run output predicts class and width as supervised heads or
   derives them from emitted bytes and termination/mask structure.
6. Which source-position coordinates are model-visible in the packed treatment.
7. The metric and candidate law for holistic next-run prediction.
