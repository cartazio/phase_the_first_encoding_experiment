# Root-257 Input/Output Axes and Exact Resultant Law

Author: Carter Schonwald

Created: 2026-08-08 20:53:28 America/New_York

Status: accepted product-grid refinement and implementation law.

Parents:

- `rotary_class_run_product_space_v1_20260808T202037NYC_cfad55eabd48.md`
- `root257_vote_aggregation_grid_v1_20260808T205040NYC_8d309cbae072.md`

## Input and output are separate axes

An input byte encoding does not require the same output code or metric. Likewise,
an output law can be tested while retaining the existing input representation.
The earlier request to use root-257 on both sides defines one diagonal treatment,
not a permanent coupling law.

Singleton-byte input cells:

`I0 — centered orthogonal byte bits`
: Current eight fixed bit phases, three semantic facts, and zero workspace.

`I1 — repeated root-257 byte`
: Byte `b` uses root `b+1` of the 257 roots of unity. Repeat that phase across
  260 mutable residual lanes and preserve the current three semantic fact lanes.
  Root 0 remains null/nope/padding and is never a literal byte.

Singleton-byte output cells:

`O0 — projected projective bit arrangements`
: Current learned projection to eight output phases followed by joint projective
  distance to the 256 centered-bit arrangements.

`O1 — direct root-257 summed circular logits`
: All 263 final residual phases cast oriented circular votes for roots 1 through
  256. Sum candidate votes and apply one 256-way softmax.

`O2 — direct root-257 accumulated positive votes`
: All final residual phases contribute positive circular bumps. Sum positive
  candidate mass and normalize across roots 1 through 256.

`O3 — projected root-257 circular votes`
: Observe all residuals, project to a smaller typed voter bank, then use a named
  circular aggregation law. This controls direct-residual versus learned-readout
  bottlenecks.

## Causal singleton grid

| Cell | Input | Output | What it isolates |
|---|---|---|---|
| `I0×O0` | bit | projective bit | Existing baseline |
| `I1×O0` | repeated root-257 | projective bit | Input/attention geometry |
| `I0×O1` | bit | summed circular | Direct circular output law |
| `I1×O1` | repeated root-257 | summed circular | Same-code interaction cell |
| `I0×O2` | bit | positive circular | Positive-vote output law |
| `I1×O2` | repeated root-257 | positive circular | Full positive-vote interaction |

The existing baseline supplies `I0×O0`. Run the three remaining summed-logit
corners before attributing a diagonal improvement to input, output, or their
interaction. Positive-vote cells then test aggregation without rewriting the
input hypothesis.

Every implemented cell receives its own branch and run identity. Shared code may
expose named configuration axes, but no run may omit its exact input and output
choices from provenance.

## Exact cheap computation for `O1`

For residual phases `phi_j`, candidate root angle `theta_x`, and vote scale
`kappa`:

```text
V(x) = kappa * sum_j cos(phi_j - theta_x)
```

The candidate-by-voter matrix is unnecessary. Define the complex resultant:

```text
A = sum_j cos(phi_j)
B = sum_j sin(phi_j)
```

Then exactly:

```text
V(x) = kappa * (A*cos(theta_x) + B*sin(theta_x))
p(x) = softmax_x(V(x)), x in roots 1..256
```

The output therefore costs `O(residual_width + byte_vocabulary)` per token and
needs no learned vocabulary matrix. Resultant direction is the favored byte
coordinate; resultant magnitude records voter coherence and supplies adaptive
selectivity. Disagreement cancels before candidate scoring.

This exact reduction is a computational advantage, not an approximation. It
also states the cell's restriction: at fixed context, its candidate logits are a
first-harmonic circular law. The positive-vote cell exists to test whether
retaining multiple residual clusters improves byte BPB enough to justify its
additional compute.

## Exposure and coherence hypothesis

Carter's empirical judgment is that the established corpus exposure is already
sufficient for strong learned coherence. The 1,000-update Phase panel observes
10,537,000 target bytes. Parallel repetition may begin as echoes, but different
residual paths receive learned turns and can align, cancel, or diversify through
training. Coherent repetition is therefore a cheap encoding of compute rather
than presumed wasted capacity.

Record, per measurement:

- mean resultant magnitude;
- mean normalized coherence `|resultant| / active_voters`;
- learned/fixed `kappa` and effective concentration `kappa*|resultant|`;
- candidate logit RMS and entropy;
- train/IID/OOD BPB.

These values distinguish failure to develop coherence from coherent but
misdirected or overly restricted output geometry.

## Scale sub-grid

The exact reduction does not select scale. Named options are:

```text
T0 raw resultant, fixed kappa
T1 mean resultant, fixed kappa
T2 square-root-normalized resultant, fixed kappa
T3 raw resultant, learned positive kappa initialized as 1/263
T4 mean resultant, learned positive kappa initialized as 1
```

`T3` and `T4` are algebraically identical at initialization but expose different
provenance and parameter interpretation. The first implementation uses one
learned positive global scale and records both raw and normalized coherence. A
short preflight measures initial loss/logit RMS before admitting a full run; scale
changes after that preflight are separate run cells rather than silent tuning.

## Encoding-trainability axis

Fixed versus learned root locations are independent on input and output.

`L0 — fixed uniform root-257`
: Root 0 is null and byte roots 1 through 256 remain exactly uniform.

`L1 — order-preserving learned root-257`
: Learn 257 positive circular gaps that sum to one turn, initialized uniformly.
  Root 0 remains fixed at phase zero; byte root `r` is the cumulative angle after
  gaps 0 through `r-1`. A softmax over gap logits guarantees positive gaps,
  exact wrapping, stable byte order, and no collisions while permitting learned
  nonuniform byte density.

`L2 — unconstrained learned byte phases`
: Initialize at uniform roots and learn one circular phase per byte independently.
  This permits crossings, collapse, and arbitrary permutation. It is a later
  diagnostic, not silently equivalent to `L1`.

Input and output tables may be fixed/fixed, learned-input/fixed-output,
fixed-input/learned-output, shared learned, or untied learned. A shared table
tests whether one learned geometry benefits both routing and classification;
untied tables test whether the two uses prefer different arrangements.

Every learned-code run records gap entropy, minimum and maximum gap, displacement
from uniform roots, order invariants, input/output angular alignment, and any
near-collision threshold crossings. Root 0 is never a byte target.

## Bounded 10K factorial

The target is not one favored treatment. It is a bounded factorial of 16 fixed-
encoding core singleton cells, expandable to at most 32 admitted cells:

```text
2 input laws
  I0 centered-bit input
  I1 repeated root-257 input

x 2 circular aggregation laws
  O1 summed circular logits
  O2 accumulated positive circular votes

x 2 residual-readout laws
  direct final-residual voters
  learned projected voter bank

x 2 named scale laws
  coherent/raw with learned positive scale
  normalized/mean with learned positive scale

= 16 fixed-encoding singleton cells
```

The remaining budget admits at most 16 information-gaining extensions chosen
from order-preserving learned input/output counterparts and verified class-run
packing counterparts. Do not blindly double both axes into 64 cells. Use the
fixed singleton panel to select which aggregation/readout/scale laws deserve the
learned-code and packed-run crosses.

The current projective-bit baseline and targeted projective isolation arms are
controls alongside this factorial; do not force invalid projective/packed-run
crosses merely to make the table rectangular.

Every admitted primary cell runs 10,000 optimizer updates. Under singleton byte
sampling that is 105,370,000 target bytes (`41 * 257 * 10,000`). One-, ten-, or
hundred-step executions are compilation, finite-gradient, or telemetry gates
only and never count as grid results. Class-run cells match exact owned source-
byte exposure rather than assuming equal token counts imply equal data.

The grid launcher is sequential on the single RTX 3060, resumable, and records a
board row before process start. Each row contains branch/commit, axis values,
seed, run state, journal, checkpoint directory, start/finish times, return code,
terminal BPB, bytes/tokens seen, and artifact hashes. A failed cell does not
erase or silently skip its row.

## Proposed branches

```text
carters_intern/root257-input_projective-bit-output
carters_intern/bit-input_root257-summed-output
carters_intern/root257-input_root257-summed-output
carters_intern/bit-input_root257-positive-output
carters_intern/root257-input_root257-positive-output
```

The active branch `carters_intern/root257-singleton-summed-circular-logits` is
the first direct diagonal `I1×O1` implementation branch. Each further admitted
cell receives an equally explicit branch; shared infrastructure is committed
before forking so branch differences remain treatment-local.

## Verification

For each cell, prove:

1. input treatment and output treatment vary independently;
2. root-257 byte table uses roots 1 through 256 and excludes root 0;
3. exact resultant logits equal the explicit vote-matrix oracle on random phases;
4. probabilities are finite and sum to one;
5. gradients reach every active residual voter and any learned scale;
6. telemetry matches independently recomputed resultant/coherence values;
7. FP32 eager/compiled loss and gradients agree;
8. run provenance records both axes, scale law, source hashes, and Git state.
9. a terminal 10,000-step record and board row exist before the cell is counted.
