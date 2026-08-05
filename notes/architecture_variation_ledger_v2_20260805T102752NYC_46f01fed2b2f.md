# Phase Transformer Architecture Variation Ledger

Author: Carter Schonwald

Status: operational design and evidence ledger. Implemented claims are checked
against the repository and experiment logs; proposed claims are not implementations.

## Identity rule

Architecture names identify complete mechanisms, not vibes. In particular:

- `paired_phase.v1` is not phase-only;
- `polar_cone.v1` and `polar_angle.v1` carry amplitude/radius;
- `phase_scalar_hybrid.v0` has no amplitude attached to a phase coordinate;
- scalar residual state, phase observations, angular increments, attention weights,
  and phase coordinates are distinct types.

## Implemented variants

| Key | Residual state | Position/provenance | Attention | Nonlinearity | Decoder | First commit |
|---|---|---|---|---|---|---|
| `plain_real.v1` | Real vector | Learned sequence embedding | Ordinary causal SDPA | Real GELU MLP | Tied real linear | `1d6cb1c` |
| `coordinate_real.v1` | Real vector | Sequence/document phase rotations | Ordinary causal SDPA | Real GELU MLP | Tied real linear | `a998139` |
| `paired_phase.v1` | Real vector interpreted in pairs | Sequence/document phase rotations | Ordinary causal SDPA | Radius-conditioned pair rotation and radial transport | Tied real linear | `3f93320` |
| `polar_cone.v1` | `PolarConeState`: explicit scale plus phase disk/ray | Phase-ray rotations | Hermitian polar projections lowered to SDPA | `PolarRadialPhaseActivation` | Polar codebook inner product | `79cf168` |
| `polar_angle.v1` | `PolarAngleState`: explicit radius plus literal radians | Angle addition | Polar projections lowered through sine/cosine pairs to SDPA | `PolarAngleActivation` | Polar codebook inner product | `7e18a78` |

The implementation source for all current arms is
`experiments/phase_token_transformer/evil_polar_native_lm---draft-v1.py`.
The older paired controls also remain in
`experiments/phase_token_transformer/evil_paired_phase_lm---draft-v1.py`.

## Matched run evidence

All matched 10,000-update runs used 8 layers, width 256, 8 heads, context 64,
batch 256, 16,384 next-byte targets per update, BF16 autocast, seed 20260804,
and 163,840,000 total targets. Lower BPB is better.

| Variant | Parameters | Train BPB | IID BPB | OOD BPB | IID delta from plain | OOD delta from plain |
|---|---:|---:|---:|---:|---:|---:|
| `plain_real.v1` | 5,862,656 | 1.6031 | 1.7066 | 1.8720 | 0 | 0 |
| `paired_phase.v1` | 5,843,200 | about 1.620 | 1.7273 | 1.9149 | +0.0208 | +0.0430 |
| `coordinate_real.v1` | 5,846,272 | 1.6599 | 1.7386 | 1.8873 | +0.0320 | +0.0153 |

The `paired_phase.v1` endpoint is the exact checkpoint replay. Its original
inline 10,000-update validation record (`2.0867` IID, `2.2110` OOD) is invalid.
The run logs do not bind a Git commit or source hash, which remains provenance debt.

`polar_angle.v1` is not parameter matched: 3,254,400 parameters, 2.1239 IID BPB,
and 2.2007 OOD BPB at 10,000 updates. It must not be used as evidence against a
roughly 5.85M-parameter architecture without a matched-capacity replication.

### Post-10k continuation

The phase continuation reached 34,000 updates / 557,056,000 targets. Its inline
evaluator exactly matched independent checkpoint replays at 16,500 and 18,500.

| Step | Train BPB | IID BPB | OOD BPB |
|---:|---:|---:|---:|
| 10,000 | about 1.620 | 1.7273 | 1.9149 |
| 10,500 | 1.6044 | **1.7263** | **1.9085** |
| 12,500 | 1.5855 | 1.7267 | 1.9214 |
| 15,000 | 1.5833 | 1.7305 | 1.9338 |
| 18,500 | 1.5526 | 1.7352 | 1.9473 |
| 20,000 | 1.5495 | 1.7353 | 1.9554 |
| 25,000 | 1.5476 | 1.7476 | 1.9862 |
| 30,000 | 1.4983 | 1.7607 | 2.0136 |
| 34,000 | 1.4977 | 1.7718 | 2.0332 |

The best measured validation state is 10,500 updates. Continued training opens
the generalization gap; it is not evidence of double descent.

The coordinate-real continuation stopped at 13,500 updates. It remained flat:
best IID was 1.7376 at 11,500; best OOD was 1.8861 at 11,250; its final values
were 1.7390 IID and 1.8929 OOD.

One seed does not establish separations of a few hundredths of BPB. Treat these
as trajectories and architecture debugging, not ranked model claims.

## Corpus contract

Corpus v2 contains 25 training writings, one whole-writing OOD validation work
(`On the Origin of Species`), and one untouched test work (`The Cosmic Computer`).
IID validation uses 100 guarded segments, four from each training writing.

Authoritative local manifests:

- `data/phase_prose_sources_v2_20260804T235352NYC_dd1d28538533.jsonl`
- `data/phase_prose_spans_v2_20260804T235352NYC_27e4e4c6bc5d.tsv`

## Proposed variant: `phase_scalar_hybrid.v0`

Status: specified here; no implementation or run exists.

### State types

```text
Phase[P]             = angles on (S1)^P
Scalar[S]            = independent Euclidean state
PhaseObservation[P]  = periodic observations such as sin/cos
PhaseIncrement[P]    = tangent angular update
ScalarIncrement[S]   = Euclidean update

HybridResidual[P,S] = {
    phase  : Phase[P],
    scalar : Scalar[S],
}
```

`Scalar` is not a radius. No persistent amplitude is attached to any phase.
The provisional logical allocation is approximately two-thirds phase coordinates
and one-third scalar coordinates. Parameter and FLOP matching must use the actual
kernel shapes rather than counting one angle as two persistent channels.

### Input vector concatenation

```text
input_phase = concat(
    token_identity_phase,
    sequence_phase,
    provenance_phase,
    flag_phase,
)

input_scalar = zeros
```

The banks are concatenated, not multiplied or phase-added. Bank boundaries are
retained as typed metadata for initialization, diagnostics, and ablations. Hidden
layers may mix every coordinate.

| Bank | Initial domain | Purpose |
|---|---|---|
| Token identity | Maximin code on a reference-gauge hemisphere | High-capacity categorical separation |
| Sequence | Gauge-centered arc, initially width pi/2 | Ordered and nested sequence intervals |
| Provenance | Gauge-centered hierarchical arcs | Document/section/paragraph/source coordinates |
| Flags | Typed small arcs or discrete phase points | Boundaries, grouping, uncertainty, spelling, tone/prosody |

The reference gauge, byte `0x00`, padding, and BOS are distinct entities. Padding
is masked. The all-zero phase vector is not automatically assigned to a token.

### Token packing

For P token phases, lift a code to the unit sphere by

```text
E(theta) = (cos(theta_1), sin(theta_1), ..., cos(theta_P), sin(theta_P)) / sqrt(P)
```

Choose 256 codewords by maximizing the minimum chordal distance subject to the
gauge-hemisphere constraint. The codebook record must include the phase count,
domain, packing objective, minimum distance, nearest-neighbour distribution,
construction seed, and content hash. Compare arbitrary, frequency-aware,
structure-aware, and randomly permuted token-to-code assignments.

### Layer contract

```text
phase_observation = PeriodicLift(phase)          # sin/cos in v0

phase_increment, coherence =
    PhaseAttention(phase, coordinates)

scalar_attention_increment =
    ScalarAttention(scalar, phase_observation, coherence)

phase_cross_increment =
    PeriodicTangentMLP(scalar, phase_observation, coherence)

scalar_cross_increment =
    PhaseToScalarMLP(phase_observation, coherence)

phase  = retract(phase
                 + phase_increment
                 + phase_cross_increment)

scalar = scalar
         + scalar_attention_increment
         + scalar_cross_increment

scalar = scalar + ScalarSwiGLU(scalar)
```

Phase attention and scalar attention have independent causal softmax graphs.
Phase attention uses cosine similarity and a Kuramoto-style tangent update such
as a weighted sum of `sin(theta_source - theta_target)`. The general phase
nonlinearity is `PeriodicTangentMLP([scalar, sin(theta), cos(theta), context])`;
structured harmonic/Kuramoto mixers are inductive-bias branches, not the sole
claim to expressivity.

Scalar-to-phase paths may emit bounded direct angle increments, tangent rotor
drives, Q/K phase rotations, or scalar-conditioned harmonic couplings. Each is a
separate typed mechanism and experiment axis.

### Residual and decoder

There is one logical hybrid residual stream with two component laws:

- phase residual: group/tangent addition followed by retraction;
- scalar residual: ordinary addition.

No combined RMS normalization crosses phase and scalar components. Scalar state
may have its own normalization; phase state does not need radial normalization.

The first honest hybrid decoder combines phase-prototype cosine logits and scalar
linear logits while logging their separate contributions. Required ablations:

- phase decoder only;
- scalar decoder only;
- phase state masked;
- scalar state masked;
- strict phase-only feedback token representation.

Sequence and provenance prediction heads are separate supervision tasks. They
must not be described as regularization or as evidence that next-byte loss alone
learned where/when.

## Regularization audit and policy

### Existing runs

| Mechanism | Present? | Meaning |
|---|---|---|
| AdamW decoupled weight decay | Yes, 0.1 | Applied to every current parameter without semantic grouping |
| Global gradient clipping | Yes, 1.0 | Optimization guard, not regularization |
| RMSNorm/polar RMSNorm | Yes | State normalization, not regularization |
| Dropout | No | — |
| Activation/state L2 | No | — |
| Phase-update pressure | No | — |
| Coherence/diversity pressure | No | — |
| Codebook maximin pressure | No | — |
| Auxiliary sequence/provenance loss | No in the GPU language-model arms | — |

### Required hybrid parameter groups

```text
EuclideanWeight          -> ordinary AdamW decay candidate
ScalarBias               -> zero decay
NormalizationGain        -> zero decay
PhaseAngleParameter      -> zero ordinary decay
PhasePrototype           -> zero ordinary decay
ReferenceGauge           -> fixed or zero ordinary decay
PackedTokenPhaseCodebook -> frozen in v0
```

### Current parameter geometry audit

The current source contains only two learned objects which directly represent
phase geometry:

| Parameter | Geometric meaning | Ordinary weight decay? |
|---|---|---|
| `PolarAngleTokenEmbedding.phase` | Literal quotient-valued radians | No |
| `PolarTokenEmbedding.phase_components` | Redundant Cartesian representative normalized to an S1 ray | No |

For the normalized ray representative, isotropic decay scales both Cartesian
components together and is canceled by normalization until the representative
approaches the numerical floor. It is ineffective as geometric regularization
and eventually makes the chart less stable.

The following phase-related objects are not angular model weights:

| Object | Meaning | Policy |
|---|---|---|
| `PhaseCoordinates.*` | Fixed angle-valued buffers | Not optimized |
| `PhaseRayCoordinates.*` | Fixed sine/cosine ray buffers | Not optimized |
| `PhaseAngleCoordinates.*` | Fixed period and provenance-angle buffers | Not optimized |
| `PolarLinear.weight` / `PolarAngleLinear.weight` | Unconstrained complex Cartesian coefficients with magnitude and phase | Isotropic Euclidean decay is valid |
| `turn_from_*` | Euclidean coefficients which produce an angular increment | Decay as Euclidean weights |
| `turn_bias` | Euclidean bias before the bounded turn map | Zero decay by bias policy, not because it is an angle |
| `radius_root` | Square-root parameterization of nonnegative radius | Separate group; decay explicitly biases the old polar model toward its apex |
| RMSNorm gains and all biases | Euclidean gains/offsets | Zero decay by conventional optimizer policy |

Future direct phase parameters also receive zero ordinary decay:

- decoder phase prototypes;
- learned gauge or token-code angles;
- harmonic phase offsets;
- unit-modulus complex weights;
- learned coordinate phase offsets.

Future coupling strengths, attention projections, scalar-to-phase networks, and
phase-to-scalar networks remain ordinary Euclidean weights even though their
outputs participate in phase dynamics. A learned positive clock frequency should
be parameterized and regularized in log-frequency units, not decayed as though
its raw representation had a meaningful zero.

L2 on an angle representative is chart-dependent and incorrectly prefers the
chosen numeric zero. If a trainable phase codebook is later enabled, preserve its
geometry with a sector constraint and maximin/repulsive phase objective rather
than ordinary L2 on radians.

Literal total-variation distance is not a suitable uniformity objective between
a finite empirical codebook and continuous `Uniform(S1)`: the two measures are
singular, so their TV distance is already maximal. Histogram or kernel-smoothed
TV is definable but depends on the chosen bins or bandwidth. Also distinguish
TV *distance between distributions* from total variation of an ordered phase
field; they are different objectives.

Instrument before selecting a geometric penalty. Useful rotation-invariant
statistics include:

- Fourier resultants `abs(mean(exp(i * k * theta)))` for several harmonics `k`;
- pairwise chordal-distance quantiles and minimum distance;
- circular cross-channel correlations;
- local and global Kuramoto coherence;
- utilization/drift of the token-code torus patch.

A uniformity or repulsion prior is justified only after observing collapse or
codebook crowding. Semantic phase clusters, including antipodal clusters, may be
useful and should not be destroyed by an unconditional spread penalty.

Optional controlled axes, initially off:

- scalar-state energy pressure `lambda_s * mean(square(scalar))`;
- phase-step pressure `lambda_theta * mean(square(phase_increment))`;
- local/global coherence targets;
- trainable-codebook packing pressure.

These are distinct experiments. Do not enable a bag of penalties in the first
run or describe gradient clipping and normalization as regularizers.

## Required run identity

Every future run start record must serialize:

```text
architecture_key
architecture_schema_version
phase_dimensions
scalar_dimensions
input_bank_layout
packing_content_hash
attention_mechanisms
nonlinearities
decoder
parameter_groups_and_regularizers
parameter_count
estimated_flops_per_target
git_commit
dirty_worktree_fingerprint
source_content_hash
corpus_content_hash
split_content_hash
optimizer_and_schedule
seed
```

A filename or loose `arm` string is not sufficient architectural provenance.

## First experiment matrix for the hybrid

Hold corpus, batches, targets, initialization policy, parameter budget, estimated
FLOPs, schedule, and seed fixed.

1. `plain_real.v1` matched control.
2. `phase_scalar_hybrid.v0` with typed hybrid input banks.
3. Same hybrid with random token-code label permutation.
4. Same hybrid with scalar-to-phase cross-write disabled.
5. Same hybrid with phase-to-scalar cross-write disabled.
6. Same hybrid with phase attention disabled.
7. Same hybrid with scalar attention disabled.

Run a compile/finite-gradient smoke first, then 1,500 and 10,000-update gates.
Extend survivors by targets seen, not by an arbitrary large step count. Use at
least three seeds before interpreting differences of a few hundredths of BPB.

## Diagnostics

Log per layer:

- phase and scalar increment RMS;
- fraction of bounded phase increments near saturation;
- scalar norm and gradient norm;
- local and global phase coherence;
- attention entropy for both graphs;
- similarity/divergence between the two attention graphs;
- phase-to-scalar and scalar-to-phase Jacobian/gradient sensitivity;
- decoder logit contribution from each state component;
- masked-component validation BPB;
- sequence and provenance auxiliary accuracy/loss;
- packing minimum distance and nearest-neighbour drift if trainable.

Primary failure modes are scalar bypass, synchronization collapse, saturated
angular updates, and redundant attention graphs—not lack of nominal nonlinearities.
