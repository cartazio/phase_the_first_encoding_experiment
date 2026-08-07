# Fresh Prime Phase-Coordinate Model

Author: Carter Schonwald

Status: active implementation contract. This specifies a newly initialized
model. There is no checkpoint migration, compatibility adapter, auxiliary
coordinate prediction loss, or protected residual lane.

## Search claim

The treatment tests whether a toroidal residual becomes easier to train when
exact byte identity and source-structure facts directly initialize phase lanes,
while exact context-window position steers every layer's routing. All initialized
lanes become ordinary mutable residual state at the first block. Distinct nearby
prime base dimensions reduce accidental shared-factor and parity coincidences;
that is an experimental bias, not a theorem about learned dynamics.

## Base dimensions

```text
context positions       257
phase residual width    263
layers                    11
attention heads           13
phase width per head       37
attention inner width     481 = 13 * 37
phase SwiGLU width        577
batch                      41
```

The prime rule applies to independently selected base dimensions. Derived
products, squares, the 256-byte alphabet, and repeated tensor axes are allowed.
Attention inner width is independent of residual width; phase agreement scores
use `1 / sqrt(37)`.

The attention carrier preserves every residual phase directly and appends a
small character-convolution bank:

```text
263 direct residual phases
218 locally convolved character phases
---------------------------------------
481 attention phases = 13 heads * 37 lanes
```

Each convolved phase is an exact three- or five-tap integer character evaluated
over the cyclic residual-coordinate axis. Heads use distinct dilation strides;
layers rotate convolution centers so the 45 residual coordinates omitted as
centers in any one block do not remain omitted through depth. All kernels have
integer coefficients summing to one, preserving global phase covariance. The
direct coordinates make the lift injective rather than a compression or a claim
of 218 additional state dimensions.

## Initial token state and fact lifetimes

The persistent residual is `Phase[..., 263]`. Initial lane placement is direct,
without a learned input projection:

```text
lanes   0:8     fixed centered-orthogonal byte-bit phases
lane      8     word-in-sentence phase
lane      9     sentence-in-paragraph phase
lane     10     CP1252 semantic-class phase
lanes 11:263    zero-reference mutable phase workspace (252 lanes)
```

This table describes initialization only. The first block may change every lane,
including lanes `0:11`; byte identity, document hierarchy, and byte class do not
remain protected architectural primitives. Literal byte zero is data, not
absence. The exact context-window position is not stored in those 263 lanes. It
is re-supplied to every block as a separate typed phase fact. Its angle is added
directly to Q and K; it is not rectangularized through sine/cosine and has no
learned sequence adapter.

The context-window position for integer `t = 0..256` is

```text
q_context(t) = (t + 1) / 259
theta_context(t) = (pi / 2) * q_context(t).
```

This position resets with each sampled window. It is not a document position or
provenance coordinate.

For zero-based item index `i` in a containing unit of `N` semantic word units,

```text
q(i, N) = (i + 1) / (N + 2)
theta(i, N) = (pi / 2) * q(i, N).
```

The hierarchy values are soft placement signals in the open first quadrant.
Angle zero is reserved for unavailable structure. Their rational construction is
not an exact latent numerator/denominator encoding.

## CP1252 semantic class phase

Classification is total and mutually exclusive over all 256 byte values. Decode
each byte as Windows-1252, then apply this precedence:

1. undefined mapping;
2. Unicode whitespace;
3. alphabetic;
4. numeric;
5. Unicode punctuation family;
6. Unicode symbol family;
7. remaining Unicode control/format family;
8. other.

The zero state is the undefined/unavailable sentinel. Seven semantic classes use
the open-first-quadrant law

```text
theta_i = (pi / 2) * (i + 1) / (m + 2),  i = 0..m-1,  m = 7.
```

The exact mapping is:

| State | Phase | CP1252 byte count |
|---|---:|---:|
| undefined/unavailable | `0` | 5 |
| letters | `pi/18` (10 degrees) | 126 |
| numbers | `pi/9` (20 degrees) | 16 |
| functional whitespace | `pi/6` (30 degrees) | 11 |
| punctuation | `2*pi/9` (40 degrees) | 45 |
| symbols | `5*pi/18` (50 degrees) | 28 |
| controls | `pi/3` (60 degrees) | 25 |
| other | `7*pi/18` (70 degrees) | 0 |

The five undefined CP1252 bytes are `0x81`, `0x8d`, `0x8f`, `0x90`, and `0x9d`.
CP1252 is a deliberately temporary byte-local semantic adapter, not a Unicode
tokenization claim.

## Lazy document structure

The corpus remains a raw byte stream. A corpus-bound SQLite index stores
compressed semantic-run arrays per document and is not on the per-update hot
path. Semantic word units are maximal runs of one of four kinds:

- letters and numbers together;
- functional whitespace;
- punctuation and symbols together;
- controls, other, and undefined bytes together.

A punctuation/symbol run closes a sentence when it contains ASCII `.`, `!`, or
`?` and is followed by a whitespace run with later non-whitespace content. The
whole mixed punctuation run remains in the sentence it closes. Following
whitespace belongs forward to the sentence it opens and is itself a semantic
word unit. A whitespace run containing `CR? LF`, optional spaces/tabs, then
`CR? LF` opens a new paragraph and sentence. Final whitespace is document-tail
formatting: it creates no ghost sentence and has unavailable hierarchy values.

The index records corpus, manifest, parser, and byte-table identities. Active
document arrays are decoded and cached in RAM.

## Layer law

Every block constructs the `263 + 218` attention carrier. The 263 direct
coordinates are distributed exactly once across the heads: three heads receive
21 direct plus 16 convolved lanes, and ten receive 20 direct plus 17 convolved
lanes. Every 37-lane head therefore contains literal and composed views of the
current mutable residual.

The block observes mutable residual content through sine/cosine for its learned
content projections. The exact per-token context-position angle itself remains a
phase and is added directly to every Q and K lane. It therefore contributes the
relative angle `theta_i - theta_j` to phase agreement without a Euclidean
sequence projection. Content supplies V. Q and K within a head share carrier
coordinates before their distinct learned content turns. The phase SwiGLU does
not receive a rectangularized copy of sequence position. Document hierarchy and
byte class are not re-supplied after the initial embedding.

Each block performs:

1. direct-plus-locally-convolved integer-character carrier construction;
2. learned angular Q/K/V turns;
3. exact context-position turns in Q/K;
4. causal first-harmonic phase-agreement attention;
5. a learned `m=2` score atom with compact amplitude and circular offset;
6. coherent complex value aggregation in the receiver frame;
7. interference-ledger observations;
8. an attention phase residual write and retraction modulo `2*pi`;
9. a ledger-conditioned phase SwiGLU write and retraction.

Intrinsically angular parameters retract on `S1`. Parameters whose declared type
is a compact interval are projected after updates. Ordinary mixing coefficients
remain Euclidean; producing angular output does not make a coefficient an angle.

## Output law

The model predicts only the next byte. Eight learned output phases are compared
jointly with all 256 centered-orthogonal byte arrangements. The negative joint
projective-ray distances are logits for one categorical distribution and train
with ordinary 256-way cross-entropy. The previous independent-bit Bernoulli NLL
and its factorized byte law are forbidden.

No sequence, word, sentence, paragraph, document-position, or document-ID
coordinate is predicted in this treatment. Coordinate readouts and
coordinate-driven completion are recorded as future experiments. Report BPB as
the byte categorical cross-entropy divided by `ln(2)`.

## Verification and staged run

Before training:

1. assert primality and intended derived products;
2. prove the 257 context phases are injective and remain in the open quadrant;
3. verify the exhaustive CP1252 partition, exact class counts, and phase law;
4. verify the `8 + 3 + 252 = 263` input layout and immediate lane mutability;
5. verify semantic-run ownership, EOF-tail behavior, SQLite identity, and resume;
6. check causal masking, finite gradients through the direct context angle, and
   the absence of a rectangular sequence adapter;
7. run Ruff, changed-file Ruff format-check, and strict Pyright;
8. run CPU forward/backward, actual-shape CUDA eager, and compiled/eager parity;
9. record parameter count, compile latency, steady-state throughput, and source
   hash.

The first run uses 10,537 target bytes per update (`41 * 257`) and logarithmic
checkpoints plus terminal and manual-request checkpoints:

```text
100 updates       1,053,700 target bytes
1,000            10,537,000
10,000          105,370,000
50,000          526,850,000  if the trajectory is useful
100,000       1,053,700,000  if continued exposure is justified
```

Every run records seed, full configuration, Git commit and dirtiness, model
source path and SHA3-256, corpus/split/index identities, targets seen, effective
passes, train/IID/OOD byte BPB, gradient norm, and throughput.

## Parked treatment: structured provenance dropout

In a later treatment, sample a configured fraction of minibatches and replace
the entire available document-coordinate bundle with zero/unavailable values for
that minibatch. The decision is bundle-level, not independent coordinate noise.
It is not active in the first run.
