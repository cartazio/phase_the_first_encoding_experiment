# Current Handoff

Author: Carter Schonwald

Last verified: 2026-08-10 (America/New_York)

Status: operational recovery note, not canonical authority. Verify every claim
against Git, source, journals, checkpoints, process state, and corpus manifests.

**Live-state authority:** `REBOOT.md` at the repository root is the current
operational state document; read it first. This handoff retains the verified
terminal-run records below. As of the 2026-08-10 consolidation, the intern
chains and the productofmadnese root257 campaign are merged into
`carter_intern/cleanup/consolidate_20260810`, every pre-cleanup branch tip is
preserved under an annotated `archive/<branch-name>` tag, and the readout
initialization is an explicit named axis defaulting to the historical Xavier
law (the silent zeros initialization is retired to a named option).

## Coordinate

- Windows Git root:
  `C:\Users\carte\Documents\carter_code_science\phase_the_first_transformer`
- consolidation branch: `carter_intern/cleanup/consolidate_20260810`
- pre-cleanup coordinate (superseded): branch `carters_intern/cpu-budget-8`
  at `9564a4d926692481cd6a814922ecbfe84aec6e5e`
- remote: `git@github.com:cartazio/phase_the_first_encoding_experiment.git`
- run Python only through `uv run ...`.
- strict static gates are `uv run ruff check src experiments` and
  `uv run pyright`.

Git history is the source iteration archive. Do not create timestamped source
snapshots. Do not delete or clean ignored logs, checkpoints, corpora, runs, or
clone caches: they are local experimental evidence.

## Terminal 200k corpus-scale result

Run:

`full_gitenberg_snapshot_v1__seqharmonic_m2_compactamp_phaseoffset__seqperiods17-67-257-1021__centered_orthogonal_bits__depth_scaled__l8__200000step__joint_256_arrangement_distance_nll__seed1847293651__2026-08-06_21-31-43_NYC`

Verified terminal journal state:

| Step | Targets | Train BPB | IID BPB | OOD BPB | Effective pass |
|---:|---:|---:|---:|---:|---:|
| 200,000 | 1,638,400,000 | 2.599 | 2.760 | 2.751 | 0.16885 |

- terminal checkpoint:
  `logs/full_gitenberg_snapshot_v1__seqharmonic_m2_compactamp_phaseoffset__seqperiods17-67-257-1021__centered_orthogonal_bits__depth_scaled__l8__200000step__joint_256_arrangement_distance_nll__seed1847293651__2026-08-06_21-31-43_NYC.step-200000.pt`
- training service completed and is inactive;
- terminal throughput: 66,153 target bytes/second;
- 11,615,360 trainable parameters;
- 141.05 predicted bytes per parameter;
- architecture key:
  `pure_phase_per_layer_sequence_harmonic_spectral_joint_byte_arrangement_distance.v0`;
- architecture schema version: 1;
- recorded clean Git commit:
  `484dacaea615fe736a816308ea9087f2674955d0`;
- model source SHA3-256:
  `da8d6a7f8b3c05f627a33c80195809707e43526046f165522b20d73c091a7cfe`;
- corpus SHA3-256:
  `ed25a4001cc4fe6485f14441cf748e117b03e43165ecfffbe6fa2de07d4d340d`;
- split SHA3-256:
  `d61f7c32b997d1be4313a117d3646ad300fa50b598746d380ed4684f827535ac`.

The run used eight layers, width 256, eight heads, context 256 bytes, batch 32,
and 8,192 next-byte targets per update. Validation improved throughout the run
and ended without a material IID/OOD rollover. The last few thousand updates
were schedule-limited: cosine decay had reached the `3e-5` learning-rate floor.

## Implemented model law

The persistent residual is amplitude-free phase state in `(S1)^256`. Real
tensors occur as transient observations, dense projections, interference
measurements, softmax weights, and SwiGLU intermediates; do not describe the
entire computation as phase-only.

Input phase banks occupy:

| Coordinates | Initial role |
|---|---|
| 8 | exact literal-byte identity |
| 24 | sequence coordinates |
| 24 | document identity and within-document position |
| 8 | byte flags |
| 192 | initially neutral latent workspace |

Every layer:

1. observes phase through sine/cosine;
2. adds learned Q/K/V angular turns;
3. injects immutable coprime sequence characters with periods
   `(17, 67, 257, 1021)` into Q/K;
4. scores causal attention with first-harmonic agreement plus a learned `m=2`
   spectral atom;
5. coherently aggregates oriented real payloads and resolves them into the
   receiver's parallel/transverse frame;
6. records mass, resultant, cancellation, coherence, entropy, and score mass in
   an interference ledger;
7. writes an attention phase increment, retracts modulo `2*pi`, then writes a
   ledger-conditioned SwiGLU phase increment and retracts again.

The decoder reads a disjoint eight-phase output bank and scores all 256 literal
byte arrangements by one unsquared joint projective-ray distance. It is a valid
nonfactorized categorical distribution and fixed the earlier independent-bit
readout ceiling. It still maps only eight output angles into 256 logits; the
resulting eight-dimensional logit manifold is a plausible remaining capacity
bottleneck, not an established diagnosis.

Angles wrap modulo `2*pi`. Sequence amplitudes have a meaningful bounded-write
contract. Reusing the same `[-1, 1]` compact-amplitude abstraction for harmonic
mixture ratios is questionable because harmonic-score normalization already
controls scale and the cap prevents an added harmonic from dominating the fixed
first harmonic. The completed run did not hit that cap in the inspected states.

The architecture provides shallow native operations for cyclic/abelian
character math: phase addition, relative-phase subtraction, integer harmonics,
coprime clocks, and interference. Gutenberg BPB does not establish that the
model learned exact algebraic composition. Explicit generator actions,
permutations/conjugation, relation objectives, and group-word extrapolation
remain future experiments.

## Training sampler semantics

Verified in `src/phase_the_first/corpus_sampling.py` and the run metadata:

- 28,932 training documents;
- 144,198 disjoint training segments;
- 9,703,361,792 sampleable targets per complete pass;
- sufficiently long training books reserve four interior IID holdouts totaling
  approximately 5%, with a 256-byte guard on both sides;
- the remaining regions become up to five training segments per book;
- 32 independent batch lanes receive segments from one shuffled permutation
  without replacement;
- each lane reads its segment sequentially in contiguous, non-overlapping
  256-byte windows;
- a lane receives the next shuffled segment only after exhausting its current
  segment;
- this 200k run did not approach one complete segment permutation, so repeated
  training windows are effectively absent;
- therefore 0.16885 effective passes means approximately 16.885% unique
  sampleable training coverage, not the earlier incorrect 15.5% estimate based
  on with-replacement sampling.

IID and OOD evaluation use a different length-weighted random-window sampler.
IID windows come from guarded excerpts inside training books; OOD windows come
from whole held-out books.

## Immediate authorized work

Finish and verify the newly initialized
[Fresh Prime Phase-Coordinate Model](../notes/fresh_prime_phase_coordinate_model_v4_20260807T161059NYC_0e572f64474b.md).
The source implementation, deterministic semantic parser, and resumable
corpus-bound SQLite index exist in the worktree. Do not migrate the 200k
checkpoint or add a compatibility adapter.

The active input layout is eight byte phases, word-in-sentence,
sentence-in-paragraph, one seven-way CP1252 class phase, and 252 zero-reference
workspace phases. All 263 lanes become mutable immediately. Exact context-window
position `theta_t = (pi/2)(t+1)/259` is added directly as a phase turn to Q and K
in every block; there is no rectangular sequence adapter. The only active output
is one joint 256-way byte categorical distribution; coordinate prediction is parked. Parser
ownership is resolved and executable: following whitespace belongs forward,
mixed punctuation remains with the sentence it closes, blank-line whitespace
opens a paragraph, and EOF whitespace is unavailable document-tail formatting.

## Packed-byte direction

“Stuff each token with bytes” means a global token should carry a fixed packet
of literal bytes while a causal local phase decoder preserves the exact
next-byte factorization. Do not replace a packet with one `256^k` class and do
not predict its bytes independently.

First candidate treatments:

- `k=4`: 32 exact byte-bit phase lanes and an effective 1,024-byte global
  context at 256 patch positions;
- `k=8`: 64 exact byte-bit phase lanes and an effective 2,048-byte global
  context;
- one shared causal local phase decoder conditioned on the global patch state
  and already observed/emitted bytes;
- distinct patch-position and byte-within-patch phase namespaces;
- reuse the joint 256-arrangement readout once per emitted byte.

Literal byte zero is NUL data, not absence. Under the current centered
orthogonal bit code, NUL is eight `-pi/4` zero-bit rays; `0xff` is eight
`+pi/4` one-bit rays; neutral angle-zero workspace is distinct. Variable or
terminal packet occupancy therefore needs an explicit validity/length field or
must discard incomplete terminal packets. Never use a zero-filled byte slot as
an implicit pad marker.

Known neighboring designs are MEGABYTE, Byte Latent Transformer, and Scratchpad
Patching. Their existence means byte patching is not itself novel. The likely
new construction is a typed packet of exact phase-coded bytes, a toroidal global
residual, and a causal toroidal microdecoder.

## Operational services

At this handoff, the training service and the previously named dashboard,
TensorBoard, and Trackio user services were inactive. Verify process state
instead of trusting this sentence before attempting to use a localhost UI.
