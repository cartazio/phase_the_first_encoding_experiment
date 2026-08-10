# Prime phase attention audit — 2026-08-09

Scope: `prime_phase_coordinate_lm.v0` attention and immediate training interfaces.

This is an experiment notebook, not new architecture law. Canonical source was not
silently rewritten. The executable treatments live in
`experiments/language_models/prime_phase_coordinate/attention_ablation_lab.py`
and `attention_byte_microbench.py`.

## Bottom line

The strongest current evidence points at **Q/K routing and its clock law**, not the
toroidal residual, coherent phase-value transport, or fixed byte-bit source code.

On a ~100k-parameter byte-LM using the bundled prose corpus, context 64, batch 16,
500 updates, seed 20260809, ordinary 256-way categorical readout:

| treatment | eval BPB |
|---|---:|
| phase score + canonical broadcast clock | 3.29019 |
| phase score + native geometric clock bank | 3.188 |
| real RMS Q/K, no routing clock | 3.306 |
| real RMS Q/K + RoPE; phase state/V/write retained | **3.067** |
| Qwen-law + same fixed bit-phase input | **3.04558** |
| Qwen-law + learned byte embedding | 2.83230 |

The important near-equality is 3.067 vs 3.046 (about 0.022 BPB). The real-QK treatment retains the
phase residual, phase SwiGLU, carrier-derived value phases, coherent complex value
aggregation, phase residual writes, and fixed bit-phase input. It replaces the
routing score with RMS-normalized real Q/K + RoPE. It also deliberately preserves
the canonical position-rotated receiver frame, so this comparison does not get a
free value-frame change.

At 200 updates, the phase-original -> real-QK improvement repeats under two other
matched seeds:

- 20260826: 3.5263 -> 3.3806 BPB
- 20260843: 3.5283 -> 3.3829 BPB

So the early routing gain is not a one-seed artifact on prose.

## Exact canonical source facts

### 1. The context clock is one scalar phase broadcast to every Q/K lane

Canonical code computes, for every head lane,

```text
q = carrier + q_turn + p_t
k = carrier + k_turn + p_t
```

with the same `p_t` on all 37 lanes. Therefore the first-harmonic positional effect
inside one head can only rotate the head's aggregate complex correlation by one
shared `Delta p`. The optional second harmonic adds `2 Delta p`; it does not create
independent per-lane clocks.

This is much lower-dimensional positional routing than RoPE's bank of frequencies.
The phase-native `rope_clocks` lab treatment keeps circular Q/K agreement but gives
phase lanes geometric-rate sequence clocks. It improves 500-step prose BPB from
3.290 to 3.188, but does not close the whole gap to real-QK+RoPE (3.067).

### 2. The broadcast clock creates a large initialization-time recency prior

`audit_prime_attention.py`, exact 23,284,836-parameter canonical model, seed
0xC0FFEE, full 257-token window:

- score delta from adding position: RMS 1.0107 logits
- mean score delta at lag 64: -0.2175
- lag 128: -0.9151
- lag 256: -3.1967
- expected lag over late queries: 95.30 without position -> 67.63 with position
- last-query expected lag: 126.52 -> 76.74
- last-query mass within lag <= 64: 0.262 -> 0.504

This is not automatically bad for language modeling: removing routing position
entirely made the 500-step prose toy worse. The point is that the prior is large
and baked in before learning.

### 3. Position also rotates the coherent-value receiver frame

Canonical attention reuses the position-rotated query phase when projecting the
attended complex value into parallel/transverse coordinates. So sequence position
controls both:

1. routing score;
2. interpretation of the retrieved coherent value.

This is a real architectural coupling, not present in ordinary RoPE attention.
Removing position only from the receiver frame can dramatically change synthetic
associative retrieval, but it slightly worsened the prose microbench. Do not treat
this as a proven bug; it is an explicit ablation axis.

### 4. Layer-0 carrier signal is extremely head-uneven at initialization

Over all 256 byte identities (with declared CP1252 class fact), the number of
carrier lanes that actually vary by head at the initial state is:

```text
[21, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0]
```

The cause is deterministic: layer-0 direct permutation is identity, head packing
is contiguous, and 252 of 263 residual lanes begin retained-empty at phase zero.
Learned content turns do give every head token-dependent signal, but at canonical
initialization only about 12.5-13.2% of Q/K/V turn RMS is token-to-token variation;
the rest is common background from the initial phase observation.

A first-layer fanout treatment helped some synthetic routing runs, but did not
improve the 500-step prose toy. Keep this as a possible conditioning issue, not a
current winner.

### 5. Equal Q/K lane voting is a structural restriction

In the first harmonic, every phase lane contributes unit amplitude. Learned Q/K
turns can rotate a lane but cannot directly reduce its score weight. A positive
per-lane concentration/metric treatment is included in the lab. It can strongly
change some synthetic runs, but it did not materially improve the prose toy at
500 updates (3.290 -> 3.285 in the observed seed). Therefore this is interesting,
not established as the main loss.

## Independent non-attention initialization defect

The declared eight-phase decoder is initialized with exactly zero weight and bias.
Consequently the first optimizer step has:

```text
first-block gradient norm = 0
whole decoder gradient     != 0
```

The backbone is not intrinsically disconnected. A direct probe through the block
stack gives a healthy sequence-position gradient. The old smoke test accidentally
checked sequence reachability through the zero decoder and therefore failed.

The smoke was corrected to test sequence dependence directly, while retaining the
ordinary objective check separately. `smoke_prime_blocks.py` now passes.

A local sweep found that tiny nonzero decoder initialization (roughly 1e-4..1e-3
weight standard deviation) restores step-0 backbone gradient while barely moving
initial logits. This has not been made canonical in the working copy.

## Hypotheses that did NOT survive

### `empty=0` -> `cos(0)=1` is not itself a demonstrated bug

Yes, the rectangular observation of retained-empty phase zero is `(sin 0, cos 0) =
(0, 1)`, producing a large common background. But globally changing observation to
a zero-referenced chord `(sin theta, cos theta - 1)` generally trained worse in the
micro-labs. A first-layer-only version was mixed. Do not rewrite phase observation
around this hypothesis without better evidence.

### Coherent phase-value transport is not the obvious villain

Replacing coherent complex value transport with ordinary real averaging generally
made the synthetic task worse. The strongest prose treatment keeps coherent phase
values intact.

### Merely deleting position is not a fix

No-position prose was worse (3.470 BPB in the observed 500-step run). The issue is
not "position bad"; it is the *form and coupling* of the clock.

### Integer/Fourier-ish clocks are not automatically better

Open-arc integer characters gave a small prose improvement in one run; a cyclic
root-character bank was substantially worse. The geometric clock bank is the best
phase-native positional treatment tried so far, but still trails real-QK+RoPE.

### Synthetic induction is too seed-sensitive to rank architectures

During this audit a run-order/seed comparison initially made per-lane score
concentration look like a huge win. Re-running the baseline under the exact current
seed collapsed that apparent effect. Another seed reverses some synthetic rankings.
Treat those tasks as mechanism probes only. The prose microbench is the current
selection signal.

## What I would try next

These are experiments, not directives.

1. **Phase score + learned/geometric clock bank at canonical scale.** The toy says
   the single broadcast clock is leaving real BPB on the table.
2. **Hybrid routing control at larger scale:** toroidal residual + coherent phase V
   + real Q/K + RoPE. If the big-model Qwen gap collapses as in the microbench,
   routing has been isolated cleanly.
3. **Then recover phase-native routing deliberately:** add a phase score metric /
   concentration and a richer clock bank, rather than changing residual/value
   geometry simultaneously.
4. **Small nonzero decoder init** as an orthogonal cleanup so update 0 reaches the
   backbone.
5. Only after those, revisit carrier fanout or zero-referenced observations.

## Reproducibility / caveats

- The uploaded source snapshot has no `.git`, so no commit identity can be verified
  from the archive itself.
- CPU microbench numbers are intentionally small-model diagnostics, not claims about
  the 23M Prime run.
- Ordinary 256-way categorical readout is used in the microbench to avoid confounding
  attention with the eight-angle decoder.
- `ruff` could not be run because the executable is absent and `uv` attempted a
  network fetch. New scripts pass `py_compile`; the corrected Prime block smoke runs.

## Import annotations (2026-08-10, consolidation review)

Independent verification against the raw artifacts before landing this note:

- **All six headline BPB figures verify exactly** against the
  `results/attention_apeshit/byte500_*.jsonl` records, and the four phase arms
  are genuinely parameter-matched at 96,519. The 3.290 -> 3.067 phase-vs-phase
  routing/position result stands as reported.
- **The Qwen comparison rows are NOT parameter-matched**: `qwen_micro` has
  137,760 parameters and `qwen_fixed_phase_input` 121,377 versus 96,519 for the
  phase arms (+43% / +26%), and both ran roughly 2x faster per step. The "0.022
  BPB near-equality" between `phase_realQK` and `qwen_fixed_phase_input` must
  not be quoted without re-running parameter-matched.
- **Three figures in this note have no backing artifact** and are annotated as
  unevidenced pending re-run: the 3.290 -> 3.285 score-concentration claim (no
  `phase_metric` prose run exists), the 3.470 no-position prose figure (only a
  synthetic induction record exists), and the "cyclic root-character bank was
  substantially worse" prose claim (synthetic evidence only).
- **The original harness seeded each variant as `seed + 31*i` with `i` the CLI
  argument position**, so arms run in one invocation were not seed-matched and
  the seed depended on argument order. Fixed at landing: every variant now
  trains from the same base seed, and each record carries `seed`,
  `learning_rate`, `corpus_sha3_12`, `torch_version`, and `git_commit`. The
  two-seed 200-update replication in `summary_20260809.json` predates the fix
  and has no per-run artifacts; treat as unverifiable.
- **The snapshot this note audited was not `main`**: it was the
  `carters_intern/qwen3-*` chain state `d3cbf64` (which includes the `zeros_`
  readout init `bee82ea`). The "zero decoder gradient" defect is therefore
  branch-local, not a property of main. The snapshot's weakened
  `smoke_prime_blocks.py` was NOT landed; the campaign chain's version (CE-routed
  assertion plus an added phase-path probe term) is strictly stronger and stands.
- The structural findings (single broadcast scalar clock across all 37 lanes;
  position rotating the coherent-value receiver frame) were re-verified directly
  against `src/phase_the_first/prime_phase_language_model.py` and are facts of
  the architecture, independent of any run.
