# Compact-support cost panel

Target-matched 400-step byte LM on `phase_prose_corpus_v2` (SHA3-12
`23e139d6c69c`), width 64 / 3 layers / 4 heads / context 128 / batch 16 /
seed 20260810, AdamW 3e-3 cosine, CPU. Produced 2026-08-10 in an external
Fable session (`compact_support_experiment_bundle_v1`); imported with results
verified against the raw JSONL. Every arm shares backbone shape, seed, batch
geometry, schedule, and targets-per-update — only the mechanism varies.

Replicate any arm (about 1–4 minutes on CPU):

```
uv run python experiments/compact_support/targetmatched_compact_harness.py \
  --variant vanilla_full \
  --corpus data/phase_prose_corpus_v2_20260804T235352NYC_23e139d6c69c.txt \
  --output results/compact_support/replay_vanilla_full.jsonl
```

## Recorded panel (best validation BPB, step ≤ 400)

| variant | trainable params | best val | final val | notes |
|---|---:|---:|---:|---|
| `vanilla_full` | 192,512 | 3.4091 | 3.4327 | nn.Linear/nn.Embedding, 256-way head |
| `box_full` | 192,512 | 3.5721 | 3.6047 | every parameter an angle, `W = r·sin θ/√fan_in`; exactly param-matched |
| `stiefel_full` | 686,400 stored | 3.6646 | 3.6934 | Cayley Stiefel frames + box embeddings; asserted 100% compact |
| `vanilla_phase8` | 176,640 | 5.1487 | 5.1487 | vanilla backbone, 8-angle projective-ray head |

Costs (best-vs-best): compact box **+0.163**, compact Stiefel **+0.256**,
8-angle projective head **+1.740** BPB.

## Reading

- All-compact weights are cheap at this scale; the projective-8 head is the
  dominant short-horizon deficit even on a vanilla real backbone. Together
  with the parameter-matched attention audit (routing/position ≈ +0.22) this
  orders the deficit stack: head ≫ routing/position > compact weights.
- This complements, not contradicts, the root257 campaign: there the
  projective-8 head was the best AMONG phase readouts; here it is priced
  against a full 256-way softmax head.

## Caveats

- One seed, 400 steps. The box-vs-vanilla gap GROWS with steps (0.112 at 200,
  0.139 at 300, 0.172 at 400) and box train BPB ticked up between steps 300
  and 400 — 0.163 is a 400-step statement, not an asymptote. Angle parameters
  likely want their own learning-rate treatment.
- `stiefel_full` stores 3.6x the parameters but its effective degrees of
  freedom are slightly BELOW vanilla (Stiefel slice + per-row scale); the
  Cayley solve is O(frame^3) per forward and roughly doubles wall time.
- `vanilla_phase8` has ~8% fewer parameters than `vanilla_full` (small next to
  a 1.74 BPB effect) and its loss slope at step 400 is still steep, so part of
  the head cost is learning speed rather than a ceiling. Fixed codebook
  (∓π/4) and fixed logit scale (4.0) are untested knobs.
- The box+phase8 combined arm (the configuration closest to the actual
  phase-first models) was not run.
- `CompactBoxLinear` here and `CompactPhaseLinear(SINE_CENTERED)` in
  `src/phase_the_first/compact_matrix.py` are the same idea with different
  scaling conventions (radius/√fan_in vs bare sin); unify before building on
  either.

# Class-run packet panel

`class_run_packet_lm.py` (+ `class_run_packet_statistics.py`) tokenizes the
byte stream as maximal same-kind runs (alphanumeric / whitespace / symbolic /
other — the SemanticRunKind collapse of the CP1252 classes), capacity-split at
k=8 into continuation packets. Segmentation is a deterministic transducer of
the bytes, so p(bytes) factorizes exactly per byte with zero boundary
probability mass; a causal microdecoder emits each packet's bytes one at a
time. Tokens are LEGIBLE: each is a word-run, whitespace-run, or
punctuation-run with explicit kind, length, and content fields. Imported
2026-08-10 from an external session (`class_run_packet_bundle_v1`), results
verified against the raw JSONL. Runs in `results/class_run_packets/`.

At ~820k cumulative byte targets on the prose corpus, seed 20260810:

| variant | trainable params | val BPB |
|---|---:|---:|
| `packet_vanilla` (64 packets ≈ 160-byte field) | 761,888 | **2.755** |
| `packet_box` (100% compact-support parameters) | 761,888 | 2.9631 |
| byte-level `vanilla_full` (panel above, 128-byte field) | 192,512 | 3.4327 |
| byte-level `box_full` | 192,512 | 3.6047 |

Readings and caveats:

- The within-packet compact tax (0.208 BPB) is parameter-matched and agrees
  with the byte-level panel's 0.16–0.26 range — third consistent measurement
  of "all-compact weights are cheap."
- The packet-vs-byte gain (0.678 BPB) is NOT parameter-matched (4x params,
  2.15x compute per byte target, 160- vs 128-byte receptive field — all
  disclosed in the bundle summary). Treat as an existence proof that class-run
  packet embeddings train well, not as a settled efficiency claim; the
  param/compute-matched rerun is the required follow-up.
- Mojibake finding (now in DEBT_JOURNAL): the prose corpus is UTF-8 read
  through the CP1252 classifier, so multibyte characters fragment into
  spurious runs (0xE2 is a top-10 "alphanumeric" participant). Fix the
  encoding story before building further on class-run statistics.

# Corrected optimizer and support-allocation control

Recorded 2026-08-10 22:32 America/Chicago on branch
`carter_intern/agent/compact-geometry-recovered-20260811`.

The archived `box_full` comparison above remains a valid screen of the code that
ran, but it is not a clean estimate of compact storage cost. Two hidden axes
were repaired:

1. constructor RNG consumption meant the nominally paired models did not begin
   at the same effective operator;
2. ordinary AdamW accumulated moments in angle coordinates even though the
   layer emits real coefficients.

`observed_compact_harness.py` now initializes every named effective operator
independently of constructor order, splits training and validation random
streams, and runs AdamW in emitted coefficient space before lifting each
bounded proposal to the nearest sine sheet. `run_support_allocation_panel.py`
adds per-operator collision attribution and names support allocation as its own
axis.

## Equal standardized-volume panel

Configuration: width 64, 3 layers, 4 heads, context 128, batch 16, 400 updates,
seed 20260811, 819,200 byte targets. Initial operators are truncated at
1.5 target standard deviations. Each real/compact pair has 192,512/192,512
bitwise-equal effective coefficients and bitwise-equal initial logits.
Training and validation use independent named streams.

The source fan-in law is `bound = 3/sqrt(fan_in)`. Its normalized product-box
volume is matched exactly by a constant support of
2.7776217387 target standard deviations per coefficient. The canonical draw is
identical across laws. Their materialized initial operators differ by only
1.21e-8 RMS because the two sine lifts round differently; the paired real
controls have identical displayed trajectories and final BPB.

| support allocation | storage | final val BPB | storage tax | proposal collisions |
|---|---|---:|---:|---:|
| fan-in radius 3 | real | 3.3088 | reference | 0 |
| fan-in radius 3 | circles + observed AdamW | 3.3106 | +0.0018 | 0.16498% |
| equal-volume 2.7776 sigma | real | 3.3088 | reference | 0 |
| equal-volume 2.7776 sigma | circles + observed AdamW | 3.3103 | +0.0015 | 0.03761% |

Equal-sigma allocation reduced collision frequency by 4.39x but improved final
validation by only 0.0003 BPB. Collision count is therefore not a sufficient
proxy for damage. The location of support pressure matters.

Under the fan-in law, the MLP contraction maps account for 114,879 of 127,041
collisions and hit on 0.7791% of proposals. Equal-sigma allocation nearly
eliminates those collisions, but moves pressure into the vocabulary head and
MLP expansion maps:

| role | fan-in collision fraction | equal-sigma collision fraction |
|---|---:|---:|
| MLP contraction | 0.77907% | 0.00385% |
| vocabulary head | 0.02760% | 0.21327% |
| MLP expansion | 0.00040% | 0.04612% |

The next support treatment should therefore allocate volume using both observed
coefficient demand and operator sensitivity, not a global radius and not equal
sigma alone. Candidate controls are a dense-pilot quantile profile and a
Lagrange/water-filling allocator with the same total log-volume.

Raw journals and the self-validating summary are in
`results/compact_support/support_allocation_equal_volume_20260811/`.
