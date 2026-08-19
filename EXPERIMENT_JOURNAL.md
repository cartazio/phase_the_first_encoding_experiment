# Experiment Journal

Author: Carter Schonwald

Newest entries go first. Entries record what actually ran and what was
observed; proposals belong in the design journal or positive-ideas journal.
Keep each entry to one to three paragraphs. Longer reports belong in
timestamped, content-addressed files under `notes/`, referenced here by a
stable descriptive link. Run journals, checkpoints, Git objects, and corpus
manifests remain the primary evidence.

## 2026-08-18 22:27 NYC — Native complex wins the actual phase-block calculation

Result `63c4775680ca` ran the same three-layer phase-coupled block stack in four
execution/representation treatments: eager or compiled crossed with native
complex64 or explicit float32 real/imaginary projection lowering. Each update
executed 18 complex projections, Hermitian attention, phase coupling,
radial/phase feed-forward operations, residuals, final normalization/gauge, a
fixed VJP, backward, gradient clipping, and AdamW. Each of three fresh roots
measured 30 updates per treatment, for 360 measured updates total. Both
representations had 486,828 represented real parameters and 1,947,312 parameter
bytes. The declared projection count is 5,690,621,952 real FLOPs per update.

Across roots, eager paired-real and native-complex means were respectively
`0.083550` and `0.114704` TFLOP/s; native/paired averaged `1.37342`. Compiled
means were `0.181771` and `0.218293` TFLOP/s; native/paired averaged `1.20171`.
Forward relative L2 error was `9.237e-8`, input-VJP error `1.028e-7`, parameter-
gradient error `4.341e-7`, post-Adam parameter error `7.844e-7`, and post-Adam
output error `4.612e-7`. Inductor still warned that it does not code-generate
complex operators, but fusion of surrounding work made both compiled treatments
faster. The source/result bundle is `ad7486cff906`.

## 2026-08-18 21:54 NYC — RETRACTED synthetic Cartesian residual diagnostic

This three-root diagnostic did run and its artifacts remain byte-preserved, but
it did not execute the requested model calculation. Its throughput values must
not be cited as representation performance for the phase block. It is retained
below only as the failed experiment that motivated result `63c4775680ca`.

Three fresh-root executions on the RTX 3060 with official Torch
`2.15.0.dev20260818+cu132` measured the same real computation in two storage
forms. Each update applied `y=(x+Wx)/sqrt(2)` to `24*64` normalized tokens with
48 complex lanes, evaluated real/imaginary-coordinate MSE, differentiated the
activation and dense unitary-initialized weight, and updated the weight with
unfused, non-foreach AdamW. The paired arm used four real `linear` contractions;
the native arm used one complex `linear`. Each arm/mode had 20 warmup updates
and 30 interleaved raw timing rounds of 10 updates. Forward maximum error was at
most `1.49e-7`, weight-gradient relative L2 error at most `1.86e-6`, and
post-Adam weight relative L2 error at most `3.89e-8`.

Eager native complex ran at `1,539–1,568` updates/second versus `722–741` for
paired real: native throughput was `2.115–2.132` times paired in all three
executions. Compiled native ran at `1,127–1,142` versus `1,146–1,156` for paired:
native retained `0.979–0.988` of paired throughput, a `1.22–2.13%` deficit.
Inductor explicitly reported that it does not generate complex operators; the
compiled path accelerated the four-real-contraction arm and slowed the native
arm relative to its eager execution. Result hashes are `772f5f01ce75`,
`ecd42146a70d`, and `a90f1ddbe75b`; corresponding source/result bundles are
`3146203b8662`, `8ec3e158f406`, and `93407bb25381`. This kills the claim that
native Cartesian complex itself caused the historical roughly `2.2x` slowdown.
It does not compare a future fused or three-real-GEMM paired lowering. A
post-run generated-wrapper inspection found no graph break: native forward and
backward retained respectively one and two direct complex
`torch.ops.aten.mm.default` calls, whereas paired forward used four real
`extern_kernels.mm` calls and Triton-fused surrounding pointwise work.

## 2026-08-16 — GF257 v2 exact replay proves the evidence vertical slice

One fresh-root GF257 v2 execution and one explicitly linked same-input replay
ran on dirty HEAD `28725251c654` only after the local patched-Torch byte gate
passed. Their distinct execution IDs begin `0f181bb8d231` and `f767277cad90`;
result hashes begin `55f8cdaab6ab` and `d22f5dae8f7f`. Each result captures the
exact Git status, 25-file source closure, Python/platform identity, 45 installed
distribution records, runtime policy, and path-independent Torch admission
`ba4c9511eccb`. Both 27-member bundles pass individual-source hashes, bounded
ZIP validation, start/result identity, and exact regeneration in a temporary
tree populated from the bundle rather than today's GF257 imports.

The linked replay identifies the complete original result digest and matches
its canonical scientific identity exactly (`29c6ab501cb0`); wall timings and
execution identity are deliberately excluded. In both runs the analytic,
shared-inferred, and transported-shared arms pass every exact check. Prefix and
balanced stagewise controls first diverge at held-out stage four: at length 32
they mismatch 254 and 256 values respectively, while the reusable arms mismatch
zero. This reproduces the existing narrow factorization result; it is an
instrument/reproducibility witness, not a new CUDA or optimization claim.

## 2026-08-15 — Fourier v2 recovers one reusable butterfly at arithmetic floor

From clean pushed commit `c4e1c55`, three paired replays of the v1 root sets and
three fresh-root v2 executions all passed independent verification of their
ten-member bundles, seven source snapshots, selected and final restricted
checkpoint states, regenerated training objectives, complete selected/final
evaluations, and start/result root identity. Selected shared cores reached
length-256 external-DFT relative error `1.47e-7` to `1.72e-7`. Prefix and
balanced untied banks stayed near `1e-7` through trained stage three, then
jumped to `0.929` to `1.003` exactly when stage four first applied an untouched
random core. The paired replay jumps were exactly `1.00850`, `0.94224`, and
`0.96271`, matching their v1 roots.

Complex128 direct and factored definitions agree to `4.17e-14` to `4.22e-14`;
the complex64 factorization differs from that reference by `1.90e-7` to
`1.94e-7`. The tiny selected coefficient deviations reduce length-256 error by
`10.5%` to `23.5%` versus the exact complex64 core on these six panels, while
being worse at length two; this is implementation-rounding calibration, not a
new mathematical butterfly. Paired final-state comparison shows the corrected
training target explains most v1-to-v2 improvement. Selection still prevents
large independent Adam tail excursions: fresh final length-256 errors ranged
from `8.24e-7` to `1.64e-4`, versus selected `1.47e-7` to `1.72e-7`. Result
hashes begin `ee9430caef72`, `a01875274e6e`, `e83dcdda97da`, `1ce5a09b708f`,
`3d9d51c9b751`, and `a7715834d09f`.

## 2026-08-15 — Three Fourier runs expose endpoint drift and phase accumulation

Three fresh-root item-3b executions from pushed commit `60e6f74` passed
checkpoint semantic recomputation and bundle/source verification. Every shared
core composed through four held-out stages, while both untied banks were
accurate through trained stage three and jumped to order-one relative error at
the first untouched random core, stage four. At length 256 the shared forward
errors were `1.4953e-4`, `5.7544e-3`, and `1.1940e-6`; the corresponding final
coefficient errors were `1.9056e-5`, `7.6651e-4`, and `4.2577e-7`.

All shared arms had already reached training losses between `4.53e-13` and
`4.84e-13`. Runs one and two then wandered under fixed-rate Adam and ended
9,401 and 2.10 million times above their minima; run three remained at its
minimum. The residual error was predominantly one repeated scalar phase per
butterfly: its eight-stage prediction matched observed length-256 error to
about `2e-6` relative in run one and `8e-4` relative in run two. Independent
complex128 recomputation also found that the old complex64 dense DFT contributed
about `2.4e-5` relative error at length 256, versus about `1.9e-7` for the
factored complex64 transform. These observations motivate v2 checkpoint
selection and oracle repair; they do not erase the verified v1 artifacts.

## 2026-08-14 — Balanced calculator controls repair the mechanism attribution

The corrected calculator instrument at pushed commit `90b0d69` ran once with
the preserved historical root and three times with fresh, separately logged
training/initialization and evaluation roots. All four shared,
balanced-independent, balanced-cloned, and transported arms solved every local
truth-table cell, all 65,536 width-8 pairs, and all 4,096 sampled width-30
pairs. The prefix-only independent bank solved only 816, 1,656, 1,024, and
1,912 width-8 pairs and zero sampled width-30 pairs. Independent verification
passed each nine-member bundle, six source snapshots, checkpoint restricted
load, content hashes, and start/result identity. Result hashes begin
`8ad2dc6dbaae`, `b809bb7f5cee`, `2e0bdf82311a`, and `c9dfa1e4da96`.

The balanced arm cyclically exposed all 30 physical cells to every logical role
and all eight local input triples, using 480 parameters and 10,080 whole-target
queries per step versus the shared arm's 16 parameters and 336 queries. It
therefore shows that the old collapse came from absent exposure, not that an
untied cell cannot learn the shared local computation. Because width-30 physical positions
were themselves exposed, this is not unseen-position extrapolation. Transport
copied the learned shared cell into untied storage with zero coefficient or
output difference. Post-hoc verifier commit `44b4a03` restricted-loaded each
checkpoint and recomputed every reported evaluation and coefficient-recovery metric;
all four matched. The compact summarizer is committed at `8212e80`.

## 2026-08-14 — Calculator control audit narrows the preserved result

The verified shared-positionwise artifact used 16 shared coefficients and a
480-coefficient positionwise bank. Training widths two through four touched
positionwise cells `(0,1,2,3)` on `(3,3,2,1)` panels per step and touched cells
4–29 zero times. Position zero saw only carry-in zero and solved five of eight
local truth-table rows; positions one through three solved eight of eight. The
shared cell pooled all nine position uses per step and solved eight of eight.

Thus the observed exact long-width shared addition and positionwise collapse
are real, but the old title “recurrence defeats memorization” over-attributes
them. The execution shows pooled/shared exposure yields one reusable full-adder
cell while untouched independent cells remain unusable. It does not isolate
recurrence from exposure or match state budget. Item 3 is reopened for multiple
balanced-exposure and explicit transport/reuse instances.

## 2026-08-14 — Fresh-root cooldown run recovers three of six

From clean pushed commit `6c0bc0c`, the third typed six-of-64 wind tunnel used
twelve events, a five-event post-rejection family cooldown, and group shrinkage
`0.01`. The cooldown executed as coded: after a family-five rejection, all five
other families received an event before family five was retried. Typed recovery
reached three of six classes (`F1=0.5`), equal to random birth/death. It began at
zero correct classes and admitted three correct atoms plus one wrong atom that
improved short-depth validation.

Group shrinkage ranked the teacher class first in all six families for the
second consecutive fresh-root run at `lambda=0.01`, but retained 49 of 64
physical nonzero blocks; dense Adam ranked three classes first. The three typed
executions used different policies and are not treatment replications. This
run used fresh roots rather than replaying the instances that motivated the
cooldown, so it
cannot identify a cooldown effect. Carter rejected the heuristic in review.
Verification passed all artifact, source, root, restricted-load, and
start/result checks. The typed `selector_probes=110` counter counts candidate
atoms, not its 440 per-example birth VJPs, and omits 72 deletion interventions.
Full report:
[third typed six-of-64 exploratory result](notes/typed_six_of_64_exploratory_result_v1_20260814T215807NYC_af83b6607a90.md).

## 2026-08-14 — Group shrinkage ranks all six teacher classes first

From clean pushed commit `ef827eb123cf62908f0ffa6caba6e98272756381`, the
second typed six-of-64 wind tunnel increased population events from eight to
twelve and radial group shrinkage from `0.001` to `0.01`. Group shrinkage's
largest-norm report ranked all six teacher classes first and reached validation
MSE `1.6039e-7`; dense Adam ranked three classes first. Restricted checkpoint
inspection later showed 55 of 64 group blocks remained nonzero, so this was not
physical six-block recovery. The twelve-scalar typed atom
controller again recovered five classes (`F1=0.8333`, zero illegal), random
birth/death recovered three, and scalar selection had five-class recall but
four redundant fragments. This exploratory seed promotes `0.01` only as the
current group-control calibration, not as a multi-seed result.

Separate signed retirement and birth evidence eliminated the first run's
exploding ratios and reduced typed selector probes from 463 in eight events to
83 in twelve. The controller nevertheless spent its last six events repeatedly
trying to replace correct alias 49 while the wrong family-two atom 32 remained.
Every probation was rejected, including two zero-birth candidates. The typed
arm therefore remains outside the confirmation gate; its next change is family
proposal ordering, not evidence-unit recombination. Artifact verification passed all
hash, source, root, restricted-load, and start/result checks. Full report:
[second typed six-of-64 exploratory result](notes/typed_six_of_64_exploratory_result_v1_20260814T214648NYC_5628185522d6.md).

## 2026-08-14 — Typed CML recovers five of six atoms in first calibration

From clean pushed commit `81cf88cc5259c7f1c9ac81d1372d587111f32101`,
the first moderate-noise typed six-of-64 wind tunnel completed all six arms.
Typed CML recovered five of six equivalence classes (`F1=0.8333`) with twelve
mutable scalars and zero illegal selections. Equal-live-budget random
birth/death recovered two (`F1=0.3333`); scalar CML reached five-class recall
but selected twelve fragments including one illegal sentinel and one redundant
key (`F1=0.5556`). Dense typed and group shrinkage each reported `F1=0.5` with
128 mutable scalars. No arm achieved exact support, so the base gate failed.

Typed CML validation MSE was `9.5481e-5`, versus `3.7195e-4` random and
`3.1602e-4` scalar. Fixed-depth-64 normalized MSE was `0.1047`, `0.4154`, and
`0.2907` respectively; dense/group controls reached about `2.5e-4`. The matched
MLP learned a nonzero fixed point and exploded to `4.6010e7` normalized MSE at
depth 64. Scalar CML cost 18.45 seconds because it measured mean-per-example
gradient energy, versus 2.02 seconds typed and 0.64 seconds random. This is a
one-seed mechanism signal, not sample-efficiency or promotion evidence.

Independent verification passed all eleven roots, start/result identity,
restricted checkpoint loading, source hashes, and nine-member bundle integrity.
Result/checkpoint/bundle SHA3 prefixes are `28c21e2a90f6`, `503f742c006c`, and
`9dac8d89d81e`. Full configuration, measurements, limitations, and the next
calibration repair are in the
[typed six-of-64 exploratory report](notes/typed_six_of_64_exploratory_result_v1_20260814T213700NYC_3c061de22b90.md).

## 2026-08-14 — Shared Fourier recurrence defeats positionwise memorization

From clean pushed commit `7a59aca067b9306840ad65d7a8d174ca03d968ec`,
both FP32 arms trained for 5,000 full-panel Adam steps on whole-addition answers
at widths two through four with latent carries. Both fit every trained pair.
The 16-parameter shared cell then computed all 65,536 width-eight sums and all
4,096 sampled sums at each of widths 9, 16, and 30 exactly. The 480-parameter
positionwise bank scored only 816/65,536, 17/4,096, 1/4,096, and 0/4,096 on
those same evaluations. Its bit-zero cell solved only 5/8 full-adder truth-table
rows because training exposes carry zero there; shared reuse recovered 8/8.

Terminal MSE was `1.7327947432e-7` shared and `2.1879024814e-7` positionwise.
The checkpoint restricted-loaded successfully. Independent SHA3-256 rehashes
matched the content-addressed result, checkpoint, and source-union-output bundle:
`c022b85ecc98f2287223801ab35b77b3d4e94f546c33ebc5b1873149d8c5c00c`,
`a8e127e16e963cb253e8a4252b783ffdeca8c1d7c9862ae60770f4dec7fb3e69`,
and `72e9dbaf5b0b414f3cee9207c3f65ac0fc868583f7aca5a1982b2fffc13322eb`.
Artifacts are under `runs/phase_circuit_calculator/`. Shared recurrence earned
promotion; multiplication, division, and longer procedures remain separate
future experiments rather than conclusions of this addition result.

## 2026-08-10 — FP32 retraction rerun rescues sine-centered; wrapped-linear remains slower

At source commit `704d3b5`, containing the FP32 parameter-retraction fix from
`e55068f`, the two BF16 compact matrix arms reran for 1,000 updates with seed
`1847293651`, physical cap 18, two host slots, four evaluation batches, and
validation every 25 updates. The preserved patched Torch
`2.14.0a0+gitb1b3de0` build passed the Inductor gradient gate. A direct 10,000-
angle BF16 canary changed zero values under the fixed retraction, while the old
expression changed 5,079 with mean absolute noise `0.0040887827`.

| Treatment | Terminal train/IID/OOD BPB | Euclidean IID delta | Wall seconds | Journal SHA3-256 |
|---|---|---:|---:|---|
| `sine_centered` | `3.6518218223 / 3.7558729032 / 3.6607561951` | `+0.0056355275` | `697.4380266` | `cb4e9026a4afd21fbc9b2727ca0189726e870592be256001dc98df9342a09adc` |
| `wrapped_linear` | `4.3731693427 / 4.7926725120 / 4.7368670445` | `+1.0424351363` | `698.4309203` | `dc5167e396a54e519fdede2ebdc9dfffaa7e6a8143d2a4b8c449efd05513d4a3` |

Each journal under `logs/phase_prime_fp16/` contains exactly 1,000 contiguous
measurement events, 36 checkpoints, one completion event, and a present
terminal checkpoint matching the completion SHA3. The fix eliminates the 7.2
BPB noise collapse and fully confirms the near-Euclidean prediction for
`sine_centered`; it does not confirm that stronger prediction for
`wrapped_linear`. Exact command line:

```powershell
$env:VIRTUAL_ENV='C:\tmp\phase_prime_1k_worktree\.venv'; uv run --active --no-sync python launchers/launch_prime_phase_suite.py --treatments sine_centered wrapped_linear
```

## 2026-08-10 — BF16 compact-arm failure diagnosed: retraction noise, not capacity

The identical 7.2 BPB of the BF16 `sine_centered` and `wrapped_linear` arms is
not a property of compact matrices. `CompactPhaseLinear.retract_parameters_`
computed `remainder(theta + pi, tau) - pi` in parameter dtype; in BF16 the
`+pi` shift lands where one ulp is ~0.0125, so every post-step retraction
injects rounding noise with mean net movement 3.9e-3 against a 3.0e-4 Adam
step — 13x noise-to-signal, measured by direct simulation (1.4% of steps
fully erased; fp32 retraction preserves 3.04e-4 faithfully). Both compact
arms trained noise-dominated from identical effective inits while
`euclidean`, which never retracts, trained normally to 3.7502 IID; BF16 loss
telemetry buckets the two crippled curves onto identical printed values.
The retraction now upcasts to float32 (CircularPhaseOffsets already did).
Decisive test: rerun the two compact arms on the GPU box at the fixed
commit — prediction is both land near the euclidean arm, consistent with
the CPU panel's ~0.05-0.2 compact tax.

## 2026-08-10 — Compiled BF16 PrimePhase matrix suite completed

The sequential PrimePhase suite completed 1,000 updates for each of
`euclidean`, `sine_centered`, and `wrapped_linear`, all return code zero. Shared
configuration was BF16 compiled execution, seed `1847293651`, physical cap 18,
two host slots, four evaluation batches, and validation every 25 updates on the
same Math+SciFi corpus, spans, and CP1252 semantic index. The preserved patched
Torch `2.14.0a0+gitb1b3de0` build was used after the mandatory Inductor
reshape-layout reproducer passed. Suite wall time was `3101.114569` seconds.

| Treatment | Terminal train/IID/OOD BPB | Wall seconds | Journal SHA3-256 |
|---|---|---:|---|
| `euclidean` | `3.6292797122 / 3.7502373757 / 3.6318912982` | `1020.4106138` | `2007700388153e9ee06782781d9e208e9b2fba91ca96aaa18fc487a2053953ca` |
| `sine_centered` | `7.2134752044 / 7.2022041494 / 7.1719647336` | `1035.0605151` | `32519f16e02b9859dc46977fb39c62844d678811768de5f7bd23f1299b45b1ad` |
| `wrapped_linear` | `7.2134752044 / 7.2022041494 / 7.1769130016` | `1020.9684203` | `d86582684f7da17f346dd38e78ee090bb0d64db82e693ee36142e16e75027148` |

Each NDJSON journal under `logs/phase_prime_fp16/` contains exactly 1,000
measurement events from step 1 through step 1,000, 36 checkpoint events, one
completion event, and a present terminal checkpoint whose SHA3 matches the
completion record. Exact command line:

```powershell
$env:VIRTUAL_ENV='C:\tmp\phase_prime_1k_worktree\.venv'; uv run --active --no-sync python launchers/launch_prime_phase_suite.py
```

## 2026-08-10 — Matched byte-input micro-Qwen3 control completed

The compiled FP32 byte-input control completed 1,000 updates on the same
Math+SciFi source corpus, split definition, seed `5024853525237355514`, 12-layer
width-352 backbone, batch size 32, sequence length 64, eight evaluation
batches, and 25-update validation interval as the recorded pretrained-input
arm. The run used the preserved patched Torch `2.14.0a0+gitb1b3de0` build at
Git `b1b3de07761d51bdaedde6ecb192761e40712cff`; the mandatory Inductor
reshape-layout reproducer passed before launch. Terminal train/IID/OOD BPB was
`2.2970542077 / 2.1931313897 / 2.1118953312`; wall time was
`201.8424434` seconds.

The primary journal is
`logs/phase_1k_bakeoff/qwen3_nano_byte_math_scifi_l12_w352_i1179_1k_seed5024853525237355514__2026-08-10_12-36-19_NYC.ndjson`,
SHA3-256
`7baca96ee9855144bde1fd124838fec383d36c4d11fc32acce8e00be838379cb`.
It contains 1,000 measurement events from step 1 through step 1,000, 36
checkpoint events, and one completion event. The terminal checkpoint exists at
step 1,000 and records SHA3-256
`4e59663d3e2285dff9fd4355970d024650e0df9e8b8711eed3fd2ebca2d450ce`.

Exact command line:

```powershell
$env:VIRTUAL_ENV='C:\tmp\phase_prime_1k_worktree\.venv'; $env:PYTHONPATH='C:\Users\carte\Documents\carter_code_science\phase_the_first_transformer\src'; uv run --active --no-sync python experiments/language_models/qwen3_inputs/run.py --treatment byte --batch-size 32 --output logs/phase_1k_bakeoff/qwen3_nano_byte_math_scifi_l12_w352_i1179_1k_seed5024853525237355514__2026-08-10_12-36-19_NYC.ndjson --checkpoint-directory runs/phase_1k_bakeoff/checkpoints/qwen3_nano_byte_math_scifi_l12_w352_i1179_1k_seed5024853525237355514__2026-08-10_12-36-19_NYC --byte-corpus C:\Users\carte\Documents\training_data_generated\training_corpora\gitenberg_math_scifi_v1.bin --byte-spans C:\Users\carte\Documents\training_data_generated\training_corpora\gitenberg_math_scifi_semantic_spans_v1_20260807T222100NYC_3680046bce6d.tsv
```

## 2026-08-10 — Head growth decomposes: part codebook underfit, part width, part ceiling

The 1600-step codebook sweep (`results/replication_20260810/long1600_*.jsonl`):
against phase16/multiplier-1.0 at 2.9586 (gap +0.356 vs vanilla 2.6027),
slowing the codebook to 0.3x hurts (3.0703), speeding to 3.0x helps modestly
(2.9289), and widening to 32 angles helps more (2.8744, gap +0.272). Unlike
the backbone's matched-step story, no single optimizer treatment closes the
head's long-horizon growth: after both fixes a residual ~0.25 remains and
still grows with steps — the distance-geometry readout approaching a capacity
ceiling. This is the measured on-ramp for the campaign notes' bigger levers:
multi-harmonic scores, projected circular voter banks, or a hybrid
phase-to-linear decode. The stacking arm landed at 2.8537 (gap +0.2510): the two levers compose,
optimizer-side treatments are exhausted, and the ~0.25 residual is confirmed
as the architecture-tier boundary.

## 2026-08-10 — Live step matching closes the compact tax; horizon exposes a head-side optimizer gap

Phase B/C of the probe batch (`results/replication_20260810/probe_*.jsonl`,
`long1600_*.jsonl`). Dividing the static sqrt(fan)/r compensation by each
tensor's live mean |cos(theta)| cuts the all-compact-weights tax to 0.023 at
400 steps and **0.014 at 1600 steps** (box 2.6171 vs vanilla 2.6027) — the
direct path to standard-architecture performance with every weight on a
compact domain is essentially closed at this scale. Wider learned
constellations keep helping with diminishing returns: 16/24/32 angles give
head taxes 0.213 / 0.174 / 0.160 at 400 steps.

The honest complication: at 1600 steps the phase-head gaps GROW (phase16
learned-codebook 0.216 -> 0.356; the fully compact capstone 0.24 -> 0.52).
The head's codebook angles and readout currently receive no realized-step
treatment — the same Adam step-scale mismatch just eliminated in the
backbone. Next probe: extend matched-step multipliers to the head's angle
parameters before reaching for architecture changes.

## 2026-08-10 — Encoding-matched cells: the toroidal state is nearly free

Two parameter-matched Qwen3-recipe cells consuming the phase arms' identical
fixed sin/cos byte observation: with a learned bias-free input projection
3.0309 eval BPB (95,160 params), with the archived zero-pad-plus-scalar path
3.0465 (94,781), vs 2.9058 for the learned-embedding cell and 3.0673 for
phase_realQK (`results/replication_20260810/microbench_qwen_encoding_matched.jsonl`).
Corrected fully-matched decomposition: the fixed input encoding costs ~0.13
even on a standard backbone; routing/positional computation ~0.22; and given equal
encoding and routing, the compact toroidal residual itself costs only ~0.04.
The earlier 0.161 "state" gap was mostly encoding. The core compact-phase
state is nearly free; the peripherals (frozen codes at input and output, and
the score/clock computation) carry the cost, and each has a demonstrated or specified
fix.

## 2026-08-10 — First parameter-matched Qwen-architecture control

`qwen_micro_matched` (full Qwen architecture at width 48 / intermediate 128, 97,560
parameters — within 1.1% of the 96,519-parameter phase arms) ran against
`phase_original` and `phase_realQK` in one same-seed invocation: 2.9058 vs
3.2902 vs 3.0673 eval BPB at 500 steps
(`results/replication_20260810/microbench_qwen_matched.jsonl`). Parameter
matching cost the Qwen row 0.073 of its previous advantage, so the audit
note's "0.022 near-equality" is corrected to a real matched gap of 0.161 for
phase-residual-with-Qwen-routing, and 0.384 for the fully phase-native stack:
routing/positional-clock ~0.22 plus toroidal-state/value-transport ~0.16.
Every deficit component now has a measured magnitude against the strongest
matched baseline.

## 2026-08-10 — Fully compact phase configuration reaches 3.65 BPB

`box_phase16_matched` — box backbone and box readout with matched-step angle
learning rates, sixteen-angle learned torus codebook, fixed logit scale;
every trainable parameter on compact support by declared-ownership assertion
— reaches 3.6466 best / 3.6773 final validation BPB at 400 steps (181,248
parameters), against vanilla_full 3.4091 / 3.4327 and this morning's
box_phase8 at 5.2075. The combined compact-plus-phase-head price is now
about 0.24 BPB at this scale, the compact backbone adds only ~0.03 under the
phase head (the taxes compose additively), and the trajectory is still
descending at step 400. Remaining levers, in expected order: wider learned
constellations (24/32 angles), cos-bar-compensated step matching, longer
horizon, then the routing/positional-clock fix on the prime backbone.

## 2026-08-10 — Head tax decomposed: the fixed codebook was the bottleneck

Five target-matched 400-step probe arms on the prose corpus (seed 20260810,
CPU, `results/replication_20260810/probe_*.jsonl`) decompose the measured
deficits. Direct path: `box_full_matched_step` — angle learning rates scaled
sqrt(fan_in)/r (embeddings 1/r) to equalize realized weight steps — cuts the
all-compact-weights tax from 0.172 to 0.049 BPB at identical parameters, and
the growing-gap pathology disappears: most of the compact tax was Adam
step-scale mismatch, not capacity.

Symmetry path: against `vanilla_phase8`'s +1.716 head tax, a learned scale
alone recovers ~0.06; promoting the byte arrangements to circle-valued
parameters recovers ~1.28 (to +0.436); sixteen learned codebook angles reach
+0.216 (3.6483 final). The fixed centered-orthogonal bit-corner constellation
— not the projective-distance mechanism — was the dominant cost: the model
wants to learn its own byte constellation on the torus. `box_phase8` confirms
the compact-weight and head taxes compose roughly additively (~+0.06 over
vanilla_phase8). Next: `box_phase16_matched`, the fully compact configuration
with both fixes.

## 2026-08-10 — Class-run packet panel imported and verified

A second external-session bundle tokenizes the prose corpus as maximal
same-kind class runs (capacity-split at k=8) with a causal per-packet byte
microdecoder; segmentation is a deterministic transducer, so byte BPB stays
exactly comparable. At ~820k cumulative byte targets: packet_vanilla 2.755
val BPB and packet_box (100% compact parameters) 2.9631, against 3.4327 /
3.6047 for the byte-level panel — but the packet-vs-byte gain carries a
disclosed 4x parameter and 2.15x compute-per-byte confound, so it is an
existence proof, not an efficiency claim. The within-packet compact tax
(0.208, parameter-matched) is the third consistent measurement of cheap
compact support. The bundle's run census also surfaced the CP1252-vs-UTF-8
mojibake defect, journaled in DEBT_JOURNAL with its discharge condition.
Details and replication: `experiments/compact_support/README.md`.

## 2026-08-10 — Compact-support cost panel imported and verified

A target-matched 400-step CPU byte-LM panel on the prose corpus (width 64,
3 layers, seed 20260810; produced in an external session, results verified
against the raw JSONL at import) priced the two open mechanisms. All-compact
box weights (every parameter an angle, exactly parameter-matched at 192,512)
cost 0.163 BPB best-vs-best against the vanilla control; all-compact Stiefel
frames cost 0.256; the eight-angle projective-ray head on a vanilla backbone
cost 1.740. Harness, module, caveats (single seed; the box gap grows with
steps; the box+phase8 arm is missing), and one-command replication live in
`experiments/compact_support/README.md`, results in `results/compact_support/`.

Together with the parameter-matched attention audit below, the short-horizon
deficit stack is ordered: projective-8 head (~1.7) >> routing/position computation
(~0.22) > compact-support weights (~0.16).

## 2026-08-10 — Attention audit imported with corrected provenance

The 2026-08-09 attention audit landed under `notes/prime_attention_audit_20260809.md`
with its ablation lab, byte microbench, deterministic 23M-parameter init audit,
and results (`results/attention_apeshit/`). The parameter-matched phase-arm
panel (96,519 params, 500 steps, prose corpus) verifies exactly: phase score
with the broadcast clock 3.290 BPB, geometric clock bank 3.188, real RMS Q/K
with RoPE 3.067 — routing and the positional clock computation dominate the phase-arm
gap, while the toroidal residual, coherent value transport, and byte-bit input
are exonerated. The Qwen rows are NOT parameter-matched (+26%/+43%) and three
figures in the note have no backing artifact; the import annotations section
lists them. The harness's order-dependent per-variant seed-selection procedure was replaced at
landing with a same seed for every variant, and records now carry seed,
learning rate, corpus SHA3, Torch version, and Git commit.

The 2026-08-08 pretrained-input micro-Qwen3 entry below remains a singleton:
its byte-embedding control arm has still never run, so 1.9414 IID is a datum,
not a comparison. The cheapest completion is one 300-second run of the BYTE
treatment with `--batch-size 32` pinned to defeat the 256-default asymmetry.

## 2026-08-09 06:08:26 NYC — Circle-input/historical-decoder run completed

The 10K repeated-root-257-input/historical-projective-output treatment
completed successfully from loaded commit `621091b`, with return code zero,
10,000 measurements, 401 validations, zero parse errors, empty stderr, and a
restricted-loadable terminal checkpoint. Terminal train/IID/OOD BPB was
`2.7280803028 / 3.1513639076 / 3.0129022096`; gradient norm was finite at
`3.0498480797`, steady throughput was about 16,243 target bytes/second, and
the run consumed 105,370,000 target bytes or 1.235308 effective passes.

At equal step 750, circle input reported IID BPB `7.01531`, versus `3.80589`
for the matched Euclidean float32 binary-input treatment with the same
historical projective decoder. The circle model eventually becomes coherent,
but only after far more updates; its terminal 10K value is not an equal-compute
win over the 1K binary control. Exact trajectory, hashes, and interpretation
boundary are in [the terminal record](notes/root257_repeated_input_historical_projective_terminal_v1_20260809T060826NYC_2c4d9335ddea.md),
SHA3-256
`2c4d9335ddeabb8d1f5c4c8516f7f383f4e0ad7124380c3246dc29eb9f61c447`.

## 2026-08-09 01:06:24 NYC — Circle-input/historical-decoder 10K run is live

The admitted repeated-root-257-input/historical-projective-output treatment is
running from immutable source commit `621091b9cc1f09628ec317f054c9139dc770eb0a`.
Its compiled FP32 one-step preflight returned zero, produced finite metrics,
and restricted-loaded checkpoint SHA3-256
`c4060e6622820d31f5524c302f148b1a9870fb18b3667ce1c64d6c0c6998a790`.
The board key is
`primephase_root257_singleton_repeated_input_historical_xavier_learned_projective_bit_output_float32_compiled_10k_seed1847293651__2026-08-09_00-58-18_NYC`;
the dashboard is `http://127.0.0.1:6015/`.

The full worker is healthy through step 116 with zero journal parse errors and
empty worker stderr. Validation improved from IID/OOD BPB
`10.2933504995 / 10.3861790162` at the one-step preflight to
`9.4057289902 / 9.4567130667` at full-run step 100; train BPB was
`9.6087161071`. The step-116 train sample was `9.2329230081`, gradient norm was
finite at `27.1276435852` before clipping, and steady throughput was about
15,606 target bytes/second. This is an early trajectory, not a terminal result.

## 2026-08-09 00:56:19 NYC — Historical projective control passes CUDA admission

The repeated-root-257-input/historical-projective-output cell passed its
decoder-only and full 11-block CUDA eager/compiled gates across all five
physical chunks. Decoder-only weighted loss was `6.8959644015` eager versus
`6.8959642852` compiled, with gradient cosine `1.0` and relative L2
`2.9456e-8`. Full-model weighted loss was `7.0444683680` eager versus
`7.0444687518` compiled; gradient cosine was `0.9999490380`, relative L2
`0.0101115881`, and the matched post-step parameter relative L2 was
`0.0007373206`.

The full compiled gradient is strongly aligned but not bitwise equivalent;
the exact discrepancy is preserved rather than normalized away. The treatment
is admitted only to the launcher's independent compiled one-step preflight,
which must still verify finite metrics, treatment metadata, and restricted
checkpoint loading before starting 10K. Exact treatment identity and parity
metrics are in [the admission record](notes/root257_repeated_input_historical_projective_admission_v1_20260809T005619NYC_899f9cd982e8.md),
SHA3-256
`899f9cd982e8943569e3c41a518d7d4fb6ebd053d757d5537ce811bb1141c770`.

## 2026-08-09 00:42:02 NYC — Positive-mass circular run terminated at step 4,893

Carter stopped the admitted positive-mass circular-output treatment after it
remained decisively worse than the established joint categorical Phase
decoder. Its last measurement was step 4,893 with train BPB `5.9888837459`;
the last validation at step 4,875 reported train/IID/OOD BPB
`6.0088963351 / 6.0015866487 / 5.9961504239`. Gradient norms remained finite.
Concentration reached `4.2620453835` and coherence had fallen to
`0.9395667911`, showing slow voter separation without competitive quality.

The supervisor recorded board state `failed` with forced-termination code
`4294967295`; the dashboard reports `interrupted`, last step 4,893, and zero
parse errors. All 4,893 measurements are unique and contiguous, all 196
expected validations are present, and there is no fabricated completion
record. Full integrity evidence and hashes are in
[the partial terminal record](notes/root257_positive_mass_partial_terminal_v1_20260809T004202NYC_04111ac02868.md),
SHA3-256
`04111ac02868e009b8e02d43d8d954ac4b178143eb0f9a75f5f037790b1a777d`.

## 2026-08-08 23:41:20 NYC — Positive mass converges to summed cosine at step 1,250

At the same-seed step-1,250 validation, positive mass reported train/IID/OOD
BPB `6.8018959554 / 6.7961353546 / 6.7945697294`; summed cosine reported
`6.7943328464 / 6.7961326952 / 6.7907444409`. Their IID difference was only
`+0.0000026594` BPB for positive mass, while positive mass remained
`+0.0038252885` worse OOD and `+0.0075631091` worse on the sampled training
batch.

Positive-mass voter coherence was `0.9966992736` versus `0.9935030341` for
summed cosine, with effective concentrations `1.4547920227` and
`1.4444682598` respectively. The dashboard independently indexed the live
journal as active with zero parse errors. This is another trajectory milestone
supporting the exchangeable-chorus account; the admitted positive-mass run is
still active and has not produced a terminal 10K result.

## 2026-08-08 23:37:12 NYC — Positive mass reaches the same 1K regime

At step 1,000, the live positive-mass treatment reported train/IID/OOD BPB
`6.8853990359 / 6.8757734899 / 6.8740074420`. The same-seed direct
summed-cosine treatment reported `6.8639665579 / 6.8622300155 /
6.8586642195` at the same step. Positive mass was therefore worse by
`0.0135434744` IID BPB and `0.0153432225` OOD BPB rather than recovering the
missing categorical capacity.

Their readout states were likewise nearly identical. Positive mass had
concentration `1.3502244949`, coherence `0.9951917529`, entropy
`5.2100343704`, and logit RMS `0.9497504234`; summed cosine had effective
concentration `1.3383882046`, coherence `0.9915678501`, entropy
`5.2107777596`, and logit RMS `0.9461750984`. The positive-mass gradient norm
was finite but elevated at `2.0641391277` before clipping. The run remained
active after this milestone; this is a trajectory result, not a terminal 10K
record.

## 2026-08-08 23:27 NYC — Positive mass follows the summed-cosine trajectory

The live positive-mass cell and the retired summed-cosine cell are nearly
indistinguishable at equal validation steps after their voters align. At step
250, positive-mass IID BPB was `7.099508` versus `7.107399` for summed cosine;
at step 275 they were `7.087288` versus `7.092974`. The same-seed learned
binary-input/projective-output control was already at `4.537560` and `4.484750`
IID respectively. Positive mass therefore has not recovered the missing
categorical capacity in the observed interval.

The positive-mass voter coherence rose from `0.463256` at step one to
`0.987820` at step 275 while shared concentration moved only `1.0 -> 1.086730`.
This supports the exchangeable-chorus hypothesis and matches the exact
aligned-voter limit, but the 10K run remains active and no terminal result is
claimed. Full measurements and source journals are in
[the chorus-collapse analysis](notes/root257_positive_mass_exchangeable_chorus_analysis_v1_20260808T232527NYC_982c4e244bbf.md),
SHA3-256
`982c4e244bbf910960aaa6f0260c6d14fa1f5d0e5ac8eb261c7523967047926c`.

## 2026-08-08 23:21 NYC — Direct category-mass 10K run admitted and live

The repeated-root-257-input/direct-positive-category-mass treatment passed its
compiled FP32 one-update gate and entered the admitted 10,000-update run from
source commit `4fb55a005f08758db6f931915073ad3e7ae2ada1`. Board key:
`primephase_root257_singleton_repeated_input_positive_mass_votes_unit_concentration_float32_compiled_10k_seed1847293651__2026-08-08_23-13-06_NYC`.
The preflight produced train BPB `7.7425646954`, IID `7.7373951989`, OOD
`7.7456242248`, and finite gradient norm `1.9552741051`. Its restricted-loaded
step-one checkpoint hashes to
`888f383a9fc342a77b6d589fb708893a1d4d468abde2218cc32879eb223567aa`.

At step 50, train BPB was `7.2333075558`, IID `7.2295110682`, and OOD
`7.2375357031`; gradient norm was finite at `0.6222425103`. Shared kernel
concentration had moved only `1.0 -> 1.0151575804`, while residual-voter
coherence reached `0.9732447863`, category entropy was `5.3416185379` nats,
and logit RMS was `0.6970753670`. Steady throughput was approximately 14,347
target bytes/second. Dashboard `http://127.0.0.1:6015/` independently indexed
the full journal as active with zero parse errors.

The full journal is
`logs/productofmadnese/<board-key>__admitted_10k.ndjson`. The current branch HEAD
may advance with documentation-only commits, but the loaded trainer and its
start record remain fixed to source commit `4fb55a0`; do not misattribute later
notes to the running model.

## 2026-08-08 23:12 NYC — Positive-mass preflight interrupted before step one

The first positive-category-mass launch at commit `d77b070` was deliberately
stopped while its semantics were clarified. Board key
`primephase_root257_singleton_repeated_input_positive_mass_votes_unit_concentration_float32_compiled_10k_seed1847293651__2026-08-08_23-03-47_NYC`
is durably `failed` with preflight return code `0xFFFFFFFF` and worker return
code `1`. Its journal has one start record and eleven build-activity records;
the last heartbeat was 121.4096625 build seconds, 17 artifacts, and 1,097,786
artifact bytes.

It produced zero optimizer measurements, validations, checkpoints, completion
records, or full-10K process. Therefore it is interrupted compilation evidence,
not a quality result. All artifacts and the board row remain preserved. The
direct normalized-category-mass cell will relaunch under a fresh key; its exact
mathematics and the distinct later `softmax(beta*C)` cell are recorded in
[the category-mass combination clarification](notes/root257_category_mass_combination_clarification_v1_20260808T230933NYC_95b42d00c7be.md),
SHA3-256
`95b42d00c7bed9309e2dd2f06fb41624e4c2eb66f2a8cbe738d5b072b5b7dd27`.

## 2026-08-08 23:00 NYC — Positive-mass decoder pre-admission CUDA parity passed

The direct accumulated-positive-circular-vote implementation passed its
synthetic pre-admission gates on the pinned custom Torch environment with host
threads fixed at one. The executable root-257 smoke proved exact agreement with
a candidate-at-a-time scalar positive-mass oracle, normalized positive
probabilities, finite gradients to every residual voter, and target-attractive/
non-target-repulsive feedback for every voter/candidate affinity. Five restricted
checkpoint, board, and dashboard unit tests also passed.

At physical cap 10, the decoder-only eager and Inductor losses were both
`5.777191162109375`; gradient relative L2 was `7.041942e-8`. With all 11 blocks,
both losses were `5.621910095214844`; gradient cosine was `0.9999995232`, relative
L2 `3.369802e-4`, and maximum absolute difference `4.524481e-7`. These are
random-batch correctness/feasibility measurements, not language-model quality
results. No board row or training process had been launched when this entry was
written. Full admission details and exact scope are in
[the positive circular vote admission](notes/root257_singleton_positive_circular_votes_admission_v1_20260808T230014NYC_52199fced424.md).

## 2026-08-08 22:40 NYC — Direct summed-cosine decoder terminated

Carter stopped the repeated-root-257-input/direct-summed-cosine-output cell at
step 2,918 for decisive underperformance. Its last train BPB was `6.41715`; the
last completed step-2,900 validation was `6.43839` IID and `6.42816` OOD. The
same-seed Euclidean binary-input/learned-projective-output control had already
reached `3.80589` IID at step 750. The active cell learned smoothly, but its
single-resultant decoder remained dramatically worse after nearly four times
that update count.

The board row is durably `failed` with forced-termination return code
`0xFFFFFFFF`, while the dashboard classifies the complete partial journal as
`interrupted` with zero parse errors and last step 2,918. The journal contains
2,918 measurements, 42 checkpoints, and no fabricated completion record. The
last checkpoint is step 2,896 with SHA3-256
`46aeefb60142765bdd92aeca50d2d159ee8fe3cc2a50e8844c30a83b4a553eed`.
Nothing was deleted. The next grid cell keeps repeated root-257 input and
restores the existing learned eight-axis projective decoder.

## 2026-08-08 21:57 NYC — Admitted root-257 singleton run started

The first admitted product-grid treatment is running from commit `67b3a4c` on
`carter/wip/productofmadnese/root257-singleton-summed-circular-logits`. Its
board key ends `2026-08-08_21-56-37_NYC`; the full journal is
`logs/productofmadnese/primephase_root257_singleton_fixed_repeated_input_direct_summed_circular_logits_learned_raw_inverse_residual_scale_float32_compiled_10k_seed1847293651__2026-08-08_21-56-37_NYC__admitted_10k.ndjson`.
The board state changed to `running` at 21:56:59 NYC only after the compiled
one-update gate passed finite metrics, exact axes and hashes, and restricted
checkpoint loading. Dashboard `http://127.0.0.1:6015/` indexes the full run with
zero parse errors.

The first launch at commit `7d0b7c1` completed its numerical gate but stopped
before the admitted run: checkpoint metadata retained four `str`-Enum globals
that JSON displayed as strings but `weights_only=True` correctly rejected. The
failed row ending `2026-08-08_21-45-39_NYC`, its journal, and checkpoint hash
`492ab6503384ca14f989159cc176da2f2e4bb8a663bb0b85b30845b0b52b097e`
remain intact. Commit `67b3a4c` makes one primitive-only config record feed
checkpoint config, resume comparison, and metadata; Ruff, strict Pyright, and
three UV tests passed, including a zero-unsafe-global restricted-load test.

At the 1,000-update comparison point (22:12 NYC), train BPB was `6.86397`, IID
validation `6.86223`, and OOD validation `6.85866`. This covered 10,537,000
target bytes / `0.12353` effective corpus passes. Gradient norm was finite at
`0.89749`; normalized circular coherence was `0.99157`, learned scale was
`0.00513220`, effective concentration was `1.33839`, and steady throughput was
approximately 15,592 target bytes/second. These are a trajectory milestone,
not a terminal treatment result. At equal step 750, the prior Euclidean
binary-input/projective-output control reported `3.80589` IID BPB versus
`6.92894` for the active repeated-root/direct-summed diagonal. The structural
interpretation and primary journal paths are recorded in
[the rank-two readout analysis](notes/root257_direct_readout_rank_two_analysis_v1_20260808T2217NYC_2ecc3248adf0.md).

## 2026-08-08 — Pretrained-input micro-Qwen3 FP32 run completed

The compiled 12-layer, width-352 micro-Qwen3 treatment completed 1,000 updates
on the Math+SciFi corpus in 299.77 seconds wall time. It used the pinned patched
Torch build, Qwen/Qwen3-0.6B-Base tokenizer, frozen selected pretrained input
embedding rows, a learned 1,024-to-352 projection, fresh dense backbone, and
fresh untied decoder. Terminal BPB was 1.8290 train, 1.9414 IID validation, and
1.8039 OOD validation; the terminal gradient norm was finite at 1.1885.

The primary journal is
`logs/phase_1k_bakeoff/qwen3_nano_pretrained_embedding_math_scifi_l12_w352_i1179_1k_seed5024853525237355514__2026-08-08_19-10-49_NYC.ndjson`.
It records 1,000 every-step measurements, validation every 25 steps, independent
logarithmic checkpoints, and compilation activity. Prepared-input manifest
SHA3-256 is
`df34f39c0d1093445174a94ae84e21569ff9682ca0469c96d4c2d1793f2e81b8`;
the dashboard exposes the run at `http://127.0.0.1:6014/` with zero parse errors.

## 2026-08-07 — Terminal full-Gitenberg joint-byte phase run

The eight-layer, width-256 pure-phase residual run completed 200,000 updates on
the 11.45 GB full-Gitenberg snapshot: 1,638,400,000 target bytes, or 0.16885
effective corpus passes. Terminal BPB was 2.599 train, 2.760 IID validation,
and 2.751 held-book validation. The model used the nonfactorized joint
256-arrangement distance readout; this is distinct from the earlier
independent-bit ray readout.

The terminal checkpoint is the migration base for the current branch. Any
continuation that reuses it must preserve the byte token stream unless an
explicit architecture migration says otherwise. Exact run identity, hashes,
checkpoint path, and terminal measurements are recorded in
[`handoffs/CURRENT.md`](handoffs/CURRENT.md).
