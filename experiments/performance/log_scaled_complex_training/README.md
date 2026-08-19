# Matched unit versus log-scaled complex training

Author: Carter Schonwald

## V5 frozen fresh-root confirmation

Commit `19e11f9` froze the calibration-selected treatment before electing any
confirmation roots: depth four, residual gain `0.25`, 512 updates, and three
new paired initialization/batch roots. The runner mechanically excluded every
named calibration root. The primary statistic was the paired final-loss
difference, log-scaled minus unit.

| Replicate | Unit final | Log-scaled final | Log − unit final |
|---:|---:|---:|---:|
| 0 | 3.419350 | 3.433305 | +0.013955 |
| 1 | 3.429995 | 3.432765 | +0.002769 |
| 2 | 3.418983 | 3.434764 | +0.015781 |
| Mean | 3.422776 | 3.433611 | +0.010835 |

The directional result held in all three fresh pairs: the unit arm ended below
the log-scaled arm, while the log-scaled mean remained effectively at the
uniform-predictor loss `ln(31) = 3.4339872`. The unit arm improved from
`3.438583` to `3.422776`; the log-scaled arm improved from `3.437355` to
`3.433611`. This confirms a modest effect, not the calibration magnitude: the
mean paired gap was `0.010835`, versus `0.217891` on the roots that selected the
treatment.

No invalid state occurred. Maximum recorded sigmoid saturation was zero for
the log-scaled arm and `6.51e-6` for the unit arm. Mean log-scaled/unit update
time ratio was `0.998841`, so this eager instrumented panel resolves no timing
difference. The retained log radius again contracted through depth: mean input
log scale moved from `−0.615205` in block zero to `−0.886270` in block
three, ending at `−0.930842` after the final MLP. Late log/unit block-gradient
ratios were `0.4268`, `0.4366`, `0.3857`, and `0.3030`.

The verifier checked every filename SHA3 suffix, source commit, treatment,
result/start digest and identity, exact completion file set, and disjointness
from all calibration named roots. The machine-readable aggregate is
`residual_gain_confirmation_v5/log_scaled_complex_residual_gain_confirmation_summary_v1_20260819T015138NYC_2a605db4efda.json`.

## V4 matched residual-gain calibration

Clean commit `1ad7b32` added one declared axis to the depth-four model: the
same positive scalar multiplies both the attention update and the MLP update
immediately before their residual additions. Gains `1.0`, `0.5`, and `0.25`
were run for 512 updates on the exact three root pairs from the V3 depth-four
panel. Every other model, batch, initialization, work, and instrumentation axis
was held fixed. This is a calibration panel on preserved roots, not independent
confirmation.

| Residual gain | Unit first → final | Log-scaled first → final | Log − unit final | Log/unit time |
|---:|---:|---:|---:|---:|
| 1.00 | 3.440027 → 3.435833 | 4.052123 → 3.433287 | −0.002546 | 1.021259 |
| 0.50 | 3.437797 → 3.428021 | 3.446531 → 3.434561 | +0.006540 | 1.016457 |
| 0.25 | 3.436057 → 3.217800 | 3.435580 → 3.435691 | +0.217891 | 1.018098 |

The gain-0.25 unit arm learned the generated recurrence materially below the
uniform-predictor loss `ln(31) = 3.4339872`; the matched log-scaled arm did not.
Thus the V3 depth-four failure was partly residual calibration, but preserving
the radial coefficient did not benefit from that repair. At gain 0.25, the
log-scaled arm's final mean log norm contracted across the four blocks:

| Block | Input | Post-attention | Post-MLP | Log/unit late-gradient ratio |
|---:|---:|---:|---:|---:|
| 0 | −0.595793 | −0.591337 | −0.700237 | 0.058727 |
| 1 | −0.700237 | −0.688703 | −0.780841 | 0.036410 |
| 2 | −0.780841 | −0.763235 | −0.836748 | 0.042286 |
| 3 | −0.836748 | −0.799663 | −0.855226 | 0.085620 |

All nine cells completed with no invalid states. Neither arm recorded sigmoid
saturation at gain 0.25. These eager native-complex measurements therefore
support a sharper hypothesis for fresh-root confirmation: under stabilized
depth-four residual math, erasing positive radial scale at the unit-sphere
boundary can outperform retaining and propagating it. They do not establish a
language-model result or a general impossibility for log-scaled states.

The verifier found the complete three-root-by-three-gain matrix, checked every
filename SHA3 suffix, matched every result to its start-record digest, checked
the prior-panel start digest, and checked the completion manifest's exact file
set. The machine-readable aggregate is
`residual_gain_v4/log_scaled_complex_residual_gain_panel_summary_v1_20260819T013859NYC_cdc16adc0457.json`.

## V3 prefix-matched depth panel

Clean commit `54d6e547c6b7966ce24e3f72d3c2c72fa03e3dcc` ran three
fresh root pairs at depths one, two, and four for 512 updates per cell. Each
depth uses distinct blocks and one fixed unitary rotation per block. Named
initialization substreams make the embedding, readout, and every shared block
prefix bit-identical across depths. Unit and log-scaled arms at one depth share
the complete initial state and training batches. The vocabulary has 31 classes,
so a uniform predictor has cross-entropy `ln(31) = 3.4339872`.

| Depth | Unit first → final | Log-scaled first → final | Log − unit final | Log/unit time |
|---:|---:|---:|---:|---:|
| 1 | 3.440283 → 3.372768 | 3.440494 → 3.436481 | +0.063713 | 1.027733 |
| 2 | 3.437855 → 3.431115 | 3.456570 → 3.436109 | +0.004993 | 1.010875 |
| 4 | 3.440027 → 3.435833 | 4.052123 → 3.433287 | −0.002546 | 1.006096 |

Only the depth-one unit arm fit the generated recurrence materially in this
512-update screen. Both depth-two arms ended near uniform-predictor loss. At
depth four, the log-scaled arm began badly miscalibrated and reduced loss by
`0.618836`, but only returned to uniform-predictor performance; its tiny final
advantage over unit is not task learning.

The retained radial coordinate nevertheless changed gradient transport. Across
the final 64 updates at depth four, the mean-of-replicate median block-gradient
ratio, log-scaled divided by unit, was `9.43`, `16.50`, `17.13`, and `4.36`
from blocks zero through three. Larger surviving gradients did not produce
lower-than-chance loss. The log-scaled mean log-norm orbit at the final update
was:

| Block | Input | Post-attention | Post-MLP |
|---:|---:|---:|---:|
| 0 | −0.526237 | −0.416118 | −0.573995 |
| 1 | −0.573995 | −0.379386 | −0.527368 |
| 2 | −0.527368 | −0.217279 | −0.278494 |
| 3 | −0.278494 | −0.330103 | −0.473904 |

Every recorded state passed the finite/unit-direction validity predicate. Unit
sigmoid saturation remained zero; the maximum log-scaled saturation fraction
was `0.0062695` at depth four. Timing is sequential eager native-complex
training with instrumentation and optimizer work included, not isolated kernel
throughput.

The self-contained verifier found all nine intended root/depth cells, verified
every result hash and result-to-start-record digest, and recorded one unmatched
start artifact: the healthy replicate-one depth-four cell interrupted by the
orchestrating agent after mistaking buffered output for a stall. Its root pair
was replayed exactly; the interrupted start is preserved but excluded from the
nine completed cells. The machine-readable aggregate is
`depth_v3/log_scaled_complex_depth_panel_summary_v1_20260819T012237NYC_6961c6ee2e79.json`.

## V2 boundary-instrumented fresh-root panel

Commit `15d129f72808843bdbfc067bd567b319d3cd02c0` records log scale and
invalid-state counts at token entry, after the attention residual, and after
the MLP residual. Each of three 512-update executions elected distinct 256-bit
operating-system-CSPRNG roots for parameter initialization and training-batch
generation. Within an execution, both arms used the same initialization and
the same batches.

| Quantity | Unit | Log-scaled |
|---|---:|---:|
| Mean final loss | 3.3634630 | 3.4359700 |
| Mean update time relative to unit | 1.0000000 | 1.0468531 |
| Maximum invalid-state count | 0 | 0 |
| Maximum recorded sigmoid saturation fraction | 0 | 0 |

The log-scaled arm's final mean log norm, averaged across executions, was
`-0.6181105` at token entry, `-0.4173199` after the attention residual, and
`-0.6426448` after the MLP residual. The retained radial coordinate therefore
did not shrink monotonically through the block: attention increased it and the
MLP path subsequently contracted it below its entry value. This is a more
specific negative screen than the v1 result. All three executions still gave
the unit arm lower final loss, by `0.0725070` on average, while the log-scaled
arithmetic added `4.6853%` mean update time.

The machine-readable aggregate is
`log_scaled_complex_training_summary_v2_20260819T010311NYC_fb11080e320f.json`.
It verifies the exact SHA3-256 suffix of each raw result, requires one shared
source commit, rejects reused fresh roots, and retains per-execution arm and
boundary statistics. Raw result prefixes are `3f6d0b959ef2`, `8d28e72e786f`,
and `79287d01ccb5`.

## V1 initial screen

The causal implementation is clean commit
`3579d8badc841d6cf7e5ca31e30518487063c4c9` on branch
`experiment/log-scaled-complex-sigmoid`. It trains one native-complex causal
sigmoid-attention block on a generated modular recurrence task. Both arms use
identical initial parameters, input batches, complex operators, optimizer, and
work. The unit arm discards scale at entry and after each residual; the
log-scaled arm retains a unit direction plus log norm and uses max-factored
addition and stable sigmoid evaluation.

Three corrected 512-update RTX 3060 runs used historical integer seeds
`20260819`, `20260820`, and `20260821`. Unit final losses were `3.3918171`,
`3.3629568`, and `3.3980217`;
log-scaled final losses were `3.4352372`, `3.4329653`, and `3.4343958`.
Corresponding log-scaled/unit mean-update-time ratios were `1.04633`, `1.05117`,
and `1.05522`. Final mean log norms in the log-scaled arm were `-0.75779`,
`-0.69083`, and `-0.59036`. No allowed attention weight or MLP gate crossed
the recorded `<1e-4` or `>1-1e-4` saturation thresholds.

This establishes a small negative screen, not a language-model conclusion. In
all three roots the unit arm began fitting more strongly while the log-scaled
arm's retained coefficient drifted negative. The treatment is one block, one
generated task, 512 updates, and sequential arm timing. A later experiment may
test radial regularization, a learned scale gauge, more layers, or real corpus
training without rewriting this observation.

The earlier 64-update result `22491c914a7b` is preserved. Its loss, gradient,
log-scale, and timing fields are valid, but its attention-low fraction included
causally masked zeros. Commit `3579d8b` corrected that denominator before the
three 512-update runs. Every JSON filename's twelve-hex suffix was independently
verified against SHA3-256 of its exact bytes.
