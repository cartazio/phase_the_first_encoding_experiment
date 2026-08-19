# Matched unit versus log-scaled complex training

Author: Carter Schonwald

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
