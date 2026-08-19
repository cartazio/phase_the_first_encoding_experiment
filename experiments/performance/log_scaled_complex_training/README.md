# Matched unit versus log-scaled complex training

Author: Carter Schonwald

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
