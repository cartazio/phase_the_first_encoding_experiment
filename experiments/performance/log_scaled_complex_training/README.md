# Matched unit versus log-scaled complex training

Author: Carter Schonwald

The causal implementation is clean commit
`3579d8badc841d6cf7e5ca31e30518487063c4c9` on branch
`experiment/log-scaled-complex-sigmoid`. It trains one native-complex causal
sigmoid-attention block on a generated modular recurrence task. Both arms use
identical initial parameters, input batches, complex operators, optimizer, and
work. The unit arm discards scale at entry and after each residual; the
log-scaled arm retains a unit direction plus log norm and uses max-factored
addition and stable sigmoid evaluation.

Three corrected 512-update RTX 3060 runs used roots `20260819`, `20260820`, and
`20260821`. Unit final losses were `3.3918171`, `3.3629568`, and `3.3980217`;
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
