# Typed six-of-64 third exploratory recovery result

Author: Carter Schonwald

## Evidence identity

The third exploratory comparison ran from clean pushed commit
`6c0bc0c` on 2026-08-14 at 21:58 NYC. Before constructing data or models, it
wrote a start record containing eleven pairwise-distinct 256-bit roots elected
with Python's OS-backed `secrets.token_hex(32)`.

- Result SHA3-256:
  `15aa5dba1b0ff22c1982a6c64deb0ced2f39f8be871fbecf7829e96f0a590301`
- Checkpoint SHA3-256:
  `dca3a4468b06fb98dfc13871f10b2cf0f2312054177dd7aeefe4ab0297c8e2a7`
- Source-union-output bundle SHA3-256:
  `a39a5257a2dd7004fbf4d4432ff65d968e09633e82a9fc3d5bfcd4e46c8de96e`

The committed verifier passed ZIP integrity, all six source hashes, all nine
bundle members, result/checkpoint content addresses, restricted checkpoint
loading, root validity and uniqueness, and exact start/result identity.

## Configuration and measurements

This run used the second calibration's 32 noisy depth-one-through-eight
training endpoints, `1e-3` target noise, 32 clean validation endpoints, four
proposal examples, twelve sparse events, 300 continuous steps, learning rate
`0.02`, and radial group shrinkage `lambda=0.01`. The experimental cooldown
heuristic made a rejected family ineligible for five subsequent proposal
events.

| Arm | Mutable real scalars | Support F1 | Exact | Illegal | Validation MSE | Depth-64 normalized MSE | Depth-128 normalized MSE | Wall seconds |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| dense typed | 128 | 0.5000 | no | 0 | `1.5624e-7` | `2.4522e-4` | `5.9652e-4` | 1.934 |
| group shrinkage | 128 | 1.0000 | yes | 0 | `1.3376e-7` | `2.4224e-4` | `7.6829e-4` | 1.813 |
| typed atom controller | 12 | 0.5000 | no | 0 | `2.6626e-4` | `2.9345e-1` | `6.1939e-1` | 1.212 |
| random birth/death | 12 | 0.5000 | no | 0 | `3.2233e-4` | `3.2788e-1` | `4.8560e-1` | 0.842 |
| scalar CML | 12 | 0.2222 | no | 1 | `4.6807e-4` | `4.9767e-1` | `7.3152e-1` | 21.557 |
| matched recurrent MLP | 128 | n/a | n/a | n/a | `1.5577e-2` | `6.3770e7` | `1.4981e19` | 0.477 |

The typed arm began at `(12,24,36,47,51,59)`, with none of the six teacher
equivalence classes, and ended at `(12,16,36,40,49,63)`, with three. It
accepted four swaps: correct atoms or aliases 40, 16, and 49, plus incorrect
family-five atom 63. The latter reduced short-depth validation loss and was
therefore lawfully admitted under the declared acceptance criterion. Equal-
initial-support random birth/death also ended at three classes.

The group-shrinkage largest-norm report ranked the teacher class first in all
six families for the second consecutive fresh-root execution at `lambda=0.01`.
Restricted checkpoint inspection shows 49 of 64 blocks remained physically
nonzero, so this is dominant-class identification, not six-block recovery.
Dense Adam ranked three teacher classes first. The group treatment fit the
endpoint task well but did not produce the intended sparse program.

## Cooldown observation and retraction

The cooldown executed mechanically. Typed family indices were
`(3,0,1,4,5,5,2,0,1,3,4,5)`. After family five's rejected event 5, events 6
through 10 visited families 2, 0, 1, 3, and 4 before family five became eligible
again at event 11. Every rejection recorded its exact cooldown expiry.

Family two proposed atom 33 against live atom 36 at event 6; probation rejected
it, and its cooldown expired after the twelve-event budget. This run used fresh
roots rather than replaying either earlier motivating instance. It therefore does
not identify any effect of the cooldown relative to the prior controller. The
cross-run change from five recovered classes to three is seed-confounded and
must not be described as a regression caused by scheduling.

After in-chat design review, Carter rejected the five-event cooldown as
unprincipled scheduling choreography. Five came only from the number of other
slots; it was not learned evidence, a causal intervention, or a stated model
law. Worse, the motivating instance roots were not replayed before the fresh-
root run. The corrective change removes the cooldown from the live controller
and records paired replay of every motivating instance as a prerequisite for
future mechanism claims. Preserve this source-bundled run as the observation
for this one instance, not as an A/B test.

## Resource-accounting correction

The artifact's `selector_probes=110` is internally consistent but its label is
too coarse: it counts dormant candidate atoms scored. Each candidate score
executes one VJP per proposal example, so this run actually performed 440
per-example birth VJPs. It also performed six identity-deletion interventions
per typed event, 72 full-probe-panel interventions total, which the counter does
not report. Preserve the artifact verbatim. Before confirmation, extend event
and result accounting to report candidate blocks, per-example VJPs, and deletion
interventions separately.

## Decision boundary

The three typed executions used ratio, separated-evidence, and cooldown policies
respectively, so their F1 values are not replications of one controller. The
live separated-evidence policy has one preserved execution. The two
`lambda=0.01` group executions both ranked all teacher classes first, while
retaining 55 and 49 physical nonzero blocks respectively.

After repairing work accounting, the defensible next experiment is a frozen
multi-instance comparison capable of distinguishing selector behavior, task
match, and test match. Do not tune typed selection again unless a separately
declared mechanistic hypothesis predicts a change before its roots are elected.
