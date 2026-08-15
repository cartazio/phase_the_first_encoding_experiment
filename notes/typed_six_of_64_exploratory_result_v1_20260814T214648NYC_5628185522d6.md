# Typed six-of-64 second exploratory recovery result

Author: Carter Schonwald

## Evidence identity

The second exploratory comparison ran from clean pushed commit
`ef827eb123cf62908f0ffa6caba6e98272756381` on 2026-08-14 at 21:46 NYC.
Before constructing data or models, it elected eleven pairwise-distinct
256-bit roots with Python's OS-backed `secrets.token_hex(32)` and wrote the
start record.

- Result SHA3-256:
  `96683649e71790256a6bdf749e55df096c32b16457edd97388d7533071815514`
- Checkpoint SHA3-256:
  `e9cb6cbc136e1b7f8f53cae2e1e3ba05eb10455306b1220d8a36a7e093fbdcad`
- Source-union-output bundle SHA3-256:
  `e8fc278e2001684b7241159c853eb17a0615da552b72954fdb3f2c54e8a99c05`

The committed verifier passed ZIP integrity, all six source hashes, all nine
bundle members, result/checkpoint content addresses, restricted checkpoint
loading, root validity and uniqueness, and exact start/result identity.

## Exploratory configuration

This preserved the first run's common 32 noisy training endpoints at depths
one through eight, `1e-3` target noise, 32 clean validation endpoints, four
proposal probes, and 64 examples at each of depths 64 and 128. Learning rate
remained `0.02`. Dense, group-shrinkage, and MLP arms each received 300 Adam
steps. The sparse typed and random arms received 80 initial steps, twelve
40-step proposal probations, and 80 final steps. Scalar CML received twelve
20-step collection intervals between its 80 initial and 80 final steps.

The two declared calibration changes were twelve population events instead of
eight and radial group shrinkage `lambda=0.01` instead of `0.001`. Execution
was deterministic single-thread CPU float64 under Torch
`2.14.0a0+gitb1b3de0`.

## Measurements

| Arm | Mutable real scalars | Support F1 | Exact | Illegal | Validation MSE | Depth-64 normalized MSE | Depth-128 normalized MSE | Wall seconds |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| dense typed | 128 | 0.5000 | no | 0 | `1.9618e-6` | `1.9913e-3` | `2.4062e-3` | 1.937 |
| group shrinkage | 128 | 1.0000 | yes | 0 | `1.6039e-7` | `1.7580e-4` | `2.2835e-4` | 1.810 |
| typed atom controller | 12 | 0.8333 | no | 0 | `1.0362e-4` | `1.4484e-1` | `3.9628e-1` | 1.135 |
| random birth/death | 12 | 0.5000 | no | 0 | `2.8806e-4` | `3.0105e-1` | `4.7864e-1` | 0.842 |
| scalar CML | 12 | 0.5556 | no | 0 | `1.1952e-4` | `1.8233e-1` | `2.9000e-1` | 20.773 |
| matched recurrent MLP | 128 | n/a | n/a | n/a | `5.0826e-4` | `2.1731e7` | `4.7230e18` | 0.426 |

The teacher support was `(0,16,28,40,48,56)`. The typed atom controller began
at `(11,16,32,42,55,57)` and ended at `(1,16,32,41,49,57)`, retaining five
teacher equivalence classes with zero illegal or redundant selections. It
accepted four of twelve swaps, executed 640 optimizer steps, and charged 83
selector probes. Random birth/death accepted one swap and recovered three
classes. Scalar selection recovered five classes but used twelve fragments,
including four redundant coordinates; its precision was `5/12`.

The `lambda=0.01` radial group-shrinkage control recovered all six teacher
equivalence classes and had the lowest validation and fixed-depth normalized
errors. This is one exploratory seed, not a multi-seed claim, but it makes group
shrinkage the strongest current arm and fixes `0.01` as its current calibrated
setting.

## Controller diagnosis

Separating signed deletion loss from birth evidence repaired the first run's
zero-denominator score explosion. Every recorded quantity was finite, and the
hierarchical scan reduced typed proposal probes from 463 in eight events to 83
in twelve events.

The remaining failure is scheduling. After event five, support already
contained the correct family-four alias atom 49 while family two still held
incorrect atom 32. Events six through eleven nevertheless retired atom 49 on
every proposal. Candidates 54, 55, 53, 48, 52, and 51 were all rejected; the
last two had zero birth score. The policy kept choosing the lowest signed
deletion-delta family, and rejected probation did not make another family
eligible soon enough. It therefore exhausted a correct family instead of
revisiting the missing family.

This run does not support promotion of the typed controller. It does show that
retirement and birth evidence are now separately interpretable and that the
next intervention should change family scheduling, not their units. Give a
family whose proposal was rejected a declared cooldown so another family can
receive the next event; retain exact whole-atom intervention, zero-gate birth
evidence, protected probation, validation admission, and explicit probe costs.
Do not start confirmatory seeds until that scheduling law passes another clean
exploratory calibration.
