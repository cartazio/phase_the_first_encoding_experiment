# Typed six-of-64 exploratory recovery result

Author: Carter Schonwald

## Evidence identity

The first exploratory comparison ran from clean pushed commit
`81cf88cc5259c7f1c9ac81d1372d587111f32101` on 2026-08-14 at 21:37 NYC.
It elected eleven pairwise-distinct 256-bit roots from Python's OS-backed
`secrets.token_hex(32)` and wrote the start record before constructing the
dictionary, datasets, or models.

- Result SHA3-256:
  `28c21e2a90f6d5ed8fe9a68750455cdb6b1450786eb33d5fdba56a876072c7c5`
- Checkpoint SHA3-256:
  `503f742c006ce5fc1ebacf2e3193ae4f4f1208bbabcb7b045e7318345aa52163`
- Source-union-output bundle SHA3-256:
  `9dac8d89d81e60495cf82647098f8a0c90c3eff464983bff52adbfe61f5cf25c`

The committed independent verifier at `200e041` passed ZIP integrity, all six
source hashes, all nine bundle members, result/checkpoint content addresses,
restricted checkpoint loading, named-root validity and uniqueness, and exact
start/result agreement for configuration, roots, commit, and source hashes.

## Exploratory configuration

All arms saw the same 32 noisy teacher endpoints at uniformly sampled depths
one through eight. Target noise standard deviation was `1e-3`. Clean validation
used 32 independent endpoints over the same depth range. Zero-gate proposal
evidence used four independent probe examples. Fixed-depth 64 and 128 panels
each used 64 independent initial states. Execution was deterministic single-
thread CPU float64 under Torch `2.14.0a0+gitb1b3de0`; the host also exposed an
RTX 3060, but this tiny run did not use CUDA.

Dense, group-shrinkage, and MLP arms received 300 Adam steps. Typed and random
six-block populations received 80 initial, eight 40-step probation events, and
80 final steps: 480 executed optimizer steps including rejected probations.
Scalar CML received 80 initial, eight 20-step collection intervals, and 80 final
steps: 320 optimizer steps. Group shrinkage used `lambda=1e-3`; every arm used
learning rate `0.02`.

## Measurements

| Arm | Mutable real scalars | Support F1 | Exact | Illegal | Validation MSE | Depth-64 normalized MSE | Depth-128 normalized MSE | Wall seconds |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| dense typed | 128 | 0.5000 | no | 0 | `2.3364e-7` | `2.5305e-4` | `7.7856e-4` | 1.925 |
| group shrinkage | 128 | 0.5000 | no | 0 | `2.3156e-7` | `2.5078e-4` | `7.6738e-4` | 1.809 |
| typed CML | 12 | 0.8333 | no | 0 | `9.5481e-5` | `1.0470e-1` | `2.0090e-1` | 2.017 |
| random birth/death | 12 | 0.3333 | no | 0 | `3.7195e-4` | `4.1539e-1` | `6.9903e-1` | 0.638 |
| scalar CML | 12 | 0.5556 | no | 1 | `3.1602e-4` | `2.9068e-1` | `5.1823e-1` | 18.454 |
| matched recurrent MLP | 128 | n/a | n/a | n/a | `5.7564e-4` | `4.6010e7` | `2.3714e19` | 0.428 |

The typed teacher support was `(0,16,28,40,48,56)`, with one declared rotated-
basis alias for each class. Typed CML began at `(10,16,36,46,52,63)` and ended
at `(1,16,29,41,49,60)`: five of six teacher equivalence classes, zero illegal
atoms, and no redundant aliases. It accepted seven of eight proposed swaps after
463 exact per-example zero-gate probes. Random birth/death began from the same
support and ended at `(2,16,36,40,52,63)`, recovering two classes after two
accepted swaps. Dense and shrinkage top-block reports each recovered three.

Scalar CML ended with twelve coordinate keys spanning five teacher classes, one
redundant selection, and illegal sentinel atom 70. Its recall was `5/6`, but its
precision was `5/12`; equivalence-aware exact recovery correctly failed. None
of its eight admitted births was illegal: the sentinel was present in its random
initial population and survived coordinate-level contribution selection.

The fixed-depth target mean-square was only `1.2691e-12` at depth 64 and
`2.4622e-24` at depth 128. Raw MSE alone would therefore make every contractive
arm look nearly exact. Normalization exposed a meaningful ordering and caught
the generic MLP's learned nonzero fixed point: its maximum absolute depth-64
error remained `0.0171` while the teacher trajectory had essentially vanished.

## Interpretation boundary

This one-seed calibration does not pass the base gate. Typed CML recovered five
of six classes, not exact support, and the gate requires median F1 at least 0.95
plus exact recovery in at least eight of ten moderate-noise seeds. Sample
efficiency was not measured. The result supports only a narrower proposition:
at equal twelve-scalar live allocation and shared initialization/support, the
typed evidence-guided controller selected substantially better support and
generalized recurrence better than random birth/death and scalar-coordinate CML
in this execution.

The 128-scalar dense and shrinkage arms fit far better and extrapolated with much
lower relative error, so sparse typed selection has not earned an accuracy or
sample-efficiency advantage. Scalar CML was roughly nine times slower than typed
CML because its faithful contribution statistic executes per-example gradient
work; mathematical sparsity did not make that control economically sparse.

## Calibration defects and next intervention

The typed controller records only a proposal ratio. When measured deletion loss
is zero, division by `1e-15` produces scores around `1e13`; ranking still works,
but the number is not interpretable and overweights families whose current atom
is harmless or actively harmful. Record birth RMS and deletion intervention
loss separately, and replace the unscaled ratio with a declared finite ranking
law before the next run.

The chosen group-shrinkage `lambda=1e-3` was behaviorally indistinguishable from
dense Adam at the reported precision. A small exploratory lambda sweep is
needed before freezing that control. The next typed calibration should preserve
the current result, retain shared initial support across typed/random arms, and
test whether more events or a better-scaled birth/retirement ranking recovers
the sixth family without weakening the intervention semantics. Only then freeze
the ten-seed confirmatory follow-up and sample-count sweep.
