# Direct First-Harmonic Root-257 Readout Has a Two-Coordinate Error Channel

Author: Carter Schonwald

Created: 2026-08-08 22:17 America/New_York

Status: exact structural diagnosis plus mid-run evidence. The active 10,000-
update treatment is not yet a terminal result.

## Entity boundary

This note distinguishes three separable objects:

1. the fixed root-257 singleton **input** code, repeated across 260 residual
   lanes;
2. the active direct summed first-harmonic **output** head;
3. the previous learned eight-axis projective/binary **output** head.

The active treatment changes both input and output relative to the previous
baseline. Its performance therefore cannot by itself identify the root-257
input code as good or bad. The output head has an independent exact bottleneck.

## Exact forward factorization

For final residual phases `phi_j`, candidate byte angles `theta_x`, and positive
scale `kappa`, the active head computes

```text
A = sum_j cos(phi_j)
B = sum_j sin(phi_j)
logit_x = kappa * (A cos(theta_x) + B sin(theta_x))
        = kappa * R cos(theta_x - psi)
```

where `R = sqrt(A^2+B^2)` and `psi = atan2(B,A)`. Therefore every 256-class
logit vector lies in the two-dimensional first-Fourier-harmonic span of
`cos(theta_x)` and `sin(theta_x)`. The 263 direct voters do not create 263
independent class readouts; their logits collapse exactly to one center angle
and one concentration.

## Exact backward factorization

For cross-entropy residuals `q_x = p_x - 1[x=y]`, define

```text
g_A = kappa * sum_x q_x cos(theta_x)
g_B = kappa * sum_x q_x sin(theta_x)
```

Then every residual lane receives

```text
dL/dphi_j = -g_A sin(phi_j) + g_B cos(phi_j).
```

Thus the full 256-way target error is projected onto the same two aggregate
coordinates before it reaches the residual lanes. Each lane gets only a local
rotation of that shared two-coordinate signal. As lane phases cohere, their
feedback becomes nearly identical. This is a representational and gradient-
channel restriction, not a floating-point failure.

The previous `PrimePhaseOutputHead` instead learns a dense projection from all
`sin/cos` residual observations (`526 -> 8` phase coordinates) and scores joint
distance to the eight-axis centered-orthogonal byte code. It supplies eight
learned class-separating directions and can break residual-lane symmetry before
the categorical loss.

## Equal-step evidence

The same seed, Math+SciFi data, FP32 compiled execution, and approximately equal
23.28-million-parameter backbone give the following step-750 measurements:

| Treatment | Train BPB | IID BPB | OOD BPB |
| --- | ---: | ---: | ---: |
| binary input + learned eight-axis projective output, Euclidean | 3.68359 | 3.80589 | 3.71117 |
| repeated root-257 input + direct summed circular output, Euclidean | 6.93829 | 6.92894 | 6.93297 |

The active cell is worse by `3.12305` IID BPB at equal update count. At its
1,000-update milestone it reported train/IID/OOD BPB
`6.86397 / 6.86223 / 6.85866`, while normalized voter coherence was already
`0.99157` and the resultant magnitude was `260.782 / 263`. The model rapidly
learned to align voters, but alignment did not restore the missing categorical
degrees of freedom.

Primary journals:

```text
binary/projective comparator:
logs/phase_prime_fp16/primephase_euclidean_float32_compiled_every_step_logs_val25_1k_seed1847293651__2026-08-08_16-17-25_NYC.ndjson

active root-257/direct-circular treatment:
logs/productofmadnese/primephase_root257_singleton_fixed_repeated_input_direct_summed_circular_logits_learned_raw_inverse_residual_scale_float32_compiled_10k_seed1847293651__2026-08-08_21-56-37_NYC__admitted_10k.ndjson
```

## Scope boundary: double-nested amplification is outside this grid

Carter's later phrase "double-nested" or "double-parallel amplification" is not
an alias for any cell in the currently stamped product grid. In particular, it
must not be silently identified with accumulated positive votes (`O2`), a
projected circular voter bank (`O3/P3`), multiple output Fourier harmonics, or
the active repeated-input/direct-output diagonal. Its mechanism remains a
separate later architectural design, outside the present grid. Walking the
current grid does not require resolving or admitting that later design.

## Causal follow-ups

The clean input-encoding isolation cell keeps the repeated fixed root-257 input
and restores the existing learned eight-axis projective output. It requires its
own descriptive treatment branch and admission.

Circular-output follow-ups must add independently named output capacity rather
than calling more identical first-harmonic echoes independent. Candidate axes
include learned projections into multiple circular readout coordinates,
multiple Fourier harmonics, and per-lane or grouped class-logit maps. Those are
new treatments; they do not retroactively change the interpretation of the
active direct-sum cell.

These follow-ups are ordinary cells or extensions of the stamped grid. They are
not the out-of-grid double-nested architecture.
