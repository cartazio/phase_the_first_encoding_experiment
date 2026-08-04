# Phase-addressed rational memory: implementation and evidence

## The idea

Use a narrow complex address to bind a wide value into a small bank of recurrent memories. Let:

- `D` be the number of complex address features;
- `V` be the number of real value channels;
- `R` be the number of recurrence modes;
- `q_t, k_t in C^D` be the query and key at token `t`;
- `v_t in R^V` be the value;
- `lambda[r,a] in C` be the recurrence root for mode `r` and address feature `a`.

For phase addressing, normalize each complex coordinate independently:

```text
unit(z) = z / sqrt(|z|^2 + epsilon^2)
```

The recurrent state `S[r,a] in C^V` is updated by

```text
S[r,a] <- lambda[r,a] * S[r,a] + conjugate(unit(k_t[a])) * v_t
```

and read by

```text
y_t = sum over r,a of c[r] * unit(q_t[a]) * S[r,a].
```

Matching relations add coherently. Incompatible relations cancel by phase. Complex multiplication supplies binding, conjugation supplies unbinding, and complex recurrence roots supply decay plus oscillation. The exact streaming cost is `O(N R D V)` with `2 R D V` real recurrent scalars.

The local hybrid additionally stores the last `W` keys and values. Training uses a soft phase-match distribution. Inference may select the best recency-biased phase match directly, avoiding the `W x V` value blend.

## Implemented artifacts

- A Rust reference module in `crates/semantic-cells/src/phase_memory.rs`.
- Trainable PyTorch reference cells and mechanism tasks in `experiments/phase_memory/`.
- A scalar C++20 streaming implementation and matched paired-real expansion in `benches/reference/phase_memory_cells.cpp`.
- A tiny byte-language-model smoke test.
- Forward, reverse-gradient, finite-difference, and Hessian-vector audits.

The main hand-written-adjoint transformer is **not** wired to this operator yet. The Rust module was not compiled in this environment because neither `cargo` nor `rustc` was installed. Python and C++ artifacts were executed.

## 1. Phase earns itself on compositional relations

The task uses roles in `Z_8^3`. The target coefficient is a group character of the relative role, so composing three coordinate relations requires a multiplicative representation. Models train on sums of 8 writes, then evaluate on withheld role combinations and 32-write sums.

| model | held-out 32-write normalized MSE | seed std |
|---|---:|---:|
| `real_linear` | 1.00006 | 5.1e-05 |
| `complex_raw` | 1.00004 | 3.9e-05 |
| `amp_phase` | 0.000100419 | 2.2e-05 |

The amplitude-phase map reaches about `1e-4` normalized MSE and preserves that error under a fourfold increase in set size. The two additive encoders remain at the normalized zero-predictor loss.

This does **not** establish uniquely complex expressivity. A real sine/cosine pair implements the same group representation. The point is that the phase parameterization exposes the multiplicative law directly, rather than asking an additive embedding to synthesize it.

![Compositional relation result](plots/relation_composition.png)

## 2. A commutative global memory needs an overwrite escape hatch

The latest-value task always places the authoritative write last and injects earlier writes with the same key. A global sufficient statistic sums matching values and therefore cannot identify which matching write was latest. The suffix-local phase branch supplies that missing order information.

At collision probability `0.5`, held-out-role accuracy across three seeds was:

| model | accuracy | seed std |
|---|---:|---:|
| `real_linear` | 0.2863 | 0.0051 |
| `complex_raw` | 0.2865 | 0.0052 |
| `amp_phase` | 0.2877 | 0.0047 |
| `phase_local` | 1.0000 | 0.0000 |

The local hybrid remains at 100% throughout the tested collision range. This is a deliberately scoped result: the queried overwrite is guaranteed to be inside the local window.

![Overwrite result](plots/latest_overwrite.png)

## 3. Complex notation is not hiding extra real state

The native complex contraction and an explicit real-pair expansion use the same number of recurrent real scalars. The independent audit found:

- forward maximum absolute error: `3.72e-06`;
- query-gradient maximum absolute error: `2.13e-06`;
- key-gradient maximum absolute error: `9.54e-07`;
- value-gradient maximum absolute error: `1.07e-06`;
- positive per-coordinate rescaling invariance error: `4.63e-06`.

The streaming C++ implementation also compares the same multi-mode complex recurrence against its explicit paired-real state machine over 64 updates. Its maximum discrepancy is `4.77e-07`.

The semantic gain is the group-structured parameterization and its composition law, not a claim that real arithmetic cannot express the operator.

## 4. Pinned C++ latency

Environment: one pinned virtual AMD EPYC 9V74 core, `g++ -std=c++20 -O3 -march=native -DNDEBUG`. Each of five independent runs performs four warmups and takes the median of seventeen timed repetitions. The table below uses `D=16`, `V=64`, `R=4`, `N=8192`.

| implementation | ns/token | tokens/s | recurrent fp32 scalars | state bytes |
|---|---:|---:|---:|---:|
| `complex_raw` | 1454.9 | 687.3k | 8192 | 32.0 KiB |
| `amp_phase` | 1703.5 | 587.0k | 8192 | 32.0 KiB |
| `real_pair_phase` | 1816.8 | 550.4k | 8192 | 32.0 KiB |
| `phase_local_hard` | 2480.2 | 403.2k | 14464 | 56.5 KiB |
| `phase_local` | 3097.3 | 322.9k | 14464 | 56.5 KiB |
| `real_linear` | 2373.4 | 421.3k | 8192 | 32.0 KiB |

Key observations:

- phase normalization costs `1.17x` relative to unconstrained complex addressing here;
- native phase and the exact paired-real implementation are close: `0.94x` at `N=8192`, with either implementation winning by a small amount at different widths and lengths;
- the hard local inference path costs `1.46x` the phase-only global path and is `1.25x` faster than the soft local path at `W=64`;
- at `N=2048, W=64`, hard retrieval is `1.15x` faster than the soft value mixture;
- latency and state grow approximately linearly in address width `D`.

This is scalar reference C++, not a SIMD or GPU kernel. The result establishes that the mechanism is computationally ordinary enough to optimize, not that these are final production numbers.

![C++ latency](plots/cpp_latency.png)

![Local window latency](plots/local_window_latency.png)

## 5. Gradient and Hessian-vector audit

All four trainable reference cells pass centered directional finite differences and finite-difference-of-gradient HVP checks. The largest directional relative error is `0.00137` and the largest HVP relative error is `9.75e-05`.

The measured PyTorch costs are reference-autograd costs on a small CPU batch, not kernel estimates. They show no hidden quadratic derivative path.

## 6. Tiny byte-model smoke

One tiny pre-norm block was trained for 300 CPU steps on a 10,307-byte stream. This test asks only whether the cells train stably in an ordinary next-byte objective.

| model | parameters | validation bits/byte | ms/step |
|---|---:|---:|---:|
| `real_linear` | 26434 | 3.7008 | 52.57 |
| `complex_raw` | 25668 | 3.5681 | 38.42 |
| `amp_phase` | 25668 | 3.5796 | 38.21 |
| `phase_local` | 25670 | 3.5765 | 57.90 |

All variants train. The phase models remain within `0.012` bits/byte of the raw-complex model. One corpus and one seed are not evidence of language-model superiority.

![Tiny LM validation](plots/lm_bits_per_byte.png)

![Tiny LM step time](plots/lm_step_time.png)

## What the evidence supports

The live hypothesis is:

```text
narrow phase-addressed long memory
+ exact rational recurrence modes
+ a small local hard-retrieval path
+ ordinary nonlinear channel mixing
```

The phase path is useful when the task rewards reversible binding, relative group composition, coherent reinforcement, or cancellation. The local path handles noncommutative order facts such as overwrite recency that a global sum cannot retain.

## What remains unproved

- No language-model quality advantage has been demonstrated.
- The group-character task is deliberately matched to phase composition.
- No CUDA kernel has been written.
- The main trainer's hand VJP, checkpoint format, optimizer state, and execution-plan integration remain to be implemented and tested.
- The correct allocation of address width, recurrence modes, and local window at model scale is unknown.

The next high-information experiment is a matched small model with the phase memory integrated into the real trainer, compared against a paired-real phase implementation, real linear attention, and the existing sparse-attention path at equal state bytes and measured FLOPs.
