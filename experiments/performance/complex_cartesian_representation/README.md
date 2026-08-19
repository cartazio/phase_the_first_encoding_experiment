# Cartesian Complex Backend in the Actual Phase Block

Author: Carter Schonwald

This benchmark measures model mathematics, not a dataset and not an invented
residual demo. It executes the repository's actual parameter-matched
phase-coupled block stack:

- nonlinear phase coupling;
- complex-linear Q/K/V and output projections;
- causal Hermitian attention;
- radial/phase feed-forward coupling;
- complex residual addition;
- final polar RMS normalization and diagonal unitary gauge;
- backward VJP, gradient clipping, and AdamW.

Inputs are fixed random unit phasors with lawful modular coordinate tensors. A
fixed output cotangent scalarizes the block output for backward without adding a
new learned readout or task. No corpus, token codec, logits, or data loader is
involved.

The single changing variable is the implementation of every `ComplexLinear`:

- `split_real_linear`: two real weight tensors and four real `F.linear` calls;
- `native_complex_linear`: one complex weight tensor and native complex
  `F.linear`.

Initial weights, scalar parameter degrees of freedom, parameter bytes, block
widths, inputs, coordinates, cotangent, optimizer, and update count are fixed.
The CUDA parity gate compares block outputs, parameter gradients, input VJPs,
one AdamW update, and post-update outputs. Eager and `torch.compile` modes are
both measured with one device synchronization per complete update; raw update
durations are preserved.

The primary performance quantity is effective real-equivalent projection
FLOP/s. The shared numerator counts each complex matrix multiply as `8MNK` real
FLOPs and uses three passes for forward, input-gradient, and weight-gradient
GEMMs. All other block and optimizer operations remain in elapsed time but are
excluded from the FLOP numerator rather than assigned fictional FLOP costs.
Updates/second and latency remain secondary measurements.

This isolates complex-linear dispatch inside the real phase computation. Other
complex primitives in attention and phase coupling are intentionally common to
both arms. It is not yet a complete pair-only `gcomplex` replacement for every
complex primitive.

Quick preflight:

```text
uv run --active --no-sync python experiments/performance/complex_cartesian_representation/run.py --replications 1 --warmup-updates 1 --measured-updates 2
```

Declared default panel:

```text
uv run --active --no-sync python experiments/performance/complex_cartesian_representation/run.py
```

Outputs are content-addressed JSON, individual source snapshots, and a
deterministic sources-plus-outputs ZIP under
`runs/complex_cartesian_representation/`.
