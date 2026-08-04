# Phase-moment token transformer v2 — results and current understanding

Author: Carter Schonwald

## Scope

This checkpoint tests a three-layer causal byte transformer whose token codec is
a trainable sparse phase measure:

```text
M[k,c] = sum_a weight[a] payload[a,c] exp(i k theta[a])
```

At model width 96, each byte has three atoms, eight consecutive complex
moments, six payload channels per atom, and one identity atom anchored in
`C_257`. The phase codec and decoder share the generated moment table.

The final source is
`phase_moment_token_transformer_v2_20260804T144528NYC_8485fb541e4e.py`, with
full SHA3-256
`8485fb541e4ece5e558792029905fe39390fcfbfc070b044c55ce079e40f28cb`.

## Code structure

- `TokenCodec` is an abstract PyTorch module with `forward`, `decode`, and
  diagnostic operations.
- `RealTiedTokenCodec` and `PhaseMomentTokenCodec` are the two concrete
  implementations. There is no optional decoder head or runtime downcast.
- Codec configuration is a closed data sum:
  `RealTokenCodecSpec | PhaseMomentTokenCodecSpec`.
- Model, relation, task, and CLI choices are closed types rather than arbitrary
  internal strings.
- Paired-real/complex conversion is factored into one checked isomorphism.
- The file is strict-Pyright clean and Ruff formatted/lint clean.

This is deliberately not a generic coordinate-algebra framework. An ML-functor
shape becomes earned when two coordinate algebras implement the same explicit
laws; only one such algebra exists here.

## Paired experiment

All arms below used experiment root
`c29a78befc300648d4f70bfc58d3c02f937347c1f40d602e4aa762cf4a0c8aa1`,
phase-coupled attention, three layers, sequence length 64, batch size 24, 400
steps, and 20 evaluation batches on the same document-separated corpus.

Model-quality numbers are intentionally rounded to the resolution this single
root supports.

| token codec | initial scale | parameters | initial val bpb | val bpb | test bpb |
|---|---:|---:|---:|---:|---:|
| ordinary tied real | n/a | 511k | 8.0 | 3.0 | 3.2 |
| phase moments, original hot init | about 9.8 | 493k | 12 | 3.0 | 3.2 |
| phase moments | 1 | 493k | 8.0 | 4.8 | 4.9 |
| phase moments | 4 | 493k | 8.3 | 3.1 | 3.3 |
| phase moments | 8 | 493k | 10 | 3.0 | 3.2 |

At justified resolution, scale-8 phase moments and the ordinary tied-real codec
are equal on this run. The phase arm uses about 19k fewer parameters. This is
not evidence that phase moments are better; it establishes that the structured
codec can reach the same coarse quality range without an unconstrained token
embedding table.

## Failed correction and what it taught us

Initializing the normalized-correlation decoder at scale 1 made its untrained
loss resemble a uniform predictor, but it also made useful encoder gradients
too weak. Its training loss fell monotonically yet remained around 4.8 bpb
after 400 steps.

Scale 4 recovered most of the loss. Scale 8 produced a step-1 gradient norm of
about 7 before clipping, reached about 4.9 bpb by step 25, and finished around
3.0 validation bpb. Its learned scale grew from 8 to about 12. The important
initialization invariant is therefore not “looks uniform before training”; the
decoder must also transmit an adequately conditioned gradient.

This is an optimization-conditioning result, not a claim that 8 is a universal
temperature. The final source uses 8 as the tested default for `d_model=96` and
keeps it explicit in `PhaseMomentTokenCodecSpec`.

## Projective interpretation

The current decoder already compares normalized prototype and hidden rays, then
applies one learned global scale. It therefore approximates projective
correlation while discarding each hidden vector's common magnitude at the final
decoder.

That is not yet the desired product geometry

```text
(log magnitude, complex projective ray).
```

Relative component magnitudes and relative phases remain inside the ray; only
the common scale should move into the attached magnitude. The scale experiment
shows that this scalar channel is operationally important, not decorative.

## Structural checks

The final CUDA self-test passed:

- phase-coordinate translation invariance: about `4.0e-6` maximum error;
- nonlinear phase equivariance: about `2.4e-7` maximum error;
- nonlinear phase radius retention: about `2.4e-7` maximum error;
- phase-moment translation covariance: about `2.1e-6` maximum error;
- paired-real/complex round trip: bit-exact;
- codec parameter formulas: exact;
- multilayer causal forward/backward: finite.

Strict Pyright reported `0 errors, 0 warnings`; Ruff and Python compilation also
passed against the final content-addressed source.

## Raw evidence

- real control:
  `phase_prose_transformer_results_v1_20260804T140909NYC_e735f1ff9bba.json`
- original hot phase run:
  `phase_prose_transformer_results_v1_20260804T140941NYC_6c0feaa4a06a.json`
- failed scale-1 phase run:
  `phase_prose_transformer_results_v1_20260804T143907NYC_4d519d11d233.json`
  (source SHA3 at execution: `ff8272fc6658083e345b976f7707be8f50d3b2ba8ac0cfa167032630fe0f0a02`)
- scale-4 phase run:
  `phase_prose_transformer_results_v2_20260804T144319NYC_d93bd928b29d.json`
- scale-8 phase run:
  `phase_prose_transformer_results_v2_20260804T144412NYC_746c254770e6.json`

The scale-4 and scale-8 JSONs record execution-source SHA3
`ec7b199d62c83c5b697bbbb05727e5b818a802fd4916b69d0cb9757b911f4b10`.
The final source differs by promoting the explicitly tested scale 8 to the
default and documenting that choice.

## Next experiment

Define a real data abstraction for a token state with a normalized complex ray
and attached log magnitude. Preserve final hidden magnitude instead of erasing
it at RMS normalization, and let the decoder use magnitude as a controlled
per-token temperature. Compare that against the v2 scale-8 global-temperature
control before adding broader projective or unitary machinery.

Coordinate rotations/reflections remain a separate open thread. They should be
implemented as exact actions with their own laws, not conflated with the token
ray/magnitude experiment.
