# Projective phase-token transformer v3 — results and current understanding

Author: Carter Schonwald

## Scope

This checkpoint adds an explicit product-state readout to the three-layer
causal phase transformer:

```text
TokenReadoutState = (RMS-normalized hidden, log RMS magnitude)
ProjectiveTokenState = (unit complex ray, attached log magnitude)
```

The phase-moment measure remains

```text
M[k,c] = sum_a weight[a] payload[a,c] exp(i k theta[a]).
```

The projective decoder compares hidden and prototype rays with

```text
F(u, v) = |<u, v>|^2
```

and applies the attached scalar as

```text
logit = affinity_scale * exp(magnitude_power * log_magnitude) * F(u, v).
```

`F` is invariant to independent global phase changes of either ray.

## Data and code abstractions

- `PhaseMomentMeasure` owns atoms and generates moment tables. The v2 cosine
  codec and v3 projective codec are separate consumers.
- `TokenReadoutState` preserves pre-normalization RMS magnitude rather than
  silently erasing it at final normalization.
- `ProjectiveTokenState` has a checked constructor, unit complex representative,
  attached log magnitude, and reconstruction operation.
- `FixedMagnitudePower | LearnedMagnitudePower` is a closed data sum. A fixed
  control cannot silently begin learning its exponent.
- `TokenCodec` remains the runtime ABC. Configuration remains immutable data.
- Trainable-parameter counting excludes fixed parameters explicitly.

No generic coordinate-algebra framework was added. The exact Fubini--Study
kernel is a pure function with tested laws; broader abstraction can wait for a
second lawful algebra.

## Paired experiment

All arms used root
`c29a78befc300648d4f70bfc58d3c02f937347c1f40d602e4aa762cf4a0c8aa1`,
phase-coupled attention, three layers, sequence length 64, batch size 24, 400
steps, and 20 evaluation batches on the same document-separated corpus.

Values below are rounded to the justified resolution of this single root.

| decoder | scalar mode | trainable parameters | initial val bpb | val bpb | test bpb |
|---|---|---:|---:|---:|---:|
| v2 normalized real correlation, scale 8 | global scale | 493k | 10 | 3.0 | 3.2 |
| projective affinity, scale 48 | learned power from 0 | 493k | 44 | 3.1 | 3.2 |
| projective affinity, scale 48 | fixed power 0 | 493k | 44 | 3.1 | 3.3 |

The projective decoder is plainly trainable and lands within roughly 0.1 bpb of
the v2 cosine control on this root. This is not a projective win. The learned
and fixed magnitude arms are equal at our reporting resolution, so this run
does not establish a quality benefit from final-logit magnitude coupling.

The learned exponent moved from 0 to about 0.10. That proves the scalar path is
live; it does not prove the movement is useful.

## Optimization behavior

Projective scale 48 is extremely hot at initialization. The tied current-token
ray receives affinity near one while the target is the next byte, producing
about 44 initial bits/byte and a step-1 gradient norm between roughly 60 and 80
before clipping. Nevertheless, the model recovers to about 4.3 bpb by step 25
and about 3.1 bpb by the end.

This says the projective kernel works despite poor initial calibration. It does
not justify scale 48 as the best initialization. A temperature schedule or a
decoder initialization that suppresses the tied current-token spike is a clean
future optimization experiment.

The v2 control rerun begins identically and ends at the same meaningful values
as its committed v2 run. Tiny later float differences appear after the
refactor and do not change interpretation. Parameter traversal order is a
plausible cause, not an established one.

## Structural checks

The final CUDA self-test passed:

- projective magnitude/ray reconstruction: about `4.8e-7` maximum error;
- projective unit norm: about `1.2e-7` maximum error;
- independent global-phase invariance: about `1.6e-7` maximum error;
- learned magnitude modulation law: about `3.8e-6` maximum error;
- fixed-zero magnitude invariance: exact in the observed test;
- phase-moment translation covariance: about `1.9e-6` maximum error;
- nonlinear phase equivariance and radius retention: below `3.0e-7`;
- projective codec budget: one additional trainable scalar only when magnitude
  power is learned;
- cosine and projective multilayer causal forward/backward: finite.

Strict Pyright reported `0 errors, 0 warnings`; Ruff and Python compilation
passed against the final source.

## Artifacts and provenance

Final source:

`phase_projective_token_transformer_v3_20260804T145817NYC_ddf550f920ec.py`

Full SHA3-256:

`ddf550f920ecf2193e07316111c284d5ec410e63f2fed38615b842d0c776e355`

Raw results:

- v2 cosine control through the v3 refactor:
  `phase_prose_transformer_results_v3_20260804T145338NYC_ab14d0a8acd4.json`
- projective, learned magnitude power initialized at zero:
  `phase_prose_transformer_results_v3_20260804T145418NYC_cef24ba6e3a6.json`
- projective, fixed-zero magnitude power:
  `phase_prose_transformer_results_v3_20260804T145740NYC_de8aea0d7bfe.json`

The first two results record execution-source SHA3
`b9c69aad6f9fd00647b59dd10105cf946c0bf7b740305bfd74c56123250a4e78`.
The fixed control records the final source SHA3 exactly. The final source adds
the fixed-versus-learned magnitude data sum and its laws; it does not rewrite
the earlier raw evidence.

## Next experiment

Final-logit magnitude coupling is too weak a role to adjudicate the product
geometry. The next discriminating step should carry magnitude through blocks:

- apply projective/unitary operations to the ray;
- update magnitude through a separate real scalar path;
- let magnitude gate attention/residual transport before the final decoder;
- compare against a parameter-matched fixed-magnitude control.

Coordinate-space rotations and reflections remain a parallel thread. Their
exact group actions and laws should be added separately from the internal
token-magnitude path.
