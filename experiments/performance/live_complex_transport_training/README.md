# Live Complex Transport Training

Author: Carter Schonwald

This experiment compares two algebraically closed native-complex transports in
the live hierarchical `CausalByteTransformer`:

- `unit`: one complex unit vector per token, with positive scale erased at
  transport entry and both residual boundaries; global phase is retained.
- `log_scaled`: the same unit direction plus an explicit log radius, retained
  through the same operators and residuals.

The unit state is a point on the complex sphere, not a coordinatewise torus and
not a quotient by global phase. Both arms use Cartesian native-complex storage,
the same fixed unitary, native-complex projections, Hermitian content score,
coordinate score, sigmoid attention, value contraction, gated MLP, residual
gain, tied codec, parameters, initialization roots, and training batches.

## Frozen screen v1

The committed panel at `28737e5` fixed three fresh paired roots, 512 updates,
four layers, residual gain `0.25`, and a generated 31-symbol recurrence before
cell one. The verified summary is
`screen_v1/live_complex_transport_panel_summary_v1_20260819T023526NYC_98007fb7ec90.json`.

| replicate | unit first | unit final | log first | log final | log - unit |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3.434793 | 3.370200 | 3.434222 | 3.434312 | +0.064111 |
| 1 | 3.435501 | 3.434910 | 3.434973 | 3.435832 | +0.000922 |
| 2 | 3.433984 | 2.295111 | 3.434113 | 3.429569 | +1.134458 |

Unit final loss averaged `3.033407`; log-scaled averaged `3.433237`, near
`ln(31) = 3.433987`. Every paired difference favored unit transport, but the
mean `+0.399830` gap is dominated by replicate 2; the median is `+0.064111`.
This small screen therefore supports the narrower claim that scale erasure can
open learning on roots where retained scale remains near chance. It does not
estimate the expected effect size.

No arm recorded an invalid state or sigmoid saturation. In the retained-scale
arm, the mean log radius moved from `-1.264028` at layer-0 input to `-1.023995`
after layer 3. Its mean late per-layer gradient medians were only about
`1.2%`–`5.0%` of the paired unit values. That implicates radial transport and
gradient attenuation rather than numerical overflow or sigmoid saturation.

The log-scaled arm took `3.108x` the unit arm's mean eager time. This measures
the current explicit log-domain PyTorch implementation, not a fused-kernel or
code-generation limit. Both arms declare `375,128,064` dense forward
contraction real FLOPs per update; the scope deliberately excludes pointwise
nonlinearities, backward, clipping, and optimizer work.

## Exact-zero gradient repair

`exact_zero_gradient_repair_v1/` preserves the original `0b4726e` start, the
same-root 57-update diagnostic, and the same-root 64-update replay at fixed
commit `e945aef`. The old signed `exp(log(abs(x)) + s)` reconstruction had the
correct forward value at exact zero but a NaN derivative: update 57 finished
with finite forward states and NaN early-layer/token-codec gradients, then
update 58 failed. Replacing it with a bounded multiplicative scale formulation
made the exact 64-update replay complete with finite gradients and zero invalid
states. The runner now rejects non-finite gradients before the optimizer and
writes strict JSON with `allow_nan=False`.

## Reproduce and verify

Run the fixed panel with `run_panel.py`. Verify and summarize an archived panel
with `summarize_panel.py PANEL_START --result-dir DIR --out-dir DIR`. The
summarizer verifies content-addressed filenames, schemas, commit/config/root
identity, paired initial states, completion membership, finite telemetry, and
declared work before writing its summary. Raw starts, per-update telemetry, and
results are preserved individually in `screen_v1/`.
