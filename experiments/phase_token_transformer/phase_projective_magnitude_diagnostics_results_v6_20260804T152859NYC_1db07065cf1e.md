# Projective magnitude transport diagnostics: v6 understanding note

Author: Carter Schonwald

## Question

Why do some observed-magnitude roots train normally while others develop large
quality regressions and gradient spikes? Specifically, do failed roots exhibit
exceptional log-RMS signals or saturated residual scales?

## Observational instrumentation

The v5 model computation is unchanged. Every training step now reduces the
actual training batch to per-layer distributions for:

- input log-RMS;
- realized attention residual scale;
- post-attention log-RMS;
- realized feed-forward residual scale; and
- output log-RMS.

Each distribution records mean, population standard deviation, minimum, and
maximum. Tensors are immediately reduced to Python floats, so computation
graphs are not retained. A self-test proves traced and untraced logits are
exactly equal.

One stable/favorable v5 root (`22148c63...`) and one failed root
(`db3ce9d2...`) were replayed. For both transports on both roots, v6 exactly
matches every v5 learned diagnostic, curve point, aggregate metric, and
evaluation batch. Each arm contains 400 trace records. Instrumentation is
therefore observational on this runtime.

## Seed audit

Each independent pair has a logged 256-bit entropy root. Domain-specific seeds
are the low 63 bits of:

`SHA3-256("phase-coordinate-transformer/v1\0" || domain || "\0" || root)`

Model initialization deliberately omits transport kind from its domain, so the
zero-signal and observed arms receive the same seed and construct the same
parameter shapes. `torch.manual_seed` is called immediately before each model
construction. Training and evaluation use new local `random.Random` instances
with separate `paired-train`, `initial-val`, `train-eval`, `val-eval`, and
`test-eval` domains. Dropout is zero; NumPy is absent.

This establishes paired seeds. It does not establish formal cross-runtime bit
determinism: the experiment did not enable PyTorch deterministic algorithms,
deterministic debug mode, or an explicit cuBLAS workspace policy. Exact reruns
on the present RTX 3060 / Torch 2.13 / CUDA 13 stack are strong local evidence,
not a portability guarantee. Determinism must be hardened before another new
quality comparison.

## Trace result

Using a post-warmup threshold of gradient norm greater than 10 after step 20:

| Root / transport | Spike count | First spike | Maximum gradient norm |
|---|---:|---:|---:|
| stable / zero | 0 | -- | 2.17 |
| stable / observed | 0 | -- | 2.46 |
| failed / zero | 0 | -- | 3.21 |
| failed / observed | 27 | 30 | 656.32 |

Gradient norms are measured before clipping to one. The failed observed arm has
repeated instability throughout training, not one late accident hidden by the
25-step curve sampling.

The failed observed arm also develops a larger hidden-magnitude trajectory. Its
deepest-layer maximum output log-RMS reaches 2.763, versus 2.008 for its control
and about 2.03 for both stable arms. At step 20 its deepest output log-RMS mean
is 1.13; by step 29, immediately before the first threshold-crossing spike, it
is 1.22 with a maximum of 1.57. The stable observed arm at step 29 is 1.13 mean
and 1.33 maximum. By step 400 the failed mean is 2.48 versus 1.69 stable.

Residual-scale saturation is falsified. Across the failed observed run, all
realized scales remain approximately 0.842--1.071. The stable observed run is
actually more extreme globally, approximately 0.630--1.092, without spikes.
Neither final coefficient magnitude nor global scale extrema explain failure.

## Interpretation

The evidence supports a seed-dependent dynamical sensitivity: a small
token-dependent residual perturbation can coincide with a persistent elevated
hidden-norm path and repeated pre-clip gradient explosions. The trace does not
establish whether norm growth causes the spikes, the unstable optimization
causes norm growth, or both participate in feedback. A narrower causal claim
would be invention.

The current use of absolute log-RMS has a suspicious algebraic property: a
global magnitude shift changes the residual policy, while the policy itself
changes magnitude. A future relative-magnitude intervention could subtract a
per-sequence log-RMS center before conditioning, making the conditioning signal
invariant to common positive rescaling. That is a new hypothesis, not a patch
to reinterpret v4/v5.

## Decision

Keep the absolute-magnitude operator rejected. Before testing relative
magnitude, establish an explicit deterministic CUDA policy and prove it works
with this model. Then compare any new arm against the same zero-signal control
over multiple fresh paired roots. Do not use nested batch counts as independent
replicates and do not rank sub-decimal differences without root-level evidence.

Abstraction note: `PolarBlockTrace` and `TensorDistribution` are earned concrete
records. The diagnostic analyzer repeats hardened JSON-narrowing helpers from
the replication analyzer because both are immutable content-addressed scripts.
If a third active analyzer needs them, extract a versioned shared module then;
do not retroactively couple historical artifacts.
