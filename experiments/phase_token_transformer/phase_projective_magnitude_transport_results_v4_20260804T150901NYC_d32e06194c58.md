# Projective magnitude transport: v4 understanding note

Author: Carter Schonwald

## Question

Does the common magnitude attached to a complex token state become useful when
it can modulate residual transport inside every transformer block, rather than
only the final token readout?

## Representation and intervention

Each paired-real hidden token is factored as:

- a unit complex ray; and
- one attached scalar, the log-RMS magnitude of the whole token vector.

The factorization reconstructs the original tensor. Each block has two learned
residual scales, one for attention and one for the feed-forward residual:

`scale = 2 sigmoid(weight * signal + bias)`

Both `weight` and `bias` start at zero, so the scale starts exactly at one. The
paired arms differ only in `signal`:

- `zero_signal`: force the signal to zero; magnitude weights therefore receive
  zero gradient, while biases can learn ordinary global residual scales.
- `observed`: supply the token's actual log-RMS magnitude.

Both arms have 492,729 trainable parameters and identical learned tensors at
initialization. The projective output readout's magnitude exponent is fixed at
zero, so this experiment isolates block-level magnitude use.

## Verified laws

CUDA self-tests established:

- polar factor/reconstruct maximum error: `4.77e-7`;
- unit-ray maximum error: `1.19e-7`;
- ordinary tensor block versus identity polar block error: `7.15e-7`;
- paired zero/observed initial-logit error: exactly `0`;
- reduced-model paired parameter count: exactly `89,857`;
- observed magnitude reaches residual-scale weights;
- forced-zero magnitude gives those weights exactly zero gradient.

Strict Pyright reports zero errors and warnings. Ruff and Python compilation
pass.

## Paired CUDA run

Common experiment root:
`275690af76a905b2eaf3e4f9228561b07fbdaf472b5aa3b276b582619265a39b`

Configuration: three layers, width 96, sequence length 64, batch size 24, 400
steps, 20 evaluation batches, phase-coupled blocks, fixed-zero projective output
magnitude power.

| Transport | Train bpb | Validation bpb | Test bpb | Parameters |
|---|---:|---:|---:|---:|
| zero signal | 3.054 | 3.169 | 3.312 | 492,729 |
| observed magnitude | 3.011 | 3.126 | 3.287 | 492,729 |
| raw observed minus zero | -0.043 | -0.043 | -0.025 | 0 |

At Carter's justified reporting precision, both arms are approximately `3.1`
validation and `3.3` test bpb. The raw treatment direction is encouraging, but
one paired root cannot establish a quality improvement or support extra decimal
places.

The signal path is live. Zero-signal magnitude weights remain exactly zero.
Observed weights move, with the largest coefficient on layer 0's attention
residual (`+0.222`). The other five coefficients range from about `-0.095` to
`+0.036`. Movement proves use, not usefulness.

## Failed/ambiguous execution

The first full control command was launched with an overly short shell timeout.
The shell reported failure, but its CUDA child completed and wrote
`phase_prose_transformer_results_v4_20260804T150650NYC_ec0aa3bf0745.json`.
The explicit rerun produced bit-identical quality metrics and a different timing
field. This is a deterministic duplicate from the same seed, not an independent
replicate, and must not be counted in statistical testing.

## Current taste and next falsification

Do not add another representation feature yet. Run several fresh paired roots
and preserve per-evaluation-batch losses so uncertainty can be estimated on
paired differences. The effect is worth pursuing only if its sign is stable
across roots; aggregate results should still be rounded to two or three
meaningful digits.

Icky but intentionally unabstracted: `ProjectiveTokenState` and
`PolarHiddenState` both contain a unit ray and a magnitude. Their semantics
differ: output projective state permits an externally attached magnitude and
uses complex L2 scale, while block polar state owns reconstructive real RMS.
Unifying them now would hide that distinction. Reconsider only if a second
consumer needs the same reconstruction law.
