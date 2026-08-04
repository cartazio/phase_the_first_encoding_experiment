# Deterministic phase-token runtime: v7 understanding note

Author: Carter Schonwald

## Purpose

The earlier experiments used sound domain-separated paired seeds and replayed
exactly on the current machine, but did not explicitly forbid nondeterministic
PyTorch/CUDA operators. V7 hardens that runtime boundary without changing the
model computation.

## Enforced policy

Before importing torch, the source sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` unless
the process already supplies a value. At program start it then enforces:

- `torch.use_deterministic_algorithms(True, warn_only=False)`;
- deterministic debug mode `error`;
- cuDNN benchmark disabled; and
- cuDNN deterministic mode enabled.

Every result records the effective values. The CUDA self-test reports
deterministic algorithms enabled, warn-only false, debug mode 2, the expected
cuBLAS workspace, cuDNN benchmark false, and cuDNN deterministic true. All
existing algebraic and gradient self-tests pass under the stricter policy.

## Seed record

Every prose result now includes the six derived seeds for model initialization,
paired training sampling, initial validation sampling, and the three final
evaluation samplers. Seeds remain the low 63 bits of a domain-separated
SHA3-256 digest of the logged 256-bit experiment root.

For verification root
`4706e5568c9d6cdf7a4626086595f484ffc7e70e3e87628586a375ddd3d116cd`,
the recorded model initialization seed is `2093700758980180947` and paired
training sampler seed is `8475745839968512756`.

## Two-process replay

Two fresh Python processes ran the same root and configuration: three layers,
width 96, sequence length 64, batch size 24, 50 steps, five evaluation batches,
and both zero-signal and observed magnitude transports. The comparison removed
only wall-clock `seconds` and derived `steps_per_second` from each arm.

Every remaining JSON value matched exactly, including:

- effective deterministic policy;
- all six seed values;
- initial and final learned diagnostics;
- all 50 per-step transport traces;
- loss/gradient curve points; and
- every train, validation, and test evaluation batch.

The two raw files are preserved separately. Their full content hashes differ
because elapsed timing is intentionally measured, while their normalized
scientific payloads are identical.

## Scope and limitation

This proves deterministic replay for the exercised operators on the current
RTX 3060 / Torch 2.13 / CUDA 13 software-hardware stack. It fails closed if
PyTorch encounters an operator it classifies as nondeterministic. It does not
promise bit-identical floating-point results across GPU architectures, library
versions, or drivers. `PYTHONHASHSEED` is not retroactively set inside the
process; experiment semantics do not depend on unordered hash iteration.

## Next direction

Determinism is now adequate for the next encoding experiment. The negative
absolute-magnitude branch should not consume more design attention. Compare
parameter-identical phase layouts instead:

1. semantic-only byte phase moments;
2. whole-vector global positional phase; and
3. split-reference encoding, where all lanes encode the byte and position
   rotates only half the complex lanes.

This makes Carter's encoding hypothesis the primary experimental axis while
holding transformer depth, width, codec parameters, coordinate-aware attention,
data order, and runtime policy fixed.
