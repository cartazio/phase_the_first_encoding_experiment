# Held-out-stage complex Fourier recurrence

Author: Carter Schonwald

This treatment learns the complex `2×2` radix-2 butterfly core while keeping
the twiddle schedule analytic. Native-complex storage, analytic twiddles, and
the learned core are one declared treatment; learned twiddles and paired-real
storage remain separate axes.

Training uses complete transforms at lengths 2, 4, 8, and 16. Evaluation adds
lengths 32, 64, 128, and 256. The independent prefix and balanced banks contain
eight physical stage cores, but training is structurally restricted to cores
zero through three. Cyclic balancing rotates only those four seen cores through
seen logical stages; it never exposes held-out stages four through seven.

The arms are:

- exact analytic radix-2 factorization;
- one learned core shared across every stage;
- one ordinary learned core per stage, with held-out cores untouched;
- a stagewise bank cyclically balanced over only the seen stages;
- the learned shared core copied into fresh untied storage for all eight stages.

The independent direct DFT is computed in complex128, then cast to complex64
only where a learned complex64 inverse consumes it. Metrics include external-DFT
agreement, inverse from that reference, forward/inverse roundtrip, Parseval
error, direct circular-convolution agreement, coefficient error, and error after
every stage.

Each trained arm selects the state with minimum fixed-panel training objective,
before its optimizer update. Selection never reads evaluation data. The
post-final-update states and their complete evaluations are preserved beside
the selected states, so optimizer-tail motion remains inspectable rather than
discarded. Parameter, whole-target-query, butterfly-application,
optimizer-step, and wall-time budgets remain explicit.

Every new execution elects and logs separate 256-bit OS-CSPRNG roots for model
initialization, training panels, and evaluation panels before training. Explicit
replay reads those roots from a prior result; source contains no default roots.

From a clean committed worktree:

```powershell
uv run --active --no-sync python experiments\phase_circuits\fourier_recurrence\run.py
```

Verify a result and bundle independently:

```powershell
uv run --active --no-sync python experiments\phase_circuits\fourier_recurrence\verify.py RESULT.json BUNDLE.zip
```
