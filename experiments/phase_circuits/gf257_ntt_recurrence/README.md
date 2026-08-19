# Exact GF(257) radix-2 recurrence

Author: Carter Schonwald

This experiment asks a narrow mechanism question: if local observations identify
the exact `2×2` butterfly used at radix-2 stages 0–3, which representations can
execute the same learned butterfly circuit at unseen stages 4–7?

Arithmetic uses canonical `int64` residues modulo 257. The multiplicative group
has order 256 and generator 3, so every evaluated length from 2 through 256 has
an exact root of unity. The transform topology and twiddle schedule stay
analytic; this does not test discovery of either one.

The arms are:

- the analytic exact factorization;
- one exactly inferred butterfly core shared at every stage;
- separate stage cores trained only at stages 0–3, with stages 4–7 left at an
  independently random invertible initialization;
- four seen stage cores cyclically exposed to every seen logical role, again
  leaving stages 4–7 independently untouched;
- the inferred shared core copied into distinct storage for all eight stages.

Identification is an exact finite-field linear solve, not floating optimization.
An independent quadratic NTT definition and direct cyclic convolution serve as
oracles. Measurements count exact residue mismatches for forward transforms,
inverse transforms, round trips, convolution, each stage, and each coefficient.
The arbitrary invertible held-out cores have exact model-specific inverses, so a
round trip can succeed even when the represented transform is not the NTT.

Every fresh execution elects four pairwise-distinct 256-bit roots from the OS
CSPRNG and writes them to the start artifact before identification or evaluation.
Explicit replay preserves all four roots and the complete configuration.

From a clean committed worktree:

```powershell
uv run --active --no-sync python experiments\phase_circuits\gf257_ntt_recurrence\run.py
```

Verify by regenerating the complete exact treatment and checking every bundled
source:

```powershell
uv run --active --no-sync python experiments\phase_circuits\gf257_ntt_recurrence\verify.py RESULT.json BUNDLE.zip
```

This CPU treatment makes no CUDA throughput or kernel claim. That remains the
separate GF257 CUDA screen in queue item 5.
