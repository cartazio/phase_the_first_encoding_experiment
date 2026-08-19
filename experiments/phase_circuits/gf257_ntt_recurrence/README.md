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

The forward-only v2 evidence format captures the executing process's current
Git commit, branch/detached state, exact staged/unstaged/untracked status,
command, Python runtime, and content-hashed source closure before work. It
recaptures Git and source at publication and rejects mid-execution drift. A
dirty checkout is admissible because every declared causal/supporting source is
published individually and bundled; a dirty-state digest alone would not be.

Before importing Torch, the runner performs the non-building local admission
gate. The manifest, project pin, lock pin, wheel SHA-256/SHA3 and ZIP contents,
installed origin, embedded build identity, Triton version, and every installed
file in the wheel `RECORD` must agree. It does not run UV synchronization,
installation, compilation, Torch import, or CUDA initialization during that
gate.

Run without allowing UV to reinterpret the admitted environment:

```powershell
uv run --active --no-sync python -B experiments\phase_circuits\gf257_ntt_recurrence\run.py
```

Verify the header, individual artifacts, deterministic bundle, and local
toolchain, then reconstruct a temporary source tree from verified bundle bytes
and regenerate the exact treatment under those bundled modules:

```powershell
uv run --active --no-sync python -B experiments\phase_circuits\gf257_ntt_recurrence\verify.py RESULT.json BUNDLE.zip
```

Make an explicitly linked same-input replay with a new execution identity. The
input may be a complete v2 result or an incomplete run's durable v2 start
record:

```powershell
uv run --active --no-sync python -B experiments\phase_circuits\gf257_ntt_recurrence\run.py --replay START_OR_RESULT.json
```

After replay, verify both the replay's bundled regeneration and its exact
scientific equivalence to the original result:

```powershell
uv run --active --no-sync python -B experiments\phase_circuits\gf257_ntt_recurrence\verify.py REPLAY_RESULT.json REPLAY_BUNDLE.zip --expected-replay-of ORIGINAL_RESULT.json
```

Historical v1 artifacts remain byte-preserved. The current runner and verifier
intentionally admit only v2; there is no compatibility burden.

This CPU treatment makes no CUDA throughput or kernel claim. That remains the
separate GF257 CUDA screen in queue item 5.
