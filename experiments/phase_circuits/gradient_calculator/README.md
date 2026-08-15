# Gradient-trained phase-circuit calculator

Author: Carter Schonwald

This experiment asks whether gradient descent can recover an inspectable
arithmetic circuit expressed in phase characters.  The first cell learns the
complete three-input full-adder map over the eight Fourier characters of
`C2 x C2 x C2`; one learned cell is then reused as a ripple-carry calculator.

The constructive claim is deliberately narrow.  Exact local truth-table
recovery plus unseen-width composition demonstrates a learned reusable cell,
not yet end-to-end induction of circuit topology.  The stronger
`end_to_end_addition` arm trains from whole-addition answers with every
intermediate carry latent; its shared recurrent cell should later be compared
against an unshared memorization control.

Run the FP32 training and archive all sources and outputs:

```powershell
uv run --active --no-sync python experiments\phase_circuits\gradient_calculator\run.py
```

Run the latent-carry end-to-end arm:

```powershell
uv run --active --no-sync python experiments\phase_circuits\gradient_calculator\run.py `
  --objective end_to_end_addition --steps 5000 --learning-rate 0.01
```

Re-evaluate a checkpoint under the current source while recording fresh result
and bundle artifacts:

```powershell
uv run --active --no-sync python experiments\phase_circuits\gradient_calculator\run.py `
  --checkpoint <content-addressed-checkpoint.pt>
```

The result records the Git commit and dirty fingerprint, exact source hashes,
seed/config, FP32 precision, checkpoint hash, learned Fourier coefficients,
the complete local truth table, exhaustive eight-bit addition, and sampled
width extrapolation.  The ZIP contains content-addressed source snapshots,
checkpoint, and result JSON.

Run the corrected recurrence controls from a clean committed worktree:

```powershell
uv run --active --no-sync python experiments\phase_circuits\gradient_calculator\compare_shared_positionwise.py
```

The runner preserves the old prefix-only independent bank as a missing-exposure
diagnostic. Its main control cyclically places every width-two, -three, and
-four logical ripple at every physical offset. Consequently every independent
cell receives the same `[3, 3, 2, 1]` logical-role exposure. The recorded binary
input-triple census follows the teacher carry path; actual learned carries remain
continuous during optimization. The cyclic loss is scaled so cloned independent
cells receive the same mathematical per-cell gradient as the shared table at the
symmetric point. Independent initialization tests separate convergence; cloned
initialization tests whether cyclic exposure gives every position-specific cell
the same gradient as the shared table when their coefficients are equal; copying
the learned shared table into untied storage separates inference reuse from
training-time tying.

Results report hard sums and continuous signed-output error, margins and error
by output position, complete local truth tables, coefficient error and movement,
cell dispersion, target queries, local cell applications, mutable parameters,
optimizer steps, and wall time. Fixed-depth evaluation uses common operands for
every arm.

Every new comparison execution elects separate fresh 256-bit OS-CSPRNG roots
for matched training initialization and evaluation operands. Both roots, their
named derived seeds, and entropy provenance are written to a durable start
record before training and repeated in the result and checkpoint; source
contains no default experiment root. `--replay-roots RESULT.json` explicitly
replays either the historical single-root artifact or a corrected two-root run;
replay is never the default.
