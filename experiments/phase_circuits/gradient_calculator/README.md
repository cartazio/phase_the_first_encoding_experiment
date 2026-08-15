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

Run the matched topology control from a clean committed worktree:

```powershell
uv run --active --no-sync python experiments\phase_circuits\gradient_calculator\compare_shared_positionwise.py
```

This trains the shared recurrent cell and an independent cell per bit position
on identical whole-addition panels at widths two through four. Both arms use
the same latent scalar carry, two outputs per bit, optimizer configuration,
initialization seed, and evaluation pairs. Their intentional difference is
coefficient tying and therefore parameter count; results report trained-width
fit separately from unseen-position generalization.

Every new comparison execution elects separate fresh 256-bit OS-CSPRNG roots
for matched training/initialization and evaluation operands. Both roots, their
named derived seeds, and entropy provenance are written to a durable start
record before training and repeated in the result and checkpoint; source
contains no default experiment root.
