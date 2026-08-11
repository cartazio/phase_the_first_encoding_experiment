# Gradient-trained phase-circuit calculator

Author: Carter Schonwald

This experiment asks whether gradient descent can recover an inspectable
arithmetic circuit expressed in phase characters.  The first cell learns the
complete three-input full-adder map over the eight Fourier characters of
`C2 x C2 x C2`; one learned cell is then reused as a ripple-carry calculator.

The constructive claim is deliberately narrow.  Exact local truth-table
recovery plus unseen-width composition demonstrates a learned reusable cell,
not yet end-to-end induction of circuit topology.  The stronger follow-up will
train from whole-addition answers without local carry labels and compare a
shared recurrent cell against an unshared memorization control.

Run the FP32 training and archive all sources and outputs:

```powershell
uv run --active --no-sync python experiments\phase_circuits\gradient_calculator\run.py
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
