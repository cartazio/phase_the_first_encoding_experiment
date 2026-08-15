# Frozen full-adder arguments in a deeper multiplication fold

Author: Carter Schonwald

This is the deliberately less-fancy composition test. It does not ask a model
to learn multiplication, the fold, shifts, gates, or control flow. It takes the
five frozen full-adder circuit banks from each of four verified calculator runs
and supplies them as arguments to a fixed nested shift-add fold:

- the inner fold is `2w`-position ripple-carry addition;
- the outer fold applies one conditional shifted addend per multiplier bit;
- the learned object is only the Fourier coefficient table used by each inner
  full-adder application.

The panel is exhaustive at operand widths 1 through 6, then uses 4,096 paired
operands from a fresh evaluation root at widths 8, 12, and 15. Thus the longest
execution has outer depth 15 and inner depth 30. All five model arms and all four
source checkpoints see exactly the same sampled operand panels.

Run one fresh-root evaluation from a clean committed worktree:

```powershell
.venv\Scripts\python.exe experiments\phase_circuits\fold_multiplication\run.py
```

The runner logs the OS-CSPRNG evaluation root to an individual content-addressed
start record before loading checkpoints or constructing operand panels. Training
and initialization roots belong to the frozen source runs and remain separately
recorded in their verified nested bundles. No training occurs here.

Verify a result and regenerate every multiplication measurement from the bundled
source checkpoints:

```powershell
.venv\Scripts\python.exe experiments\phase_circuits\fold_multiplication\verify.py `
  <result.json> <bundle.zip>
```

The result supports attribution at the first wrong outer-fold state and product
bit. It can distinguish successful frozen arguments in supplied deeper structure
from a fixed bank whose required positions were never learned. It cannot support
a claim that multiplication structure was learned.
