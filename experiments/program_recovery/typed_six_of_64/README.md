# Typed six-of-64 program recovery

Author: Carter Schonwald

This experiment compares a physically sparse typed-atom controller with a dense
typed supernet, radial group shrinkage, random birth/death, scalar-coordinate
CML, and an exactly 128-real-scalar recurrent MLP. The common teacher composes
six legal atoms selected from a 64-atom typed dictionary. Eight illegal
signature sentinels remain outside the legal dictionary and diagnose untyped
scalar selection.

The physical typed implementation is paired-real float64. A same-budget native
complex parameter view separately proves representation parity. The exploratory
runner trains only on noisy endpoints at depths one through eight and evaluates
clean endpoints through fixed depths 64 and 128. It reports normalized error as
well as raw MSE because a contractive teacher makes raw long-depth errors alone
misleading.

Every new execution elects and logs distinct 256-bit OS-CSPRNG roots for the
dictionary, training/validation/probe/evaluation data, model initialization,
initial support, each controller, and diagnostics. The start record is durable
before dataset construction or training. A prior record may be passed through
`--replay-roots`; replay is explicit and is never the default.

Run from a clean tracked worktree:

```powershell
uv run --active --no-sync python experiments/program_recovery/typed_six_of_64/run.py
```

The default is exploratory calibration, not confirmatory evidence. Results,
restricted-load checkpoints, and source-union-output bundles are written under
`runs/typed_program_recovery/` with content-addressed names.

Exploratory controller-event and group-shrinkage settings are explicit CLI
axes, for example `--sparse-events 12 --group-shrinkage 0.01`; every invocation
still records its complete configuration and elects fresh roots unless replay
is explicitly requested.

The typed atom controller makes a family ineligible for a declared number of
proposal events after one of its swaps fails probation. The six-slot
calibration uses `--typed-rejection-cooldown-events 5`, giving all other slots
an opportunity before retrying that family. This scheduling state does not
change the uniformly random proposal control.

Verify an individual result/checkpoint and its source-union-output bundle:

```powershell
uv run --active --no-sync python experiments/program_recovery/typed_six_of_64/verify.py RESULT.json BUNDLE.zip
```

The verifier independently rehashes every artifact, restricted-loads the
checkpoint, checks ZIP integrity and member bytes, validates all named roots,
and proves that the pre-training start record agrees with the terminal result.
