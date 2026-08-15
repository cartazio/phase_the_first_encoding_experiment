# Typed six-of-64 program recovery

Author: Carter Schonwald

This experiment compares a physically sparse typed-atom controller with a dense
typed supernet, radial group shrinkage, random birth/death, scalar-coordinate
CML, and an exactly 128-real-scalar recurrent MLP. The common teacher composes
six legal atoms selected from a 64-atom typed dictionary. Eight illegal
signature sentinels remain outside the legal dictionary and diagnose untyped
scalar selection.

The physical typed implementation is paired-real float64. A same-budget native
complex parameter view separately proves representation parity. The corrected
runner trains only on noisy endpoints at depths one through eight. Sparse swap
admission uses a separate clean panel; reported depth-one-through-eight results
use an untouched test panel. Fixed-depth 64 and 128 evaluations reuse the same
initial-state panel so depth growth is paired. Normalized error accompanies raw
MSE because a contractive teacher makes raw long-depth errors alone misleading.

Every sparse event forks identical model and Adam state into incumbent and
candidate branches. Both branches receive the same training dataset and number
of updates. A rejected swap retains the trained incumbent branch; an accepted
swap retains the trained candidate branch. Birth gradients are evaluated in
the one-for-one replacement context, and typed and random controllers both
remember rejected swaps. Results distinguish retained updates from total
branch updates and count candidate blocks, per-example birth VJPs, deletion
interventions, target queries, and target exposures.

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

Verify an individual result/checkpoint and its source-union-output bundle:

```powershell
uv run --active --no-sync python experiments/program_recovery/typed_six_of_64/verify.py RESULT.json BUNDLE.zip
```

The verifier independently rehashes every artifact, restricted-loads the
checkpoint, checks ZIP integrity and member bytes, validates all named roots,
and proves that the pre-training start record agrees with the terminal result.
