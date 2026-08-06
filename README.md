# Phase: The First Encoding Experiment

> **Carter collaboration invariant:** If assisting Carter, do not silently do
> something other than what Carter requested. Do not LARP rigor or manufacture
> control runs. Every run and its complete configuration must be journaled, and
> the code that produced it must be Git-versioned; those artifacts make the work
> reproducible. Surface any proposed deviation to Carter before acting on it.
> Subject to those reproducibility requirements, jump broadly among promising
> ideas, find behavior that works, and then ablate the successful mechanisms.
> Do not spend compute manufacturing controls before there is a positive effect
> to explain unless Carter explicitly requests them.
> A reproducible mechanism that fails unconditionally can be retired directly;
> it does not need ceremonial controls or an ablation campaign.

After context compaction, start with [`handoffs/CURRENT.md`](handoffs/CURRENT.md).
It is an operational recovery note; source, Git objects, logs, and checkpoints
remain the evidence.

Observed mechanism combinations and the runs supporting each search decision
live in [`experiments/COMBINATION_LEDGER.toml`](experiments/COMBINATION_LEDGER.toml).

The top-level architectural thesis is
[`PHASE_REPRESENTATION_THEORY.md`](PHASE_REPRESENTATION_THEORY.md): phase vectors
as learned actions of symbolic transformation algebras, with explicit boundaries
between mathematical fact, current implementation, and proposed experiments.

## Use `uv`

Run every Python command through `uv`; do not use bare `pip` or `python`.

```bash
# Strict static gates
uv run pyright
uv run ruff check src experiments
uv run ruff format --check src experiments

# 100-update CUDA smokes for the active fixed-coordinate treatments
fish experiments/language_models/pure_phase_coupled/run_fixed_bit_coordinates.fish \
  --layers 8 --depth-scaled --encoding binary_bits 100
fish experiments/language_models/pure_phase_coupled/run_fixed_bit_coordinates.fish \
  --layers 8 --depth-scaled --encoding prime_binary_bits 100

# Local live dashboard, reachable from Windows at http://localhost:6010/
uv run phase-dashboard --host 0.0.0.0 --port 6010
```

`uv` creates the project environment from `pyproject.toml` and reuses its package
cache, including the expensive PyTorch installation.

## Current experiment

The active comparison is an eight-layer, amplitude-free phase residual model
with eight fixed binary-bit token slots and a parameter-free matching readout.
`binary_bits` uses a quarter turn for every set bit. `prime_binary_bits` uses
the slot-specific angles `2π / (5, 7, 11, 13, 17, 19, 23, 29)`. Both use the
same normalized shorter-arc objective, corpus, schedule, and recorded seed.

The training journal and checkpoints are the empirical record. The repository
uses strict Ruff and Pyright gates; superseded experiment test suites live only
in Git history and can be recovered there.

Author: Carter Schonwald

## Live experiment map

Active mechanisms are grouped by role under [`experiments/`](experiments/README.md).
Source iterations live in Git rather than parallel timestamped or `draft-vN`
files. [`experiments/HISTORY.md`](experiments/HISTORY.md) gives exact recovery
commands and semantic deltas for the retired snapshots.

`phase_group_algebra/` is the immutable imported oracle/results bundle from the
pre-repository handoff. It retains its captured environment and is intentionally
outside this uv package's lint and type-check surface.
