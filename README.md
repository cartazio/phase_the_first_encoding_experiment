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

Corpus acquisition, measured scale, rolling-overlap cleanup, and split semantics
live in [`CORPORA.md`](CORPORA.md).

The top-level architectural thesis is
[`PHASE_REPRESENTATION_THEORY.md`](PHASE_REPRESENTATION_THEORY.md): phase vectors
as learned actions of symbolic transformation algebras, with explicit boundaries
between mathematical fact, current implementation, and proposed experiments.

The residual-layout and typed-dataflow design is
[`PHASE_NAMESPACE_STATE.md`](PHASE_NAMESPACE_STATE.md): logical phase state as a
schema-indexed record of coordinate arrays, normally lowered to one packed tensor
with explicit field geometry, lifetime, readout roles, and operator paths.

## Use `uv`

Run every Python command through `uv`; do not use bare `pip` or `python`.

```bash
# Strict static gates
uv run pyright
uv run ruff check src experiments
uv run ruff format --check src experiments

# Executable corpus checks
uv run phase-overlap-index smoke
uv run phase-gitenberg-full census

# Local live dashboard, reachable from Windows at http://localhost:6010/
uv run phase-dashboard --host 0.0.0.0 --port 6010
```

`uv` creates the project environment from `pyproject.toml` and reuses its package
cache, including the expensive PyTorch installation.

## Current observed result

The latest complete language-model run is the eight-layer, amplitude-free,
depth-scaled phase residual model with centered orthogonal byte-bit rays and a
disjoint neutral output bank. Its squared ray projections define an intrinsic
normalized byte distribution, trained by byte negative log likelihood.

At 10,000 updates / 81.92 million targets it reached 3.461 train BPB, 3.729 IID
validation BPB, and 3.603 held-book validation BPB. IID exact-byte accuracy was
0.396 and IID bit error was 0.162. All validation traces were still improving;
this is a positive working construction, not evidence of superiority to every
real-valued alternative.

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
