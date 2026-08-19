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

## Project objective

This repository studies how to increase the **usable information density of an
LLM-type model**. Phase-valued state, compact operators, structured recurrence,
group actions, typed composition, and richer carriers are candidate mechanisms,
not the objective themselves.

An information-density claim must name its numerator and denominator. The
primary behavioral target is decent held-out bits per byte together with highly
coherent completions; either one without the other is insufficient. Exact
reconstruction and compositional probes diagnose candidate mechanisms, while
representational cardinality alone does not count. The denominator may be
parameters, parameter bytes, activation/state bytes, memory traffic, or compute,
but it must remain fixed across the comparison and include any decoder, routing,
or transfer cost that the treatment requires.

After context compaction, start with [`handoffs/CURRENT.md`](handoffs/CURRENT.md).
It is an operational recovery note; source, Git objects, logs, and checkpoints
remain the evidence.

All technical prose, identifiers, schemas, tests, logs, and result summaries
follow [`writing_requirements.md`](writing_requirements.md): define claim-bearing
terms in the document or through exact external references, then state each
computation, comparison, sample, state transition, and claim boundary without
requiring readers to guess what a coined label means.

The stable, newest-first project journals are:

- [`POSITIVE_IDEAS.md`](POSITIVE_IDEAS.md) for promising mechanisms not yet
  established;
- [`DESIGN_JOURNAL.md`](DESIGN_JOURNAL.md) for explicit representation and
  architecture definitions;
- [`EXPERIMENT_JOURNAL.md`](EXPERIMENT_JOURNAL.md) for runs that actually
  occurred and their observed outcomes.

Keep each journal entry to one to three paragraphs. Longer treatments live in
timestamped, content-addressed files under `notes/`; journals retain stable,
descriptive links to them.

The active implementation contract is
[Fresh Prime Phase-Coordinate Model](notes/fresh_prime_phase_coordinate_model_v4_20260807T161059NYC_0e572f64474b.md).
It specifies a newly initialized 11-layer model. Exact byte identity, two
document-structure coordinates, and one four-way class-run fact inherited by
each byte from its containing Unicode grapheme directly initialize mutable
phase lanes. Exact context-window position is supplied
separately to every block. The model predicts only the next byte through one
joint 256-way categorical distribution; coordinate readouts remain future experiments.
The older checkpoint-compatible treatment is historical, not the active build.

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

The latest complete language-model run is the eight-layer, width-256,
amplitude-free phase-residual model trained on the 11.45 GB full-Gitenberg
snapshot. It retains centered orthogonal byte-bit input rays but replaces the
earlier independent-bit readout with a nonfactorized categorical score over all
256 byte arrangements.

At 200,000 updates / 1.6384 billion target bytes it reached 2.599 train BPB,
2.760 IID validation BPB, and 2.751 held-book validation BPB, representing
0.16885 effective corpus passes. Validation was still improving at the end,
while the cosine learning-rate schedule had reached its floor. This is a
positive working construction, not evidence of superiority to every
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
