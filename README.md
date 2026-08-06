# Phase: The First Encoding Experiment

After context compaction, start with [`handoffs/CURRENT.md`](handoffs/CURRENT.md).
It is an operational recovery note; source, Git objects, logs, and checkpoints
remain the evidence.

The top-level architectural thesis is
[`PHASE_REPRESENTATION_THEORY.md`](PHASE_REPRESENTATION_THEORY.md): phase vectors
as learned actions of symbolic transformation algebras, with explicit boundaries
between mathematical fact, current implementation, and proposed experiments.

## Use `uv`

Run every Python command through `uv`; do not use bare `pip`, `python`, or
`pytest`.

```bash
# Fast architecture and gradient smoke test
uv run phase-the-first --self-test

# Focused laws and tensor-contract tests
uv run pytest -q tests/test_phase_scalar_hybrid.py

# Coupled phase-steered real attention laws
uv run pytest -q tests/test_coupled_attention.py

# All live experiment laws
uv run pytest -q

# Opt-in CUDA/Inductor BF16 forward-and-backward regression
PHASE_CUDA_TESTS=1 uv run pytest -q tests/test_phase_scalar_hybrid.py \
  -k cuda_inductor_bfloat16_backward_is_viable

# Static and formatting checks
uv run pyright
uv run ruff check
uv run ruff format --check

# Default 10,000-update CUDA experiment
uv run phase-the-first

# Local live dashboard (open http://127.0.0.1:6006)
uv run tensorboard --logdir runs --host 0.0.0.0 --port 6006
```

`uv` creates the project environment from `pyproject.toml` and reuses its package
cache, including the expensive PyTorch installation.

## Current experiment

`phase_scalar_hybrid.v0` uses an amplitude-free residual split of 168 phase
coordinates and 88 ordinary scalar coordinates at the default width. Token,
sequence, provenance, and flag information enters through phase coordinates;
the scalar input bank begins at zero. This is experimental code, not yet a
claim of improved validation BPB.

The library also contains the opt-in
`coupled_phase_scalar_attention.v0` component.  It phase-orients real values,
projects their routed sums into receiver-local frames, and mixes phase-routed
and real-routed aggregates through four typed output maps.  It is intentionally
not wired into the v0 model key or its checkpoints.

Author: Carter Schonwald

## Live experiment map

Active mechanisms are grouped by role under [`experiments/`](experiments/README.md).
Source iterations live in Git rather than parallel timestamped or `draft-vN`
files. [`experiments/HISTORY.md`](experiments/HISTORY.md) gives exact recovery
commands and semantic deltas for the retired snapshots.

`phase_group_algebra/` is the immutable imported oracle/results bundle from the
pre-repository handoff. It retains its captured environment and is intentionally
outside this uv package's lint and type-check surface.
