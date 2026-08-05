# Phase: The First Encoding Experiment

## Use `uv`

Run every Python command through `uv`; do not use bare `pip`, `python`, or
`pytest`.

```bash
# Fast architecture and gradient smoke test
uv run --python 3.12 --with torch --with numpy \
  experiments/phase_token_transformer/evil_phase_scalar_hybrid_lm---draft-v1.py \
  --self-test

# Focused laws and tensor-contract tests
uv run --python 3.12 --with torch --with numpy --with pytest \
  pytest -q tests/test_phase_scalar_hybrid.py

# Opt-in CUDA/Inductor BF16 forward-and-backward regression
PHASE_CUDA_TESTS=1 uv run --python 3.12 --with torch --with numpy --with pytest \
  pytest -q tests/test_phase_scalar_hybrid.py \
  -k cuda_inductor_bfloat16_backward_is_viable

# Lint and formatting checks
uvx ruff check \
  experiments/phase_token_transformer/evil_phase_scalar_hybrid_lm---draft-v1.py \
  tests/test_phase_scalar_hybrid.py
uvx ruff format --check \
  experiments/phase_token_transformer/evil_phase_scalar_hybrid_lm---draft-v1.py \
  tests/test_phase_scalar_hybrid.py

# Default 10,000-update CUDA experiment
uv run --python 3.12 --with torch --with numpy \
  experiments/phase_token_transformer/evil_phase_scalar_hybrid_lm---draft-v1.py
```

`uv` caches environments and packages, so repeated runs reuse the expensive
PyTorch installation. To reuse an existing Python environment that already has
the desired CUDA build of PyTorch, replace `--python 3.12` with
`--python /path/to/that/python`.

## Current experiment

`phase_scalar_hybrid.v0` uses an amplitude-free residual split of 168 phase
coordinates and 88 ordinary scalar coordinates at the default width. Token,
sequence, provenance, and flag information enters through phase coordinates;
the scalar input bank begins at zero. This is experimental code, not yet a
claim of improved validation BPB.

Author: Carter Schonwald
