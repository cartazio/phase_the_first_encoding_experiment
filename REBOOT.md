# Reboot State

Author: Carter Schonwald

## Goal and continuation point

The 1,000-update pretrained-input micro-Qwen3 FP32 treatment is complete and
green. Continue from its durable journal and dashboard for comparisons or the
next explicitly authorized treatment; do not relaunch or alter its artifacts.

## Carter corrections

- Use UV always.
- Preserve work in descriptively named branches and atomic commits; no data may
  evaporate.
- Read the repository files and notes rather than inventing state.
- Bullshit is banned: experimental claims require code, hashes, processes, or
  measurements.
- Prefer FP32 for this run if it fits; the micro model is small enough.

## Verified state

- Active branch: `carters_intern/qwen3-pretrained-embedding-1k`.
- PrimePhase debt was preserved in commits `b24f682` and `f760848`.
- Runtime-library debt was recorded in commit `48d4a47`.
- Repository continuity files were preserved in commit `8acf0fa`.
- The wrapped-linear FP32 run completed 1,000 updates before Qwen integration.
- Pinned environment:
  `C:\tmp\phase_prime_1k_worktree\.venv`; Torch
  `2.14.0a0+gitb1b3de0`, CUDA 13.3, Git `b1b3de07761d51bdaedde6ecb192761e40712cff`.
- `uv run --active --no-sync` selects that pinned environment without replacing
  it.
- Hugging Face Hub 0.36.2, safetensors 0.8.0, and Transformers 4.57.6 are
  installed in the pinned environment.
- Integrated source originated from the preserved worktree
  `C:\tmp\phase_prime_1k_worktree`, branch
  `carters_intern/qwen3-three-inputs-1k`, HEAD `ac975fc`; the original worktree
  remains unchanged.
- Prepared-input manifest SHA3-256:
  `df34f39c0d1093445174a94ae84e21569ff9682ca0469c96d4c2d1793f2e81b8`.
- Accepted run:
  `qwen3_nano_pretrained_embedding_math_scifi_l12_w352_i1179_1k_seed5024853525237355514__2026-08-08_19-10-49_NYC`.
- It completed step 1,000 in 299.77 seconds wall time with terminal BPB 1.8290
  train, 1.9414 IID validation, and 1.8039 OOD validation.
- Dashboard: `http://127.0.0.1:6014/`; the accepted run is indexed complete
  with zero parse errors. Commits `6398c25` and `67b52b3` add its launcher and
  NDJSON journal compatibility.

## Decisions and evidence

- Run the pretrained-input treatment, not the raw-byte arm. The implemented
  path compacts active Qwen source token IDs, stores selected frozen embedding
  rows, projects 1,024 dimensions to width 352, and trains a fresh nano
  backbone and untied decoder.
- Use full FP32. It removes precision as a confound and should fit the RTX 3060
  at this model scale.
- Record measurements every update, publish approximately every two seconds,
  validate every 25 updates, and schedule checkpoints independently on the
  logarithmic grid.
- Generated corpus/token/embedding artifacts remain data, not Git source.

## Rejected approaches

- Do not execute the experiment from a frozen `runs/source_snapshots` tree.
- Do not invoke a hard-coded Python executable directly; invoke through UV.
- Do not launch the existing byte-only Qwen launcher.
- Do not conflate measurement, validation, and checkpoint cadence.
- Do not deserialize arbitrary checkpoint pickle code.

## Remaining explicit debt

- Generated prepared-input directories remain deliberately untracked data:
  `data/phase_prime_inputs_v1/` and `data/qwen3_pretrained_inputs_v1/`.
- The shared typed experiment-runtime extraction remains open in
  `DEBT_JOURNAL.md`.
- Not all local branches are pushed. Do not claim otherwise; push only after
  Carter explicitly requests that Git operation.

## Admission gate

The accepted run passed every gate: prepared manifest hashes verified; source
and launcher were committed; UV selected the pinned patched Torch/CUDA runtime;
the FP32 eager/compiled loss-gradient comparison passed; all 1,000 measurements
and terminal validations were finite; and the dashboard indexes the NDJSON
journal without parse errors.

## First commands after restart

```text
git status --short --branch
git log -6 --oneline --decorate
uv run ruff check <changed Qwen paths>
uv run pyright <changed Qwen paths>
nvidia-smi
```
