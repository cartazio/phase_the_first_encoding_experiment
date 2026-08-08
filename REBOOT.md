# Reboot State

Author: Carter Schonwald

## Goal and continuation point

Stand up and launch the 1,000-update micro-Qwen3 treatment on the existing
Math+SciFi corpus using the pretrained `Qwen/Qwen3-0.6B-Base` tokenizer and a
frozen selected subset of its input-embedding rows. Continue by validating the
integrated Qwen files, committing them, preparing the content-addressed token
manifest and embedding subset, smoking the FP32 compiled treatment, and then
launching it with durable logs.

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

## Not done

- Static checks after the FP32/cadence edits.
- Commit of the integrated Qwen source and launcher.
- Download/verification of the exact Qwen model revision and embedding shard.
- Prepared token manifest under `data/qwen3_pretrained_inputs_v1`.
- FP32 eager/compiled smoke and full 1K launch.

## Admission gate

A Qwen run counts only after the manifest hashes verify; source and launcher are
committed; UV reports the pinned patched Torch/CUDA runtime; eager/compiled
forward-loss-gradient agreement passes in FP32; the detached compiled process
emits a start record and first finite measurement; and its dashboard/log path is
reported.

## First commands after restart

```text
git status --short --branch
git log -6 --oneline --decorate
uv run ruff check <changed Qwen paths>
uv run pyright <changed Qwen paths>
nvidia-smi
```
