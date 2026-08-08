# Phase-the-first session reboot

Author: Carter Schonwald  
Recorded: 2026-08-08 13:19:59 America/New_York

This is an operational snapshot, not authority. Verify Git state, processes,
files, and dependency versions before acting.

## Immediate truth

- No model training has started.
- No Qwen journal or checkpoint was produced.
- The active Qwen implementation is in the linked worktree
  `C:\tmp\phase_prime_1k_worktree` on branch
  `carters_intern/qwen3-three-inputs-1k` at HEAD `ac975fc`.
- That worktree is intentionally dirty WIP. Do not reset, clean, or replace it.
- Its `.venv` currently has no installed `torch`; importing Torch raises
  `ModuleNotFoundError`.
- The native patched-Torch build was compiling successfully at eight jobs and
  reached 1,958 completed object files / 12.09 GiB at 13:14:37, but the owning
  tool cell was interrupted. Compiler/uv processes are now gone. Build objects
  remain in uv's source checkout and may be reusable.
- The phase dashboard responded successfully at `http://localhost:6010/`, read
  `C:\tmp\phase_1k_bakeoff_logs`, and reported zero runs. Recheck it because
  the process belongs to the preceding task.

## Do this first

Use native Windows, not WSL. Work in:

```text
C:\tmp\phase_prime_1k_worktree
```

The worktree's `pyproject.toml` was edited after the last lock, adding direct
dependencies that were already transitive (`huggingface-hub` and
`safetensors`). Therefore:

1. Run `uv lock` to refresh `uv.lock`.
2. Parser-check `scripts/sync_native_windows.ps1` if it changed.
3. Run `& .\scripts\sync_native_windows.ps1 -Jobs 8` and let it finish. This
   enters the MSVC environment, caps compiler/math parallelism at eight, and
   runs `uv sync --locked`.
4. Verify the installed Torch before training:

   ```powershell
   uv run --no-sync python -c "import torch; print(torch.__version__, torch.version.git_version, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name())"
   ```

   The source pin must be Carter's fork commit
   `b1b3de07761d51bdaedde6ecb192761e40712cff`, not upstream Torch and not the
   CPU-only environment in the canonical root.
5. Run strict Pyright, Ruff check, Ruff format check, and `git diff --check`.
   Ruff was green before the final dependency edit; Pyright has not yet been
   run on this WIP.
6. Review and commit the Qwen WIP with native Git.
7. Launch the actual 1,000-step raw-byte run directly. Carter explicitly said
   to skip smoke runs and fall back only on an observed failure.

Do not repeat the failed shortcut `uv run --no-sync` before synchronization.
It cannot finish the environment. The first launch attempt failed because the
editable package was not installed; a direct-Python attempt produced no
artifact and the environment still lacks Torch.

## Qwen WIP

Modified/untracked paths in the Qwen worktree:

```text
M  pyproject.toml
M  src/phase_the_first/qwen3_nano.py
?? experiments/corpora/qwen_tokens/
?? experiments/language_models/qwen3_inputs/
?? scripts/
?? src/phase_the_first/corpora/qwen_tokens.py
?? src/phase_the_first/qwen3_training.py
?? src/phase_the_first/token_corpus.py
```

Implemented treatment matrix:

1. Fresh 256-row raw-byte embedding with a Qwen3-style nano backbone.
2. Qwen-tokenized corpus with selected, frozen input rows from
   `Qwen/Qwen3-0.6B-Base`, projected from 1,024 to 352; the output decoder is a
   fresh active-vocabulary classifier.

Shared backbone: 12 layers, width 352, 8 query heads, 2 KV heads, SwiGLU width
1,179, approximately 18.85M backbone parameters. Training uses FP16, fused
AdamW, gradient clipping at 1, and a 10-update linear warmup followed by cosine
decay from `3e-4` to `3e-5`.

The pretrained-token treatment still measures original CP1252 source bytes.
Tokenizer tokens are model-facing segmentation only. Offset accounting assigns
each token the newly covered source bytes; overlapping continuation pieces can
own zero new bytes while their NLL still counts. The preparer asserts CP1252,
body round-trip, and exact per-document byte coverage.

The raw-byte run was intended to use:

```text
corpus:
C:\Users\carte\Documents\training_data_generated\training_corpora\gitenberg_math_scifi_v1.bin

spans:
C:\Users\carte\Documents\training_data_generated\training_corpora\gitenberg_math_scifi_semantic_spans_v1_20260807T222100NYC_3680046bce6d.tsv

logs:
C:\tmp\phase_1k_bakeoff_logs

checkpoints:
C:\tmp\phase_1k_bakeoff_checkpoints
```

Generate a fresh human-readable NYC timestamp in the run name. Seed is
`5024853525237355514`; use 1,000 steps, batch 256, sequence 64, eight evaluation
batches, and validation every 250 steps. Do not reuse the failed 13:15 name if
an empty file unexpectedly appears; the verified log directory was empty.

While the raw-byte run occupies the GPU, prepare the pretrained-token corpus in
the generated-data sibling (not inside the `training_data` code repository),
then launch the pretrained-input 1,000-step treatment after the byte run.

## Data repair verified this session

The corpus and spans were copied, not moved, from the old temporary locations
into `Documents\training_data_generated\training_corpora`. Sources remain.

- Corpus size: 101,996,433 bytes.
- Corpus source/destination SHA-256:
  `263EFA7AB5FC26FCEC677BAA3CF7AA7A4AD5B432CC974099E313C330F7F56488`.
- Spans size: 110,021 bytes.
- Spans source/destination SHA-256:
  `44EBF9C5FBA0814EC063D5CC91B41D04894BF18A4F72E494D73D994B346F77FA`.

The training-data README's stated generated-data sibling was checked against
the filesystem. The tokenized Qwen corpus has not been created or downloaded.

## Full requested 1k matrix after the two Qwen runs

3. PrimePhase Euclidean matrices.
4. PrimePhase sine-centered circular matrices.
5. PrimePhase wrapped-linear circular matrices.

The exact Prime implementation base is commit `c0e7484`. Euclidean and
wrapped-linear exist there; sine-centered still needs implementation. Do not
substitute the superseded cosine treatment. Keep one GPU trainer at a time.

## Separate worktrees and side threads

The canonical root
`C:\Users\carte\Documents\carter_code_science\phase_the_first_transformer`
is a different dirty worktree on `carters_intern/cpu-budget-8`. Its CPU-budget,
Inductor probes, `pyproject.toml`, and `handoffs/CURRENT.md` changes are separate
WIP. Do not fold them into the Qwen commit or clean them.

Snake Skin work completed separately in
`C:\Users\carte\Documents\carter_code_science\snake_skin_bytecode`, branch
`carters_intern/phase-first-ingestion`, commit `05d6959`; it was clean and not
pushed at last verification. The requested `phunctional_phase` Haskell/Lean
sibling has not been created.

