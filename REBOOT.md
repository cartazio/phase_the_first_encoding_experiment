# Reboot state

Author: Carter Schonwald

Updated: 2026-08-08 10:42 America/New_York

This is an operational continuation sheet, not authority. After restart, read
`CLANKER_HYGIENE.md` and this file completely, reload Carter's preferences and
critical-reading discipline, inspect live agents, and verify every claim below
against Git, code, processes, logs, and checkpoints before acting.

## Exact goal and continuation point

Run the ordinary non-phase Qwen3-style byte language model first for 1,000
updates on the current Math+SciFi corpus. The selected proposed shape is twelve
layers, residual width 352, eight query heads, two key/value heads, and SwiGLU
width 1179 (18,847,488 parameters under the current local block law). After that
run, return to the separate Prime phase-native treatments, replacing the
compact cosine matrix proposal with a sine-centered proposal before testing it.

Current continuation point: the partial Prime/FP16 work is preserved and pushed,
and the worktree is now on the clean vanilla-Qwen branch. Resolve the exact
meaning of “vanilla Qwen3” after surfacing the architecture cross-check, then
make the selected Qwen runner truthfully resumable, verify its corpus/config and
tiny GPU update, and launch the 1,000-update run.

## Carter's hard corrections

- **Qwen is not phasing.** The Qwen run uses ordinary learned byte embeddings,
  Euclidean matrices, Qwen3-style dense blocks, and an ordinary 256-way decoder.
  Phase-matrix treatments belong to the later Prime phase-native runs.
- **Native Windows only today.** Do not set up or invoke WSL/Linux. Use Windows
  Git, paths, `uv`, Python, CUDA, and process tooling.
- Preserve the partial state before changing tracks. Good compaction/reboot
  recovery is a prerequisite, not an afterthought.
- Do not silently add controls or change a requested treatment. Every run must
  be reproducible; explore promising treatments first and ablate what works.

## Decisions and evidence

- **Qwen first, phase afterward.** Carter explicitly corrected the execution
  order and rejected phase parameterization inside Qwen.
- **Use the existing proposed near-20M dimensions.** Carter accepted the
  L12/W352/I1179 shape rather than tuning the intermediate width to hit exactly
  20M. The parameter count was derived from the current local module law; verify
  it by instantiating the final model before launch.
- **Current corpus target is Math+SciFi.** Verified file size is 101,996,433
  bytes, with a TSV carrying train/val/test document spans.
- **The current Qwen runner is not reboot-safe.** Source inspection found
  checkpoint writing but no checkpoint load/resume path. Do not launch the
  requested run until save/load/continued-update behavior is exercised.

## Rejected approaches that must not silently return

- Do not put sine-phase, cosine-phase, or wrapped-linear matrix weights into the
  Qwen run.
- Do not call the Qwen run a comparison among three phase-matrix arms.
- Do not use WSL paths, WSL Python, or a Linux environment today.
- Do not resurrect TensorBoard as the active dashboard.
- Do not treat a synthetic batch-cap benchmark as the real end-to-end training
  throughput answer.
- Do not infer success from a checkpoint file that has never been loaded.

## Facts by epistemic status

### Verified

- Worktree: `C:\tmp\phase_prime_1k_worktree`.
- Branch: `carters_intern/qwen3-vanilla-18m-1k`.
- HEAD before this sheet update: `bf09fff`.
- Origin: `git@github.com:cartazio/phase_the_first_encoding_experiment.git`.
- `bf09fff` commits the local reboot/clanker protocol and README pointer.
- `c0e7484` preserves the unverified Prime/FP16/compact-matrix WIP on
  `carters_intern/fp16-compact-matrix-weights`; that branch is pushed to origin.
- One `git stash push --include-untracked` attempt exited 1 with no diagnostic;
  the working tree remained unchanged and no stash was created. Do not repeat
  it without a new diagnosis.
- The Qwen source currently provides L4/W352/I1179, L8/W256/I807,
  L12/W208/I667, and L12/W256/I807 presets. L12/W352/I1179 has not yet been
  added.
- No Qwen edit, GPU smoke, or training run has been launched in this continuation.
- Windows Torch reports `2.13.0+cu130`, source SHA `cf30153c...`, and CUDA
  availability. It is not built from Carter's fork SHA, but its installed
  `torch/_inductor/ir.py` contains Carter's exact noncontiguous-reshape layout
  freezing fix. The existing eager-vs-compiled gradient reproducer passed on
  the RTX 3060 after Ruff and Pyright passed.
- Corpus:
  `C:\tmp\phase_prime_1k_data\exact_training_corpora\gitenberg_math_scifi_v1.bin`
  is 101,996,433 bytes.
- Spans:
  `C:\tmp\phase_zoom_semantic_data_v1\gitenberg_math_scifi_semantic_spans_v1_20260807T222100NYC_3680046bce6d.tsv`
  begins with `split`, `start`, `end`, `document_id`, `source`, `encoding`, and
  `body_sha3_256`; the existing parser reads the first four columns.

### Agent-reported; surfaced to Carter, not authorized as decisions

- The Qwen cross-check reports that the local block law matches the main Qwen3
  ingredients: pre-RMSNorm residual blocks, bias-free GQA, per-head QK RMSNorm
  before RoPE, SwiGLU, final RMSNorm, RoPE base 1e6, and no residual scaling.
- It reports important deviations from released Qwen3: raw bytes and a 256-way
  head instead of BBPE, invented nano head geometry/depth, adjacent-pair RoPE
  layout, untied decoder, and a local training schedule. Its recommended precise
  label is “raw-byte nano causal LM with a Qwen3-style dense decoder backbone.”
- It reports that the current 1,000-step configuration would spend 500 updates
  warming up, which may dominate the short comparison. No schedule change is
  authorized from that report yet.
- Prior FP16/runtime audit agents reported checkpoint enum serialization,
  logarithmic checkpointing, precision, optimizer, and compact-map issues in the
  partial Prime branch. Their reports remain informational until Carter approves
  concrete fixes.

### Not done

- The clean vanilla-Qwen branch has not yet been pushed.
- L12/W352/I1179 is not a Qwen runner preset.
- Qwen resume/loading and intermediate checkpoint schedule are not implemented
  or tested.
- The exact run manifest, output paths, seed, and dashboard registration do not
  exist.
- No static gate, numerical smoke, CUDA smoke, or 1,000-update run has occurred.
- The later sine-centered Prime compact-matrix treatment is not implemented.

## Live subagents

- `qwen3_architecture_crosscheck`: completed, read-only; report summarized above.
- Other visible completed agents belong to earlier audits. Do not act from their
  findings without Carter's concrete authorization after surfacing the relevant
  report.
- At the time of this sheet, no subagent owns a write scope.

After reboot, inspect the live agent tree before trusting this section.

## Clarifying paths

- Hygiene: `C:\tmp\phase_prime_1k_worktree\CLANKER_HYGIENE.md`
- Current sheet: `C:\tmp\phase_prime_1k_worktree\REBOOT.md`
- Qwen model:
  `C:\tmp\phase_prime_1k_worktree\src\phase_the_first\qwen3_nano.py`
- Qwen runner:
  `C:\tmp\phase_prime_1k_worktree\experiments\language_models\qwen3_nano_depth\run.py`
- Partial compact matrix source:
  `C:\tmp\phase_prime_1k_worktree\src\phase_the_first\compact_matrix.py`
- Corpus and spans: paths in the verified section above.

## Admission gates

Before preserving the current WIP commit:

1. inspect exact status and diff;
2. stage only the intended partial-state paths;
3. inspect the cached diff/check/stat;
4. label the commit explicitly as unverified WIP;
5. push the named branch.

Before the vanilla-Qwen launch:

1. work from a branch that does not contain the partial phase semantics;
2. verify the instantiated parameter count and absence of phase modules;
3. verify corpus/span hashes and partition counts in the run metadata;
4. implement and exercise checkpoint save, load, and one continued update;
5. run Ruff check, Ruff format check on only the coherent Qwen changes, and
   strict Pyright;
6. run eager and compiled tiny CUDA updates and compare finite loss/gradients;
7. inspect the final command, seed, logging paths, and Git provenance with
   Carter before launching.

## First commands after restart

Run natively in PowerShell:

```powershell
Set-Location -LiteralPath 'C:\tmp\phase_prime_1k_worktree'
Get-Content -Raw -LiteralPath '.\CLANKER_HYGIENE.md'
Get-Content -Raw -LiteralPath '.\REBOOT.md'
git status --short --branch
git diff --check
git diff --stat
git diff -- README.md CLANKER_HYGIENE.md REBOOT.md
git log -5 --oneline --decorate
Get-Process | Where-Object { $_.ProcessName -match 'python|uv|git' }
```

Then inspect the live agent tree and verify the Qwen model/runner source before
making any edit. Do not invoke WSL.
