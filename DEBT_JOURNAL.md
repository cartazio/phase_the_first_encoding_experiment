# Debt Journal

Author: Carter Schonwald

Newest entries go first. Entries record evidenced implementation debt with its
consequence and an executable discharge condition. This is not a general TODO
list: speculative designs belong in `POSITIVE_IDEAS.md`, accepted laws in
`DESIGN_JOURNAL.md`, and measurements in `EXPERIMENT_JOURNAL.md`.

## 2026-08-08 — Extract one typed experiment runtime

PrimePhase and Qwen3 independently grew the same runtime machinery: durable
start provenance, compiled-build visibility, per-update measurements, buffered
publication, periodic validation, logarithmic checkpoints, restricted resume,
and detached UV launch. The duplication already produced concrete failures: a
launcher silently executed a frozen source snapshot instead of the repository,
checkpoint metadata could not pass its own `weights_only=True` loader, training
measurements and checkpoint cadence were conflated, and multiple launchers
bypassed UV with hard-coded Python executables.

Pay this debt by extracting a typed experiment-runtime library in which a model
supplies batch preparation, forward loss, evaluation, and model-specific
metadata while the library owns scheduling, journal publication, checkpointing,
resume, build activity, and runtime/source provenance. The debt is discharged
only when both PrimePhase and Qwen3 use the shared path and tests demonstrate:
every-step measurements survive buffered publication; validation and checkpoint
schedules vary independently; checkpoints round-trip under restricted loading;
and launch records identify Git state, source hashes, UV environment, Python,
Torch, CUDA, device, corpus, and prepared-input hashes. Commits `b24f682` and
`f760848` repair the immediate PrimePhase instances but do not complete the
extraction.
