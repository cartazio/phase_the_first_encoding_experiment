# Debt Journal

Author: Carter Schonwald

Newest entries go first. Entries record evidenced implementation debt with its
consequence and an executable discharge condition. This is not a general TODO
list: speculative designs belong in `POSITIVE_IDEAS.md`, accepted design decisions in
`DESIGN_JOURNAL.md`, and measurements in `EXPERIMENT_JOURNAL.md`.

## 2026-08-10 — CP1252 byte classifier mislabels UTF-8 corpora

Evidence: the class-run economics census of `phase_prose_corpus_v2`
(`results/class_run_packets/class_run_economics_corpusv2_v1_*.json`) shows
`0xE2` — the leading byte of UTF-8 punctuation such as curly quotes and em
dashes — among the top-ten "alphanumeric" run participants, because the corpus
is UTF-8 bytes read through the CP1252 class table. Multibyte characters
fragment into spurious letter+symbolic runs. Consequence: every consumer of
the CP1252 semantic classes on a UTF-8 corpus inherits systematically wrong
class labels — the prime model's byte-class phase lane, `semantic_structure`
run parsing, and any class-run tokenization. Discharge condition: either
declare corpora to be genuinely CP1252-encoded at harvest (transcoding UTF-8
sources), or make the classifier encoding-aware; then regenerate the semantic
index (its identity record includes the parser schema, so stale indexes are
already refused) and re-census the run statistics.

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
metadata while the library owns proposal ordering, journal publication, checkpointing,
resume, build activity, and runtime/source provenance. The debt is discharged
only when both PrimePhase and Qwen3 use the shared path and tests demonstrate:
every-step measurements survive buffered publication; validation and checkpoint
schedules vary independently; checkpoints round-trip under restricted loading;
and launch records identify Git state, source hashes, UV environment, Python,
Torch, CUDA, device, corpus, and prepared-input hashes. Commits `b24f682` and
`f760848` repair the immediate PrimePhase instances but do not complete the
extraction.
