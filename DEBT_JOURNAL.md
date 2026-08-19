# Debt Journal

Author: Carter Schonwald

Newest entries go first. Entries record evidenced implementation debt with its
consequence and an executable discharge condition. This is not a general TODO
list: speculative designs belong in `POSITIVE_IDEAS.md`, accepted design decisions in
`DESIGN_JOURNAL.md`, and measurements in `EXPERIMENT_JOURNAL.md`.

## 2026-08-16 — Active runners still bypass the shared evidence boundary

The GF257 v2 vertical slice now uses shared Git/source identity, artifact I/O,
toolchain admission, and bundled-source replay, but repository search still
finds independent hash, atomic-write, artifact-name, and ZIP implementations in
the Fourier, gradient-calculator, typed-recovery, fold-multiplication, and other
runners. Legacy LM trainers also retain distinct continuation formats. A new
launch through any unmigrated entrypoint can therefore omit current Git/source
closure, dependency admission, or history-stable replay even though the common
primitives exist.

Discharge this debt by classifying entrypoints as active or historical, making
historical launchers fail closed, and porting each active runner to the shared
boundary. Snapshot-only instruments must prove exact or declared-tolerance
replay from bundled source. Resume trainers must additionally bind corpus,
sampler, semantic-index, optimizer/RNG state, parent checkpoint, producer Git,
and current resume-execution Git. Do not preserve old APIs or checkpoint layouts
merely for compatibility.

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
