# Design Journal

Author: Carter Schonwald

Newest entries go first. Entries describe proposed or accepted design laws,
not measurements. Keep each entry to one to three paragraphs; longer designs
belong in timestamped, content-addressed files under `notes/`, referenced here
by a stable descriptive link.

## 2026-08-07 — Keep word position within sentence

The first semantic-coordinate treatment omits character-within-word progress
but retains word position within the current sentence. Expose the causal word
ordinal and, when sentence-size intent is present, its rational progress against
the intended sentence extent; adjacent sine and cosine mappings may replicate
that interval coordinate for the exploratory feature panel.

Training may derive sentence extent as the conditioning intent attached to a
source example. Generation must receive that intent from the request or a
model-generated plan. Sentence-within-paragraph and response-level coordinates
remain coarser accompanying fields.

## 2026-08-07 — Train coordinate lookup inside the prefix

Represent prefix elements as byte-plus-rational-coordinate records. A training
example may then append a coordinate query whose requested completion is the
byte or span already stored at that position in the prefix. The query target is
looked up from observed context; it is not a requested generation length.

Sample query positions throughout each prefix and score exact returned content.
This directly trains whether the coordinate representation supports addressing,
routing, and copying. The first treatment uses only causal coordinate fields;
size intent is a separate conditioning field rather than something inferred
silently from retrospective source normalization.

## 2026-08-07 — First causal hierarchy uses completed-boundary counters

The checkpoint-compatible first treatment should omit character-within-word
progress and any normalization by a word's eventual character length. It
carries coarser prefix state: completed words since the current sentence
boundary and completed sentences since the current paragraph boundary. Counters
increment only after the corresponding delimiter has appeared, so every causal
progress coordinate is reconstructible from the observed byte prefix during
both training and generation.

Each counter may be exposed through several fixed rational maps together with
adjacent sine and cosine replicas. Coordinate-addressed lookup is a separate
training task recorded in [Positive Ideas](POSITIVE_IDEAS.md), not an assumption
of this causal input adapter.

## 2026-08-07 — Separate literal-byte identity from semantic source position

The current model's document ordinal and within-document byte offset are not a
semantic document hierarchy. The first useful source-geometry layer should be a
typed product of exact rational coordinates: character-within-word,
word-within-sentence, and sentence-within-paragraph. Convert those rationals to
phase observations only at the model boundary, while retaining the interval
coordinate itself beside derived sine and cosine mappings.

The unconditioned autoregressive path may use only coordinates calculable from
the source prefix. An intent-conditioned path may additionally receive desired
sentence or response extent, provided the same field is supplied by the request
or a model-generated plan at inference. Candidate smooth rational maps for
causal progress depend only on elapsed ordinal and fixed declared scales. For
checkpoint-compatible work, literal prediction remains byte-level and
Unicode-derived coordinates are broadcast onto constituent UTF-8 bytes. The
concrete follow-up is tracked in [Positive Ideas](POSITIVE_IDEAS.md).
