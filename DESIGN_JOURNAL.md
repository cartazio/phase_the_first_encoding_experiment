# Design Journal

Author: Carter Schonwald

Newest entries go first. Entries describe proposed or accepted design laws,
not measurements. Keep each entry to one to three paragraphs; longer designs
belong in timestamped, content-addressed files under `notes/`, referenced here
by a stable descriptive link.

## 2026-08-07 — Train coordinate lookup inside the prefix

Represent prefix elements as byte-plus-rational-coordinate records. A training
example may then append a coordinate query whose requested completion is the
byte or span already stored at that position in the prefix. The query target is
looked up from observed context; it is not a requested generation length.

Sample query positions throughout each prefix and score exact returned content.
This directly trains whether the coordinate representation supports addressing,
routing, and copying. The first treatment uses only causal coordinate fields;
normalization by the eventual size of an unfinished inner unit is excluded
because it would disclose that unit's target size.

## 2026-08-07 — First causal hierarchy uses completed-boundary counters

The checkpoint-compatible first treatment should omit within-word progress and
any normalization by a word's eventual length. It carries coarser prefix state:
completed words since the current sentence boundary and completed sentences
since the current paragraph boundary. Counters increment only after the
corresponding delimiter has appeared, so every coordinate is reconstructible
from the observed byte prefix during both training and generation.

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

The autoregressive path may use only coordinates calculable from the source
prefix. Normalizing by the eventual number of characters, words, or sentences
in an unfinished parent would leak future boundaries and is therefore excluded
from model input. Candidate smooth rational maps must depend only on elapsed
ordinal and fixed declared scales; completed-parent normalization remains an
offline diagnostic or a coordinate-prediction target. For checkpoint-compatible
work, literal prediction remains byte-level and Unicode-derived coordinates are
broadcast onto constituent UTF-8 bytes. The concrete follow-up is tracked in
[Positive Ideas](POSITIVE_IDEAS.md).
