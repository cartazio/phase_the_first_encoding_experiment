# Design Journal

Author: Carter Schonwald

Newest entries go first. Entries describe proposed or accepted design laws,
not measurements. Keep each entry to one to three paragraphs; longer designs
belong in timestamped, content-addressed files under `notes/`, referenced here
by a stable descriptive link.

## 2026-08-07 — Hierarchy ratios are soft signals

The model consumes each hierarchy coordinate only as a value `q` in the open
unit interval. Although corpus preparation may construct `q` from a rational
formula such as `(i + 1) / (k + 2)`, the representation does not preserve an
unreduced numerator/denominator pair and does not promise exact recovery of
unit size. The coordinate supplies graded placement and completion pressure:
larger values suggest that the active word, sentence, paragraph, or response is
closer to completion.

## 2026-08-07 — Keep word position within sentence

The first semantic-coordinate treatment omits character-within-word progress
but retains word position within the current sentence. Expose that position as
one soft open-interval coordinate. Source sentence length shapes its training
trajectory, but neither sentence length nor the generating rational's
denominator is represented as a separate exact field.

Generation predicts and feeds back the next soft hierarchy value.
Sentence-within-paragraph and response-level progress remain coarser
accompanying fields. Explicit sine and cosine replicas are postponed.

## 2026-08-07 — Train coordinate lookup inside the prefix

Represent prefix elements as byte-plus-rational-coordinate records. A training
example may then append a coordinate query whose requested completion is the
byte or span already stored at that position in the prefix. The query target is
looked up from observed context; it is not a requested generation length.

Sample query positions throughout each prefix and score exact returned content.
This directly trains whether the coordinate representation supports addressing,
routing, and copying. The first treatment uses only causal coordinate fields;
soft completion progress is a separate signal rather than part of the lookup
address itself.

## 2026-08-07 — First causal hierarchy uses completed-boundary counters

The checkpoint-compatible first treatment should omit character-within-word
progress and any normalization by a word's eventual character length. It
carries coarser prefix state: completed words since the current sentence
boundary and completed sentences since the current paragraph boundary. Counters
increment only after the corresponding delimiter has appeared, so every causal
progress coordinate is reconstructible from the observed byte prefix during
both training and generation.

Each counter is exposed first through one raw open-interval coordinate.
Coordinate-addressed lookup is a separate training task recorded in
[Positive Ideas](POSITIVE_IDEAS.md), not an assumption of this causal input
adapter.

## 2026-08-07 — Separate literal-byte identity from semantic source position

The current model's document ordinal and within-document byte offset are not a
semantic document hierarchy. A typed source-geometry product may eventually
include character-within-word, word-within-sentence, and
sentence-within-paragraph coordinates. The first treatment omits the character
field and retains raw soft interval values without explicit sine and cosine
replicas.

The model predicts the next soft hierarchy values alongside the byte and feeds
those values back during generation. No exact sentence or response extent is
required as a separate field. For checkpoint-compatible work, literal
prediction remains byte-level. The concrete follow-up is tracked in
[Positive Ideas](POSITIVE_IDEAS.md).
