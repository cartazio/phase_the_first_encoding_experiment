# Positive Ideas

Author: Carter Schonwald

Newest entries go first. Keep each entry to one to three paragraphs. When an
idea needs more room, put the full treatment in a timestamped,
content-addressed file under `notes/` and leave a stable descriptive link here.
An entry records a possibility, not an implemented mechanism or empirical
result.

## 2026-08-07 — Soft coordinate trajectories as writing-style control

Use generated hierarchy-coordinate trajectories as continuous style controls.
Accelerating word-in-sentence progress can encourage terse sentences; slowing
it can encourage longer clauses. Sentence-in-paragraph progress can similarly
shape paragraph density and rhetorical cadence. At generation time, blend the
model's predicted coordinate with a requested style trajectory rather than
imposing an exact word or sentence count, preserving the coordinates' intended
soft-vibe semantics.

## 2026-08-07 — Intern candidate experiment stack

The following assistant-originated candidates remain plausible but are not
Carter-locked first-treatment requirements: explicit sine/cosine replicas after
the raw interval-coordinate baseline; Unicode-codepoint or grapheme adapters;
chapter and part hierarchy recovery; and a trained sentence segmenter used only
if the lazy deterministic splitter shows a material failure.

Architecture candidates include antipodally neutral phase-only voters when a
true zero magnitude is unavailable, multi-byte token packing, coordinate-output
consistency objectives, self-feedback schedules for predicted hierarchy values,
and larger coordinate-addressed lookup panels. These stay independently
selectable so a useful candidate can graduate without dragging the whole stack
into one treatment.

## 2026-08-07 — Soft hierarchy and completion coordinates

Treat hierarchy coordinates as smooth positional and completion-pressure
signals, not exact symbolic encodings of a unit's intended size. A source ratio
such as `q = (i + 1) / (k + 2)` shapes the training value, but the model receives
only `q` in the open interval: low means early, middle means underway, and
values nearer one encourage completing the current structural unit. Recovering
the original numerator or denominator is not part of the claim.

## 2026-08-07 — Coordinate-addressed in-context lookup

Attach a rational coordinate to each byte in a prefix, then append a query for
one of the prefix coordinates and train the requested completion to reproduce
the byte or span stored there. Sampling many query positions turns ordinary
source context into direct supervision for coordinate lookup, routing, and
copying without requiring a separately labeled retrieval corpus.

This lookup task does not require completion-budget metadata. Its first
treatment can omit within-word coordinates and query only incremented coarser
coordinates. Soft sentence and response progress can coexist with lookup but
is not an assumption of the lookup task.

## 2026-08-07 — Semantic source coordinates over the byte checkpoint

Keep the completed 200k checkpoint byte-level. A later corpus adapter can parse
each document as Unicode and attach soft open-interval hierarchy coordinates
for character-within-word, word-within-sentence, and
sentence-within-paragraph, then broadcast each character coordinate back onto
its constituent UTF-8 bytes. Unavailable outer levels—chapter, part, and
section—remain zero. This preserves the checkpoint's 256-way byte law while
making the added coordinates describe writing structure rather than flattened
byte offsets.

The full 11.45 GB corpus contains about 26.48 million multibyte Unicode
codepoints, so byte position and character position are not universally equal.
Two separate future treatments remain worth testing: a deliberately lossy
extended-ASCII collapse as a cheap adapter, and a true codepoint or grapheme
token stream. Neither should be silently folded into checkpoint continuation.
