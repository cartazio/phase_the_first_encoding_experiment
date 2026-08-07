# Positive Ideas

Author: Carter Schonwald

Newest entries go first. Keep each entry to one to three paragraphs. When an
idea needs more room, put the full treatment in a timestamped,
content-addressed file under `notes/` and leave a stable descriptive link here.
An entry records a possibility, not an implemented mechanism or empirical
result.

## 2026-08-07 — Sentence and response size as generation intent

Desired sentence extent and desired response extent can be explicit control
coordinates rather than accidental leakage. Corpus examples provide training
labels for size-conditioned generation; at inference the values must come from
the request or from a model-generated plan. Pair each intent with causal
progress so the model can represent both intended extent and how much has
already been produced.

The invalid case is narrower: silently supply retrospective actual sizes during
training while omitting any corresponding intent at inference. Keep that
unconditioned treatment distinct from the deliberate size-controlled task.

## 2026-08-07 — Coordinate-addressed in-context lookup

Attach a rational coordinate to each byte in a prefix, then append a query for
one of the prefix coordinates and train the requested completion to reproduce
the byte or span stored there. Sampling many query positions turns ordinary
source context into direct supervision for coordinate lookup, routing, and
copying without requiring a separately labeled retrieval corpus.

This lookup task does not require completion-budget metadata. Its first
treatment can omit within-word normalization and query only causal, incremented
coarser coordinates. Deliberately conditioning generation on sentence or
response size intent remains a distinct compatible treatment rather than an
assumption of the lookup task.

## 2026-08-07 — Semantic source coordinates over the byte checkpoint

Keep the completed 200k checkpoint byte-level. A later corpus adapter can parse
each document as Unicode and attach exact rational inner-hierarchy coordinates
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
