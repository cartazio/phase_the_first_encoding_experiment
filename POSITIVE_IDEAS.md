# Positive Ideas

Author: Carter Schonwald

Newest entries go first. Keep each entry to one to three paragraphs. When an
idea needs more room, put the full treatment in a timestamped,
content-addressed file under `notes/` and leave a stable descriptive link here.
An entry records a possibility, not an implemented mechanism or empirical
result.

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
