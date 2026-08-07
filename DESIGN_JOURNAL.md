# Design Journal

Author: Carter Schonwald

Newest entries go first. Entries describe proposed or accepted design laws,
not measurements. Keep each entry to one to three paragraphs; longer designs
belong in timestamped, content-addressed files under `notes/`, referenced here
by a stable descriptive link.

## 2026-08-07 — Separate literal-byte identity from semantic source position

The current model's document ordinal and within-document byte offset are not a
semantic document hierarchy. The first useful source-geometry layer should be a
typed product of exact rational coordinates: character-within-word,
word-within-sentence, and sentence-within-paragraph. Convert those rationals to
phases only at the model boundary. Reserve rational zero for an unavailable
level; encode active sibling positions strictly inside `(0, 1)`, for example
as `(index + 1) / (sibling_count + 1)`.

For checkpoint-compatible work, literal prediction remains byte-level and the
semantic coordinates are side information. Parsing Unicode and broadcasting a
codepoint's coordinate onto its UTF-8 bytes avoids conflating byte offsets with
character positions without changing the existing token or decoder alphabet.
The concrete follow-up is tracked in [Positive Ideas](POSITIVE_IDEAS.md).
