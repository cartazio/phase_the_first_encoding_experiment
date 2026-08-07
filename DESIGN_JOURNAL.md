# Design Journal

Author: Carter Schonwald

Newest entries go first. Entries describe proposed or accepted design laws,
not measurements. Keep each entry to one to three paragraphs; longer designs
belong in timestamped, content-addressed files under `notes/`, referenced here
by a stable descriptive link.

## 2026-08-07 — Request-relative prefix and completion coordinates

The input namespace should expose sequence position relative to the concrete
generation request: position within the supplied prefix, the requested maximum
completion extent, and position within the completion generated so far. Prefix
length and requested completion length are external request metadata, so using
them is causal; the model still receives no claim about when the completion
will actually stop.

These request-relative interval coordinates receive the same adjacent smooth
mapping panel as other coordinates. During corpus training, construct explicit
synthetic requests by choosing a prefix cut and completion budget inside each
source window, rather than pretending an undifferentiated language-model window
already contains request geometry.

## 2026-08-07 — First causal hierarchy uses completed-boundary counters

The checkpoint-compatible first treatment should omit within-word progress and
any normalization by a word's eventual length. It carries coarser prefix state:
completed words since the current sentence boundary and completed sentences
since the current paragraph boundary. Counters increment only after the
corresponding delimiter has appeared, so every coordinate is reconstructible
from the observed byte prefix during both training and generation.

Each counter may be exposed through several fixed rational maps together with
adjacent sine and cosine replicas. Joint prediction of future coordinates or
unit sizes is a separate planning experiment recorded in
[Positive Ideas](POSITIVE_IDEAS.md), not part of this causal input adapter.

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
