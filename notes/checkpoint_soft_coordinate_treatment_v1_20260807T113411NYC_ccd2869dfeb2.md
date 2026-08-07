# Checkpoint-Compatible Soft Coordinate Treatment

Author: Carter Schonwald

Status: active design contract for the first coordinate-enrichment treatment.
This records agreed intent; code and run artifacts remain the authority for
what has actually been implemented or measured.

## Scope

Start from the completed 200,000-update, eight-layer, width-256 pure-phase
checkpoint with the joint 256-byte projective-distance decoder. Preserve the
existing byte model and add a typed soft-coordinate sidecar. This treatment is
not the packed-byte branch idea, the coordinate-lookup task, a Unicode model,
or a new decoder experiment.

The first treatment carries exactly three scalar interval coordinates per
source position:

```text
sequence_q
word_in_sentence_q
sentence_in_paragraph_q
```

There is no `response_progress_q` and no character-within-word coordinate in
this treatment. There are no explicit sine/cosine replicas. Unavailable
hierarchy coordinates use zero; active hierarchy coordinates lie strictly in
the open interval `(0, 1)`.

## Coordinate semantics

Hierarchy coordinates are soft placement and completion-pressure signals, not
exact symbolic encodings. For word index `i` in a sentence shaped by `k`, the
training value has the form

```text
q_word(i, k) = (i + 1) / (k + 2)
```

and the sentence-in-paragraph coordinate uses the same shape. The model sees
only the scalar `q`; it need not recover an integer numerator, denominator, or
exact intended length. Low values mean early, middle values mean underway, and
values nearer one exert stronger pressure to complete the active unit.

The precise `sequence_q` map is still unresolved. It must be fixed explicitly
before implementation rather than silently inheriting one of the existing
periodic sequence-clock laws. Exact sequence position remains available during
generation even if the model is also trained to predict its next soft value.

At source position `t`, the model predicts:

```text
byte[t + 1]
sequence_q[t + 1]
word_in_sentence_q[t + 1]
sentence_in_paragraph_q[t + 1]
```

During generation, predicted hierarchy coordinates feed back as the next
token's soft structural state. They remain typed sidecar data supplied to every
layer; after mixing, no hidden residual slot is claimed to retain a permanent
"word position" or "sentence position" meaning.

## Byte semantics and lazy structure

Keep the 256-way raw-byte stream. Attach one mutually exclusive byte-semantic
class from:

```text
alphabetic | numeric | symbolic | space | other
```

The class covers the entire `0..255` byte table. The exact extended-ASCII table
is not yet agreed; Windows-1252 is only a proposal. Because the corpus is UTF-8,
this is deliberately a byte-local bodge rather than a claim to Unicode
semantics. Flags are derived deterministically from bytes and initially need no
separate output head or loss.

Use the first-pass deterministic parser:

```text
word       = maximal alphanumeric byte run under the chosen 0..255 table
sentence   = `.`, `!`, or `?` followed by one or more whitespace bytes
comma      = never a sentence boundary
paragraph  = a blank line: two or more newlines, allowing spaces/tabs between
```

This paragraph rule is evidence-based. A 512-book audit covering 181,887,661
bytes found 2,384,030 single-newline runs, 583,976 multi-newline runs, blank
lines in all 512 books, median nonempty line length 67 bytes, and 90th-percentile
line length 72 bytes. Single newlines therefore mostly express hard wrapping;
blank lines are the useful lazy paragraph signal.

## Corpus index

Build a separate semantic-index SQLite database; do not overload
`data/gitenberg_full/content_overlap_casefold_v1.sqlite3`, which is the
overlap/dedup index. Store one record per document with compressed boundary
arrays or BLOBs for word, sentence, and paragraph boundaries. Decode and cache
the active document's arrays in RAM. Do not materialize one database row or one
float vector per corpus byte.

The sequential document-run sampler changes documents infrequently, so this
shape keeps SQLite off the hot path. The index must record its source-corpus
identity and parser-law version so a run cannot silently use boundaries built
from different bytes or different segmentation rules.

## Model and loss migration

Introduce a typed coordinate/flag sidecar and a zero-initialized learned adapter
at every layer. Add three bounded scalar output heads. Preserve the existing
joint-256 projective byte decoder unchanged. Before training, prove that loading
the terminal checkpoint into the augmented model produces identical byte logits
on a fixed batch.

The continuation objective is:

```text
L = byte_cross_entropy
  + lambda(step) * sum(SmoothL1(predicted_q, target_q))
```

Ramp `lambda` from `0.01` to `1.0` over the first 1,000 continuation updates.
The byte loss remains fully enabled. This ramp is migration scaffolding for cold
heads attached to the trained checkpoint; it is not a general law for models
trained from scratch. Continue at fixed learning rate `3e-4` unless a later
interactive decision changes it.

The checkpoint format/schema must be bumped. Existing model and optimizer state
is restored for existing parameters; new parameters start from their declared
zero initialization with fresh optimizer state.

## Existing decoder geometry

The current byte decoder identifies antipodal angles only at readout:
`theta ~ theta + pi`. Its zero and one representatives are `-pi/4` and `+pi/4`,
which are orthogonal projective rays, not antipodal representatives. Hidden and
input phases remain oriented because the network observes ordinary sine and
cosine. No antipodal voter initialization is part of this treatment; ordinary
zero initialization supplies checkpoint neutrality for the new adapters and
heads.

## Verification and first run

Before the continuation:

1. audit parser boundaries and coordinate ranges on representative Gutenberg
   documents;
2. verify semantic-index corpus and parser identities;
3. verify exact pre-training byte-logit equality after checkpoint migration;
4. run Ruff, Ruff format-check, and Pyright;
5. run a 100-update smoke;
6. checkpoint at 1,000 updates when the auxiliary ramp finishes;
7. continue to 5,000 updates at fixed `3e-4`.

Report train/IID/OOD byte BPB, all three coordinate losses, coordinate prediction
errors, gradient norm during early migration, throughput, and an influence
measurement showing whether the new coordinate path has ceased to be exactly
zero.

## Parked, not part of this treatment

Coordinate-addressed in-context lookup, generation-time style trajectories,
explicit trig replicas, Unicode/codepoint/grapheme parsing, trained sentence
segmentation, chapter/part hierarchy, antipodal phase voters, multi-byte
packing, and coordinate-consistency/self-feedback experiments remain separately
selectable ideas in `POSITIVE_IDEAS.md`.
