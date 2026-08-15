# Technical writing requirements

Author: Carter Schonwald

Technical writing in this repository must be precise, concise, and unambiguous
for its stated audience. A document must contain, or precisely import, enough
information for that reader to determine what would make each claim true or
false. The reader must not have to guess what a coined label or generic noun
means.

These requirements apply to prose, code comments, docstrings, test names,
configuration types, CLI options, schemas, logs, and result summaries. They are
also the working specification for a future reusable writing skill spanning
mathematics, statistics, machine learning, numerical computing, physical
science, and systems engineering.

## Document-level meaning

State enough information in the document to recover the relevant:

- entities;
- inputs;
- operation, equation, sampling procedure, or state transition;
- outputs;
- comparison predicate, tolerance, or acceptance condition; and
- scope, including which cases an aggregate includes and excludes.

Define a complex or project-local entity once, give it a stable name, and reuse
that name. A whole model architecture does not belong inline at every mention.
Repeat only the qualifier needed to distinguish the current claim. A table,
caption, log entry, or section intended to be read separately may need a short
local qualifier even when the full definition appears elsewhere in the same
document.

A document may import an exact external definition such as a versioned standard,
schema, theorem, dataset, or protocol. Name the version or locator and state how
the document uses it. Restating IEEE 754 or Unicode is neither concise nor more
precise. An unspecified link, project nickname, or handoff is not a definition.

Evidence and implementation may remain external when they support or realize a
claim without changing its meaning. A detail is not merely implementation if
changing it could change the computed value, sample, comparison, acceptance
predicate, or scope. Dtype, reduction order, preprocessing, stopping rules,
tolerances, replacement policy, and RNG sharing often cross this boundary.

Concision removes words that do not change meaning. It does not remove a
distinction that could change whether the claim is true.

Use this ambiguity test:

> Give the document and its declared imports to two readers from its stated
> audience. If they can recover materially different entities, computations,
> samples, comparisons, state transitions, acceptance predicates, or claim
> boundaries, the writing is underspecified.

## Required information by statement type

| Statement | State explicitly |
|---|---|
| Transformation | Input, operation or formula, and output. |
| Comparison | Compared objects, how they are aligned, and the equality, distance, ordering, or tolerance being checked. |
| Experiment arm | Mutable parameters, fixed quantities, training exposure, and the exact difference from other arms. |
| Random process | Distribution or sampler, parameters, RNG owner, and whether roots or streams are shared. |
| State transition | Prior state, triggering event, update, and resulting state. |
| Aggregate result | Every constituent predicate and the reduction used to combine them. |
| Configuration choice | Selected quantity, valid alternatives, units, and its effect on execution. |
| Evidence claim | Evaluated domain, measurement, observed value, and the boundary beyond which the claim does not extend. |

## Rejected writing patterns

### Name-based abstraction

Do not replace a definition with an impressive or generic noun such as
"law," "mechanism," "behavior," "semantics," "contract," "framework,"
"structure," or "implementation." These words may identify a topic, but they
do not specify a computation.

Bad:

> The factorization law passes.

Good:

> At every evaluated length, the staged radix-2 output equals the dense DFT.

### Synonym laundering

Replacing one vague noun with another is not a repair. "Law test" becoming
"mechanism check" still omits what was compared. State the predicate instead.

Bad:

> The executable gradient check passes.

Good:

> When all position-specific cells start with coefficients equal to the shared
> table, cyclic exposure gives each cell the same coefficient gradient as the
> shared table.

### Aggregate laundering

Do not use names such as `all_exact`, `all_valid`, or `all_checks_pass` unless
the local definition enumerates the included predicates. The aggregate name
must not imply correctness of quantities it does not inspect.

Bad:

> All transform checks are exact.

Good:

> Forward output equals the dense transform, inverse output reconstructs the
> input, spectral multiplication equals direct circular convolution, and every
> recorded stage equals the analytic stage output.

### Entity conflation

Do not give one name to values with different roles or units. A scalar that
scales summed logits and a scalar that controls kernel concentration are
different entities even if both use the same positive parameterization.

### Unexpanded references

Avoid "the same computation," "the expected behavior," "the established
rule," and similar references when the referent is not defined in the same
local passage. Repeat the decisive equation or operation when ambiguity would
otherwise return.

### Predicate-free test language

"Passes," "is valid," "is lawful," and "works" are incomplete without the
tested condition. Name the inputs, expected output or invariant, tolerance, and
evaluated domain.

### Prestige terminology

Do not introduce a conventional mathematical or scientific term merely because
it is defensible. Prefer the equation or operation. If a named result is useful
for search or attribution, define it in the document or import an exact standard
reference. The name must not carry information that the document leaves hidden.

## Identifiers and serialized interfaces

Identifiers should name the quantity they contain or the choice they select.

- Tests name the predicate being tested.
- Boolean fields name the condition whose truth they report.
- Numeric fields include the measured quantity and, when useful, its unit or
  reduction.
- Enums and CLI options name the selected axis, not a broad experiment theme.
- Result objects expose distinct fields for distinct entities rather than one
  overloaded selector.

Renaming a public identifier is a schema migration, not prose cleanup. Preserve
content-addressed historical artifacts byte-for-byte. Version new emitted
formats and teach active readers to decode old field names explicitly when
backward compatibility is required. Never rewrite old evidence to pretend it
used the new vocabulary.

## Rewrite procedure

For each vague phrase:

1. Locate the implementation, equation, data-generation procedure, or test that
   determines its meaning.
2. Identify the concrete entities without merging values that have different
   roles, units, ownership, or lifetimes.
3. Write the input, operation, output, and predicate directly.
4. Apply the two-computations ambiguity test.
5. Check that the replacement did not merely introduce a new generic noun.
6. Trace identifier, CLI, schema, artifact, and reader compatibility before
   changing executable names.

## Cross-domain examples

Machine learning:

- Vague: "The output law is categorical."
- Direct: "The decoder produces 256 byte logits and applies one softmax across
  those logits."

Statistics:

- Vague: "Use the normal law."
- Direct: "Sample each dense weight independently from `Normal(0, 0.02^2)`."

Numerical computing:

- Vague: "The inverse law holds."
- Direct: "Applying the inverse transform to the forward transform reconstructs
  every input residue exactly modulo 257."

Systems engineering:

- Vague: "The retry policy behaves correctly."
- Direct: "After a rejected family proposal, exclude that family from the next
  five proposal events, then make it eligible again."

## Building the reusable writing skill

Treat each Carter-reviewed correction as training evidence for the future
cross-STEM skill. Record:

- the original phrase;
- the concrete entity or entities it obscured;
- the missing information;
- the accepted direct replacement;
- the ambiguity or reconstruction test that distinguishes them; and
- any code, schema, or artifact compatibility consequence.

Generalize only after multiple examples support the same failure pattern. Keep
domain facts in their domains; lift the writing test, not accidental vocabulary.
The skill should detect underspecification, propose locally complete wording,
and explain which information its rewrite restores.

## Review checklist

- Can the stated audience determine the claim from this document and its exact
  declared imports?
- Are inputs, outputs, operations, predicates, and scope explicit?
- Could two readers recover materially different computations or claim
  boundaries?
- Does any generic noun hide an equation, sampler, comparison, or transition?
- Does an aggregate enumerate exactly what it combines?
- Do identifiers name their stored quantity or selected choice?
- Are distinct entities kept distinct?
- Is every external semantic dependency identified by version or locator?
- Could a supposedly external implementation detail change whether the claim is
  true?
- Would a rename break a reader, checkpoint, CLI, or artifact schema?
- Has historical evidence remained byte-identical?
