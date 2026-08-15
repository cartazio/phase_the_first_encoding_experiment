# Namespace-Partitioned Phase State

Author: Carter Schonwald

Status: challenged design note. Current-code claims were checked against the
source and executable smokes on 2026-08-06. Proposed types remain proposals
unless a concrete source path is named. Git history is authoritative for
versions of this note.

## Claim

A phase residual should have a static semantic schema rather than being treated
only as an anonymous width. The logical state is a record of named coordinate
arrays. Its ordinary physical lowering should remain one packed tensor unless
profiling establishes a reason to use separate storage.

Five entities must remain distinct:

```text
semantic field
physical tensor slice
attention head
information provenance
representation invariant
```

A name makes a field addressable. It does not by itself preserve the field's
initial information, make it independent, or constrain learned writes.

## Current pure-phase implementation

`PurePhaseByteLanguageModel` has a persistent 256-coordinate phase residual.
At the embedding boundary it contains:

| Coordinates | Initial meaning |
|---|---|
| `0:8` | exact byte code |
| `8:32` | sequence clocks |
| `32:44` | document code |
| `44:56` | within-document position clocks |
| `56:64` | byte flags |
| `64:256` | zero-initialized latent workspace |

The four coarse input banks are typed until `InputPhaseBanks.concatenate()`.
Every pure-phase attention and MLP block subsequently reads and writes the full
256-coordinate residual through dense projections. After the first update,
"byte coordinates" means coordinates initialized from the byte, not coordinates
which are guaranteed still to denote the byte.

The current `provenance` input bank is not document hierarchy. It is a packed
pair of document identity and absolute source-position clocks. The separate
hierarchical implementation has typed `SequenceArrival` and parent-local
`SourceProvenance { paragraph, line_within_paragraph, byte_within_line }`.
Those implementations must not be described as the same architecture.

The last eight coordinates are likewise not a universal output bank:

- centered-orthogonal fixed-bit readout uses `248:256` as a disjoint output
  region;
- ordinary fixed-bit readout reads the evolving input-byte lanes at `0:8`;
- learned-prototype readout observes all 256 coordinates.

An output bank is therefore a treatment-specific field or readout binding, not
an unconditional property of every pure-phase residual.

The sequence-harmonic treatment adds a second, distinct sequence path. Four
immutable full-circle characters with pairwise-coprime periods
`(17, 67, 257, 1021)` are recomputed from local sequence position and supplied
to every attention layer. Learned circular offsets and compact signed
amplitudes synthesize bounded query/key adjustments. This does not preserve the
mutable layer-zero sequence lanes; it reintroduces the sequence fact beside the
mutable residual at every layer.

## Mathematical shape

For schema `Gamma`, the state is a heterogeneous finite product:

```text
PhaseState(Gamma) = product over fields b of M_b
M_b = (S^1)^(width b) for a phase field
```

The product notation describes a state containing every field. At a particular
state, the update or tangent space decomposes as a direct sum of named update
spaces:

```text
T PhaseState(Gamma) = direct sum over b of T M_b
```

Calling the residual itself a direct sum would overstate linearity and invariant
subspaces. Dense nonlinear phase updates do not preserve such subspaces.

## Spectral parameter geometry

Three parameter sorts must not be collapsed:

```text
circular offset:       phi in S1
compact amplitude:     a in [-A, A]
character mode:        m in Z
```

A spectral atom is `a cos(m theta + phi)`. Circular offsets are wrapped after
optimizer steps. Compact amplitudes are projected onto their closed interval.
Modes acting intrinsically on a circle are integers: a continuous multiplier
would distinguish two representatives `theta` and `theta + 2 pi` of the same
phase.

The sequence-harmonic treatment implements this split for its new mechanisms:
fixed integer attention modes, circular phase offsets, and compact amplitudes.
Its older dense linear maps remain Euclidean parameters; this treatment must
not be described as an all-compact model.

`geometry.apply_integer_character_map` implements the intrinsic torus operation

```text
theta' = A theta + phi mod 2 pi,  A integer.
```

The executable sequence-harmonic smoke verifies 3-, 4-, and 5-term additive
character decompositions at depths one through four and checks invariance under
adding full turns to the inputs. The primitive is not yet wired as a trainable
residual branch. Current long runs therefore test spectral routing, not learned
exact character-circuit discovery.

Each field needs a contract richer than a name and width:

```text
PhaseFieldSpec {
    name
    width
    carrier
    interpretation
    observable_lift
    metric_or_kernel
    gauge
    lifetime
    read_policy
    write_policy
}
```

The carrier may be shared while the geometry is not. Byte bits are categorical
product codes; sequence clocks are cyclic characters; document identity is
categorical; source hierarchy is parent-scoped; flags are Boolean values embedded
as phases; learned phases are mutable workspace.

Gauge is also field-specific. Every angle identifies full turns, but a common
rotation is a symmetry only when the field's encoder, computation, and decoder
make it so.

## Fact state and working state

The strongest surviving API separates available coordinate facts from mutable
learned state:

```text
ModelState {
    facts: CoordinateFacts
    work:  PackedPhaseResidual
    schema: StaticStateSchema
}

CoordinateFacts {
    byte_identity
    sequence_arrival
    document_identity
    source_provenance
    flags
}
```

This does not decide whether every layer receives every fact. Availability,
reinjection, immutable passthrough, and recoverability from the working residual
are different experimental treatments.

In particular, freezing lanes which a decoder must overwrite with the next byte
would make the task impossible by construction. Exact input identity and output
prediction require separate roles even when a treatment aliases them to the
same physical lanes.

## Packed record API

The initial programming abstraction should be small:

```python
@dataclass(frozen=True, slots=True)
class PhaseComponentSpec:
    name: PhaseComponentName
    width: int
    carrier: PhaseCarrier
    lifetime: FieldLifetime


@dataclass(frozen=True, slots=True)
class PhaseNamespaceSpec:
    components: tuple[PhaseComponentSpec, ...]
    schema_version: int

    def span(self, name: PhaseComponentName) -> slice: ...


@dataclass(frozen=True, slots=True)
class PhaseRecord:
    spec: PhaseNamespaceSpec
    packed: Phase

    def component(self, name: PhaseComponentName) -> Phase: ...
    def with_packed(self, packed: Phase) -> "PhaseRecord": ...
```

The schema is the sole authority for names, ordering, and widths. Offsets are
derived, never redundantly serialized. `PhaseRecord` validates the dependent
runtime shape while Pyright distinguishes records, observations, increments,
and component names without pretending to prove tensor dimensions statically.

The hot path should not use `dict[str, Tensor]`, a Tensor subclass, or one small
tensor and kernel per field. A packed `[batch, token, coordinate]` tensor with
zero-copy named views preserves current compiler and GEMM opportunities.

## Named operator graph

A learned linear boundary can be described as named blocks:

```text
W[destination <- source]
```

The current dense map is simply the all-to-all block graph assembled as one
matrix. Naming it adds inspection and intervention points without claiming new
expressivity or requiring one kernel per edge.

Examples of independently addressable paths include:

```text
byte_identity      -> semantic_work
sequence_position  -> attention_route
source_provenance  -> attention_route
semantic_work      -> semantic_work
semantic_work      -> output
byte_identity      -> output
```

An absent path should eventually be structurally absent or statically masked,
not merely a dense block expected to learn zero. That restriction changes the
architecture and must be a separately recorded treatment.

SwiGLU and other shared nonlinear hidden layers do not possess a unique additive
source-to-destination decomposition. The schema may describe dependency and
legal access there; it must not fabricate linear contribution attribution.

## Typed attention

Mutable content and immutable relation facts need not share one similarity function.
A head may compute:

```text
score[h,i,j]
  = content_score[h,i,j]
  + sum over relations r of
      scale[h,r] * relation_kernel[r](fact[r,i], fact[r,j])
```

Possible relation kernels include cyclic sequence displacement, categorical
document equality, and parent-scoped hierarchy characters. A line-local byte
distance is invalid across different lines; it is not a large scalar distance.

Routing geometry, transported payload source, and residual write destination
are three separate choices. A token-identity field and a sequence field do not
acquire a meaningful cross-inner-product merely because they occupy adjacent
physical columns.

## What the schema can and cannot enforce

It can enforce or record:

- unique fields, non-overlapping packed spans, and total width;
- document identity distinct from document position and hierarchy;
- field-specific carrier, metric, gauge, and retraction;
- legal reads, writes, and source-to-destination paths;
- readout bindings and treatment-specific output roles;
- checkpoint-compatible schema identity;
- per-field and per-block telemetry without slice folklore.

It cannot establish:

- preservation of input information in a mutable field;
- interpretability of learned semantic phases;
- usefulness of an allowed interaction path;
- gauge equivariance of arbitrary learned code;
- causal origin of information from its current physical location.

Those require construction, probes, lesions, auxiliary objectives, or other
measurements.

## Incremental adoption

1. Add a schema and packed-record wrapper beside the existing geometry types.
2. Derive the initial schema from the current layout and preserve one packed
   tensor, all parameter names, and all dense kernels.
3. Carry the record through pure-phase blocks while temporarily unwrapping only
   at existing kernels.
4. Replace arithmetic offsets in embedding, readout, output initialization,
   telemetry, and checkpoint metadata with named schema lookups.
5. Record the current all-to-all operator policy without changing computation.
6. Measure per-destination update size and genuinely linear block weights.
7. Introduce typed relation terms, immutable facts, or blocked writes only as
   separately identified treatments.

The schema-only refactor must preserve logits, losses, parameter names, tensors,
and gradients for a fixed seed. It should compile to one graph without dynamic
dictionaries or new kernel fragmentation. A physical record-of-arrays lowering
is justified only by profiling or a later structured operator.

## Measurements suggested by the namespace

Cheap, stable telemetry includes:

```text
layer/N/attention/write_rms/destination
layer/N/mlp/write_rms/destination
layer/N/phase_short_arc_update/destination
layer/N/op/weight_frobenius/destination<-source
```

Depth-wise probes should separately measure recoverability of byte identity,
sequence position, document identity, and source hierarchy. The label
`source=byte_identity` means the current values in those lanes, not proof that
the information originated only in the byte after dense mixing.

## Acceptance and rejection criteria

Accept the abstraction if it becomes the single source of layout and readout
truth, removes repeated offset arithmetic, enables named telemetry and legal
experimental restrictions, remains Pyright-clean, and preserves the packed
compiled hot path.

Reject or weaken it if names are marketed as preserved semantics, fields are
forced to coincide with heads, every named block becomes a separate GEMM, the
schema enumerates imagined future fields, or a schema-only refactor materially
changes numerics or throughput.

## Open design decisions

- Should exact coordinate facts be passed to every layer, copied once into
  mutable work, or only measured for recoverability?
- Should the centered-orthogonal output bank become universal or remain a
  decoder-specific schema?
- Which coordinate relations belong additively in attention, and which should
  influence Q/K rotations or value transport?
- Should cross-field paths default to all-to-all, default-deny, or an explicit
  architecture-local policy?
- Which fields possess a meaningful common-rotation gauge?
- How should per-relation score scales be normalized across unequal widths?
- When does structured connectivity justify block-sparse kernels rather than a
  statically masked dense lowering?

The durable claim is therefore:

> The model state has a typed coordinate schema whose fields, geometries,
> lifetimes, readout roles, and legal dataflow are explicit. The schema normally
> lowers to packed dense tensors and supports controlled experiments on which
> distinctions should remain available, recoverable, or freely mixed.
