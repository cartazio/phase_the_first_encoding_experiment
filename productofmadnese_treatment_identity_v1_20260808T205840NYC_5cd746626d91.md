# Product-of-Madness Treatment Identity and Branch Law

Author: Carter Schonwald

Created: 2026-08-08 20:58:40 America/New_York

Status: accepted correction governing the root-257/class-run product space.

## Hard law

Every experiment treatment has a complete descriptive name and lives on exactly
one dedicated branch:

```text
carter/wip/productofmadnese/<descriptive-treatment-slug>
```

No unnamed combination of axis defaults counts as a treatment. A run record must
state the treatment name, branch, exact commit, every selected axis value, and
all runtime/data provenance required by the parent designs.

## Numbers are proposals until admitted

Earlier statements such as 16 core cells, 32 maximum cells, and 10,000 updates
describe a rough planning scale, not firm design law. The product space may add,
remove, or prioritize cells as evidence arrives. Each admitted treatment record
fixes its own update count and byte-exposure target before launch; neither may be
silently inherited from a launcher default.

Short smokes remain safety/compile gates and are not substituted for an admitted
measurement run. A treatment's result is identified by its declared exposure,
not by a global assumption that every cell has the same step count.

## Treatment name content

A treatment slug is descriptive enough to distinguish all causally relevant
choices. As applicable it names:

- singleton-byte versus semantic-class-run packing;
- bit, fixed root-257, or learned root-257 input;
- fixed/shared/untied learned codebook status;
- repeated, packed-slot, or projected residual use;
- projective, summed circular, positive circular, or holistic output law;
- direct versus projected voters;
- scale/normalization law when multiple versions run;
- precision or other execution choices only when they are experimental axes.

Configuration and journals remain the exhaustive identity. The slug is not an
excuse to omit structured provenance.

## Branch and board behavior

The experiment board keys each row by a stable treatment ID and records:

```text
treatment name
branch
commit
axis record
admitted updates and source-byte exposure
seed
state
launch/journal/checkpoint paths
timestamps and return code
terminal metrics and hashes
```

One branch may contain repeated runs of its one named treatment—for example
seeds, resumes, or exposure continuations—when those do not change treatment
semantics. A change to a causal axis creates a new treatment name and branch.

Shared infrastructure may be intentionally cherry-picked or merged across the
treatment branches, but treatment-specific changes must remain attributable.
Generated corpora are data and remain outside Git unless Carter explicitly
changes that policy.

## Current treatment

The active first implementation is:

```text
treatment: root257-singleton-summed-circular-logits
branch: carter/wip/productofmadnese/root257-singleton-summed-circular-logits
```

It tests repeated fixed root-257 singleton-byte input with direct all-residual
summed oriented-circular output logits. Its exact scale law, admitted exposure,
and implementation commit must be fixed and recorded before launch.

## Supersession

This note supersedes proposed branch namespaces and firm-count language in the
earlier stamped product-space notes. It does not erase them: their grids remain
the design inventory, while this record governs naming, branching, and admission.
