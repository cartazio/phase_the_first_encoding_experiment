# Root-257 Category-Mass Combination Clarification v1

Author: Carter Schonwald

Created: 2026-08-08 23:09 America/New_York

Status: accepted correction to the interpretation and execution order of the
positive circular-vote grid. This record does not mutate the earlier stamped
designs or erase the interrupted preflight.

## Correct pipeline decomposition

For each final residual readout phase `phi_j`, first form a category-weight
vector over literal-byte roots `theta_x`:

```text
d_j(x) = circular_distance(phi_j, theta_x)
m_j(x) = K(d_j(x)), with nearer categories receiving more positive mass
```

The currently implemented full-support kernel is equivalently

```text
m_j(x) = exp(kappa*cos(phi_j-theta_x))
       = exp(kappa) * exp(-kappa*d_chord(phi_j,theta_x)^2/2).
```

Then combine readout category vectors pointwise:

```text
C(x) = sum_j m_j(x).
```

`C` is the accumulated category-mass vector. This operation never averages
phase locations and then decodes their midpoint. A cluster of readouts adds
coherently to nearby category possibilities. Whether two nearby clusters are
resolved or merge is a kernel-bandwidth property, not a loss of the category
vector before aggregation.

## What the interrupted implementation actually computed

The production head uses stable centered logits

```text
ell(x)   = logsumexp_j(kappa*cos(phi_j-theta_x)) - log(263)
logit(x) = ell(x) - mean_y ell(y).
```

Let `C(x)=sum_j exp(kappa*cos(phi_j-theta_x))`. Then exactly

```text
softmax_x(logit(x)) = C(x) / sum_y C(y).
```

The words `log mean mass` describe division by the fixed voter count before a
logarithm. They do not mean averaging phase locations. Sum versus mean mass
differs only by the constant `263`, which cancels under direct categorical mass
normalization.

The preflight was stopped during discussion because this distinction was not
stated plainly enough. Stopping was conservative and preserved all evidence,
but it does not show a numerical or mathematical failure of the implemented
cell.

## Combination is an explicit axis after `C`

At least two differentiable category laws must remain separate treatments:

### Direct normalized category mass

```text
p_mass(x) = C(x) / sum_y C(y)
          = softmax_x(log(C(x))).
```

This is the currently implemented and previously stamped accumulated-positive-
vote law. It treats category weights as positive measure.

### Softmax of accumulated category mass

```text
p_logit(x) = softmax_x(beta*C(x)).
```

This treats accumulated mass/counts as logits and nonlinearly amplifies cluster
support. `beta`, its initialization, and its regularization are separate scale
choices. It must receive its own branch, provenance identity, numerical oracle,
preflight, and board row.

These maps generally differ. Softmax is monotone in `C`, so it sharpens the same
category ordering but does not by itself resolve modes already merged by a broad
kernel.

## Other independent axes

- Raw per-readout mass versus per-readout normalization to one equal soft ballot.
- Full-support circular distance kernels versus exact two-neighbor barycentric
  or pro-rata kernels.
- Fixed versus learned kernel concentration and fixed versus learned combination
  scale.
- Direct 263 residual voters versus a learned projected voter bank.

No treatment name may silently identify these axes. The later double-nested or
double-parallel architecture remains outside this grid.

## Preserved interrupted preflight

Board key:

`primephase_root257_singleton_repeated_input_positive_mass_votes_unit_concentration_float32_compiled_10k_seed1847293651__2026-08-08_23-03-47_NYC`

Exact preserved facts:

- source branch `carter/wip/productofmadnese/root257-singleton-positive-circular-votes`;
- source commit `d77b0707641fdf2847c7f3a3d6900fd754e233ef`;
- state `failed` after deliberate leaf-process termination;
- failure `preflight returned 4294967295`, worker return code `1`;
- one start record and eleven build-activity records;
- final build heartbeat at `121.40966250000201` seconds, 17 materialized
  artifacts, and 1,097,786 artifact bytes;
- zero optimizer measurements, zero validations, zero checkpoints, and no full
  10,000-update journal or process.

The row is evidence of an interrupted compile only. It is not a failed quality
result and must not be compared with training trajectories.

## Execution consequence

Relaunch the already verified direct-normalized-category-mass cell under a new
board key after this clarification and journal state are committed. Preserve the
interrupted row. Then implement `softmax(beta*C)` on its own descriptive branch
as the next combination-law cell. Both use the same repeated root-257 input,
corpus, splits, seed, logical exposure, FP32 compilation, every-step measurement,
validation cadence, and provenance gates.
