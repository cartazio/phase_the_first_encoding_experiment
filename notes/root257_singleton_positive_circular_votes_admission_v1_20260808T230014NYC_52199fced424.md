# Root-257 Singleton Accumulated Positive Circular Votes — Admission v1

Author: Carter Schonwald

Created: 2026-08-08 23:00 America/New_York

Status: admitted for one compiled FP32 preflight followed, only on verified
success, by one 10,000-update treatment run.

Implementation commit: `cdf1a2b` on
`carter/wip/productofmadnese/root257-singleton-positive-circular-votes`.

Parent designs:

- `rotary_class_run_product_space_v1_20260808T202037NYC_cfad55eabd48.md`
- `root257_vote_aggregation_grid_v1_20260808T205040NYC_8d309cbae072.md`
- `root257_input_output_axes_and_resultant_v1_20260808T205328NYC_f8c90e0bde94.md`

## Admitted causal cell

This is the singleton-byte repeated-root input plus accumulated-positive-vote
output interaction cell, descriptively:

```text
source unit: one CP1252 byte per transformer token
input code: byte b -> root b+1 among the 257 roots of unity
null code: root 0, never a literal-byte input or target
input residual use: repeat the byte root through 260 mutable lanes and append
                    the existing three semantic fact lanes
output code: fixed literal-byte roots 1 through 256
output voters: all 263 final residual phases, direct and unprojected
kernel: full-support exp(kappa*cos(phi_j-theta_x)) positive circular mass
aggregation: sum positive mass over voters, then normalize globally over bytes
scale: one learned positive shared particle concentration kappa, initialized at 1
matrix parameterization: Euclidean
precision: FP32 parameters, forward, reduction, loss, and gradients
execution: CUDA torch.compile fullgraph, dynamic=False, mode=default
seed: 1847293651
```

For voter phase `phi_j` and literal-byte root `theta_x`, the admitted law is

```text
s_j(x) = kappa*cos(phi_j-theta_x)
w_j(x) = exp(s_j(x))
W(x)   = sum_j w_j(x)
p(x)   = W(x) / sum_y W(y)
```

The implementation evaluates the equivalent stable logits

```text
ell(x) = logmeanexp_j(s_j(x))
logit(x) = ell(x) - mean_y ell(y)
p(x) = softmax_x(logit(x))
```

Subtracting the candidate mean and the voter-count constant changes neither the
categorical distribution nor its gradients. It makes logged logit RMS describe
categorical variation instead of a softmax-invariant offset.

## Full-support feedback mechanism

The exponential bump is positive for every voter/candidate pair. Under
cross-entropy for target `y`, every affinity receives signed feedback:

```text
dL/ds_j(y) < 0
dL/ds_j(x) > 0, x != y
```

Thus all voters receive target attraction and non-target repulsion, with
lane-specific responsibilities. This is the intended mechanism of this existing
positive-vote cell, not a new experiment axis.

## Scale law

`kappa` is particle concentration inside each positive bump. It is not the dead
summed-logit head's post-sum `1/263` multiplier. This cell uses the named
`learned_unit_concentration` law: `log(kappa)` begins at zero, is classified as a
log-positive scalar gain, and receives zero weight decay. Unit initialization
matches the killed cell's initial effective concentration when all 263 phases
are coherent, so the first comparison changes aggregation rather than initial
sharpness. Later concentration initializations remain separate scale-grid cells.

## Explicit non-equivalences

This admission does not include:

- the killed law that sums signed cosine scores before one softmax;
- per-voter normalization followed by an equal-weight mixture of soft ballots;
- a literal two-neighbor circular barycentric/pro-rata ballot;
- hard nearest-root counts or any straight-through gradient estimator;
- a learned projected circular voter bank;
- learned root locations, class-run packing, holistic run distance, or the later
  double-nested/double-parallel architecture.

The globally normalized law is a mixture weighted by each voter's partition
mass. Per-voter normalization would instead give every voter exactly one unit of
total mass. They are close at low shared concentration but are not silently
identified, especially because root 0 is excluded from literal-byte candidates.
The two-neighbor pro-rata kernel has local support and therefore does not provide
the everywhere-nonzero feedback of this admitted full-support kernel.

## Exposure and observation

```text
optimizer updates: 10,000
logical batch: 41
sequence length: 257
target bytes per update: 10,537
admitted target bytes: 105,370,000
physical CUDA cap: 10, with logical-loss gradient accumulation
measurements: every completed update
publication: buffered, approximately every two seconds
validation: update 1 and every 25 updates thereafter
validation batches: 4 IID and 4 OOD
checkpoints: independent logarithmic schedule including the terminal update
```

Physical cap 10 is a measured feasibility choice, not a change to logical
exposure. The prior summed-logit run peaked at 7.984375 GiB with cap 18. The new
head performs a 263-by-256 reduction per token. A stricter two-model, full
11-block eager/compiled harness completed at cap 10 before admission.

The durable launcher is
`launchers/launch_productofmadnese_root257_singleton_positive_circular_votes.py`.
It uses only `uv run --active --no-sync` with the pinned environment at
`C:\tmp\phase_prime_1k_worktree\.venv`, sets the known custom-Torch CPU safeguard
`OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`, creates the experiment-board row
before process detachment, and points journals into durable repository log paths.

## Verified pre-admission evidence

All Python invocations used the pinned UV environment.

- Ruff check: passed for model, training, smoke, checkpoint test, shared launcher,
  and treatment launcher.
- Ruff format check: all six files formatted.
- strict Pyright: zero errors, warnings, or information diagnostics.
- root-257 executable smoke: passed all six input/output cells, explicit scalar
  positive-mass equivalence, positive normalized probabilities, finite gradients
  to every residual voter, and signed nonzero feedback to every voter/candidate
  affinity.
- restricted checkpoint plus board/dashboard regressions: five tests passed.
- decoder-only actual-shape CUDA comparison at physical cap 10: eager and
  Inductor loss both `5.777191162109375`; gradient cosine `1.0`, relative L2
  `7.041941785246308e-08`, maximum absolute difference
  `7.450580596923828e-09`.
- full 11-block actual-shape CUDA comparison at physical cap 10: eager and
  Inductor loss both `5.621910095214844`; gradient cosine
  `0.9999995231628418`, relative L2 `0.00033698021434247494`, maximum absolute
  difference `4.5244814828038216e-07`.
- launcher import and `--help`: passed.

The comparison harness uses separate eager and compiled model copies and retains
both gradient sets, making its memory condition stricter than the one-model
trainer. These results admit the staged run; they are not training-quality
results.

## Mandatory preflight and failure semantics

The launcher first runs exactly one compiled FP32 update and requires:

1. one start, one measurement, and one completion record with no parse errors;
2. finite train, IID, and OOD BPB, gradient norm, and all six readout metrics;
3. logged concentration exactly `1.0` within FP32 tolerance;
4. exact branch, commit, input, output, scale, matrix, precision, and codebook
   provenance;
5. a terminal checkpoint that independently hashes, has step one, contains only
   primitive configuration metadata, and loads under `weights_only=True`.

Only a verified preflight advances the board row to the admitted 10,000-update
stage. Any failure remains a durable failed board row with its journal, stdout,
stderr, and checkpoint artifacts intact; it never silently advances.
