# Root-257 Singleton Summed-Circular Treatment Admission

Author: Carter Schonwald

Created: 2026-08-08 21:41:41 America/New_York

Status: admitted for one compiled FP32 preflight followed by one 10,000-update
measurement run if and only if the preflight gate passes.

## Identity

```text
treatment: root257-singleton-summed-circular-logits
branch: carter/wip/productofmadnese/root257-singleton-summed-circular-logits
verified source/launcher commit: df9eed8
```

The launch board records the actual clean Git HEAD. The launch HEAD may be a
non-treatment admission/archive descendant of `df9eed8` containing this
immutable record and reusable archive tooling; no treatment source may differ
without a new gate and explicit board provenance.

## Admitted causal axes

```text
source unit: singleton CP1252 byte
input codebook: fixed uniform roots 1..256 of the 257 roots of unity
null code: root 0, excluded from literal-byte inputs and targets
input use: repeat the byte phase across 260 residual lanes, then append the
           existing three semantic fact phases
output codebook: independently fixed uniform roots 1..256
output voters: all 263 final residual phases, direct and unprojected
kernel: oriented first-harmonic cosine
aggregation: sum candidate logits, then one ordinary 256-way softmax
scale law: learned positive raw-resultant scale, initialized exactly at 1/263
matrix parameterization: Euclidean
precision: FP32 parameters, computation, and loss
execution: CUDA, torch.compile fullgraph, dynamic=False, mode=default
seed: 1847293651
```

The scale law is the design's `T3`: the raw resultant is multiplied by a learned
positive global `kappa`, whose log parameter begins at `-log(263)`. The parameter
is explicitly classified as `log_positive_scalar_gain` and receives zero weight
decay. This admission does not silently cover mean-normalized, fixed-scale,
positive-mass, projected-voter, learned-codebook, or class-run treatments.

## Admitted exposure and observation

```text
optimizer updates: 10,000
logical batch: 41
sequence length / byte targets per sample: 257
target bytes per update: 10,537
total target-byte exposure: 105,370,000
physical microbatch cap: 18
host slots: 2
train measurement: every completed update
journal publication/flush: at most approximately 2 seconds between publishes,
                           plus validation/checkpoint/terminal boundaries
IID and held-book validation: step 1 and every 25 updates
validation batches per split: 4 for the admitted run
checkpoint schedule: independent logarithmic schedule, including terminal
```

A one-update execution is solely a compilation, finite-gradient, telemetry,
checkpoint, and provenance gate. It is not a grid result. The admitted run is
counted only after all 10,000 measurements, the terminal validations, terminal
checkpoint, completion event, hashes, and complete board row verify.

## Required preflight

The treatment-specific UV launcher creates the board row before spawning any
worker. It then runs one compiled FP32 update with one validation batch per split
and requires all of the following before starting the admitted run:

1. process return code zero;
2. exactly one start, one measurement, and one completion record;
3. finite loss, gradient norm, all six readout metrics, and both validations;
4. effective logit scale equal to `1/263` within FP32 tolerance;
5. exact branch/commit and input/output/scale-axis provenance;
6. input and output codebook content hashes in the start record;
7. a terminal checkpoint that loads with `weights_only=True`, contains primitive
   checkpoint configuration, reports step one, and independently hashes to the
   terminal journal value.

Failure leaves a durable failed board state and artifacts; it does not silently
advance to the 10,000-update run.

## Numerical admission evidence

- NumPy float64 explicit votes versus the resultant reduction:
  maximum absolute error `5.551115123125783e-15`.
- NumPy versus Torch float64 explicit votes:
  maximum absolute error `3.1086244689504383e-15`.
- Cabal/GHC real test executable, Double explicit votes versus resultant:
  maximum absolute error `5.440092820663267e-15`; one of one tests passed.
- CUDA root-257 embedding/readout eager versus compiled: identical forward loss,
  gradients, and post-AdamW parameters.
- Full 11-block CUDA eager versus compiled: identical loss
  `5.778744220733643`; gradient cosine `1.0`, maximum absolute difference
  `7.450580596923828e-09`, relative L2 `7.5049874794785865e-06`; post-step
  parameter cosine `1.0`, maximum absolute difference
  `3.972206104663201e-05`, relative L2 `1.8414197029414936e-06`.

## Pinned-runtime safety constraint

The pinned custom Torch build
`2.14.0a0+gitb1b3de0` / Git
`b1b3de07761d51bdaedde6ecb192761e40712cff` has a proven eager CPU
multithreaded reduction defect at the 32,768-element parallel threshold. A
`128 by 256` all-ones reduction returned `4096` instead of `128`; a treatment-
shape all-ones reduction returned `8416` instead of `263`. The failure is a
mixed LLVM-libomp/MSVC-VCOMP worker-accounting defect in `torch_cpu.dll`, not a
root-257 identity failure or an Inductor discrepancy. CUDA reductions passed.

The launcher therefore records and enforces:

```text
OMP_NUM_THREADS=1
MKL_NUM_THREADS=1
```

CUDA remains the model compute path. These host settings are a correctness
constraint for CPU preparation and checkpoint inspection, not a treatment axis.

## Durable runtime artifacts

```text
board: runs/productofmadnese/experiment_board.json
launches: runs/productofmadnese/launches/
checkpoints: runs/productofmadnese/checkpoints/
journals: logs/productofmadnese/
dashboard: http://127.0.0.1:6015/
```

The board row records the exact run key, treatment, axes, branch, commit,
admitted updates and bytes, seed, runtime, source/data hashes, paths, timestamps,
process state, stage return codes, measurements, validations, terminal metrics,
and artifact hashes. Generated corpus/index data remains outside Git.
