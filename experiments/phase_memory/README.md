# Phase-addressed rational memory

A narrow complex address binds a wide value into a bank of exact rational recurrence modes:

```text
S[r,a] <- lambda[r,a] * S[r,a] + conjugate(unit(k[a])) * v
y       = sum(r,a) c[r] * unit(q[a]) * S[r,a]
```

`a` selects one of `D` complex address features, `r` selects one of `R` recurrence modes, and `v` has `V` real value channels. Streaming work is `O(N R D V)` and the global state is `2 R D V` real scalars.

The experiments compare:

- `real_linear`: additive real finite-feature memory;
- `complex_raw`: unconstrained complex bilinear memory;
- `amp_phase`: amplitude-gated unit-phase addressing;
- `phase_local`: phase memory plus a confidence-gated suffix retrieval path.

The paired-real expansion of the phase operator is also implemented in C++ as an exact semantic and performance control.

## Results

See [RESULTS.md](RESULTS.md). The main findings are:

- The phase parameterization learns a `Z_8^3` compositional relation kernel to about `1e-4` normalized MSE and generalizes from 8 to 32 writes. The additive encoders remain at the normalized zero-predictor loss.
- A commutative global memory cannot recover the latest overwrite. The local suffix branch reaches 100% on the tested task, including held-out roles and heavy earlier collisions.
- Native complex and explicit paired-real implementations agree in forward and reverse mode and use the same number of real recurrent scalars.
- A pinned scalar C++ implementation at `D=16, V=64, R=4` processes the phase-only operator in about 1.7 microseconds per token. A 64-token hard local retrieval path costs about 2.5 microseconds per token at `N=8192`.
- All cells train in a tiny byte-language-model smoke test. No language-model quality advantage is claimed.

## Mechanism bake-off

From the repository root:

```sh
PYTHONPATH=experiments/phase_memory \
python3 experiments/phase_memory/run_bakeoff.py \
  --out results/phase_memory
```

The stamped three-seed evidence used separate invocations because the two
tasks use different batch sizes:

```sh
PYTHONPATH=experiments/phase_memory \
python3 experiments/phase_memory/run_bakeoff.py \
  --out results/phase_memory_relation \
  --models real_linear complex_raw amp_phase \
  --seeds 11 23 47 \
  --relation-steps 1600 --latest-steps 0 \
  --batch-size 256 --lr 0.005

PYTHONPATH=experiments/phase_memory \
python3 experiments/phase_memory/run_bakeoff.py \
  --out results/phase_memory_latest \
  --models real_linear complex_raw amp_phase phase_local \
  --seeds 11 23 47 \
  --relation-steps 0 --latest-steps 900 \
  --batch-size 128 --lr 0.005
```

## Algebra and derivative audits

```sh
PYTHONPATH=experiments/phase_memory \
python3 experiments/phase_memory/equivalence_audit.py

PYTHONPATH=experiments/phase_memory \
python3 experiments/phase_memory/derivative_audit.py
```

## C++ benchmark

```sh
CPU=2 RUNS=5 experiments/phase_memory/run_cpp_bench.sh \
  results/phase_memory_cpp
```

This compiles `benches/reference/phase_memory_cells.cpp` with:

```text
-std=c++20 -O3 -march=native -DNDEBUG
```

and aggregates the independent pinned runs with `aggregate_cpp.py`.

## Tiny byte-model smoke

```sh
PYTHONPATH=experiments/phase_memory \
python3 experiments/phase_memory/tiny_byte_lm.py \
  --steps 300 \
  --out results/phase_memory_lm
```

This is a trainability smoke, not a model bake-off.

## Integration status

`crates/semantic-cells/src/phase_memory.rs` contains a Rust reference implementation and tests. It is exported from `semantic_cells::phase_memory`.

The main trainer uses hand-written adjoints and checkpoint formats. This branch does not yet wire phase memory into `src/transformer.rs`; doing so requires a tested VJP, optimizer state, checkpoint identity, and execution-plan path rather than a forward-only flag.
