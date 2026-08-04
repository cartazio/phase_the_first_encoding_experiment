# Result digest

## Deductions

1. The correct exact object is `A[C_N]`, not three complex scalars.
2. Three CRT phases are three Fourier observations of that object.
3. Full Fourier coordinates are invertible and turn binding/convolution into
   pointwise multiplication.
4. A sparse mixed state produces a C-finite phase-moment sequence whose order is
   its generic support size.
5. `2S` phase moments provide an exact fixed-size representation of an
   `S`-sparse state over the finite-field oracle.
6. The same pointwise operations have clean real/complex autograd and HVPs.
7. The representation can switch among pure, sparse, moment, recurrence, and
   dense forms according to support and operation mix.

## Exact checks

See `results/laws.txt` and `results/moment_laws.txt`.

## Key data

- `results/ntt_timing_repeats.csv`
- `results/cyclic_convolution_crossover.csv`
- `results/sparse_moment_recovery.csv`
- `results/holonomic_closure_orders.csv`
- `results/moment_operation_timings.csv`
- `results/torch_phase_measure_checks.csv`
- `results/torch_phase_measure_timings.csv`

## Plots

- `plots/convolution_crossover.png`
- `plots/sparse_moment_recovery.png`
- `plots/moment_operation_cost.png`
- `plots/torch_scaling.png`
