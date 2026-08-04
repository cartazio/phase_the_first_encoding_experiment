# Phase-addressed rational memory experiment

The implementation, mechanism tests, timing evidence, and tiny language-model smoke are under:

- `crates/semantic-cells/src/phase_memory.rs`
- `benches/reference/phase_memory_cells.cpp`
- `experiments/phase_memory/`
- `results/phase_memory_final/RESULTS.md`

The central operator uses complex phase for reversible binding and coherent cancellation, while a bank of rational recurrence modes supplies exact linear-time long memory. A suffix-local phase match handles order-sensitive overwrites that a commutative global state cannot retain.

The result report states the positive and negative findings. In particular, the phase representation is exactly expressible by paired real channels, no language-model quality advantage is claimed, and the main hand-written-adjoint transformer is not yet wired to the new mixer.
