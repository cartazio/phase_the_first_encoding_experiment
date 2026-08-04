# Build and validation status

## Executed

- Python files compile with `python3 -m py_compile`.
- The algebraic equivalence audit executes and checks forward outputs plus query, key, and value gradients.
- The derivative audit executes centered directional finite differences and finite-difference-of-gradient Hessian-vector checks.
- The C++20 reference compiles with `g++ -std=c++20 -O3 -march=native -DNDEBUG`.
- Five pinned C++ runs pass all correctness checks and produce the aggregated timing tables.
- The tiny byte-language-model smoke and the three-seed mechanism suites completed.

## Not executed

Neither `cargo` nor `rustc` is installed in this environment. The new Rust module was inspected for delimiter balance and API consistency but was not compiled or tested by the Rust toolchain. It should not be treated as build-certified until `cargo test -p semantic-cells phase_memory` passes in a Rust environment.
