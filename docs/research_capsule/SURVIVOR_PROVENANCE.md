# Survivor Provenance

This branch starts at recovered commit `164ce53`, whose parent imports the supplied phase repository snapshot and whose two child commits contain the observed-coordinate support work.

Files added by this capsule came from two surviving mount trees after a prior container reboot:

## First-worktree survivors

```text
src/phase_the_first/compact_circle_linear.py
src/phase_the_first/circle_grid_optimizer.py
src/phase_the_first/circle_grid_plan.py
experiments/language_models/prime_phase_coordinate/compact_phase_qwen_screen.py
experiments/language_models/prime_phase_coordinate/finite_torus_plan_search.py
results/compact_phase_qwen/summary_seed20260810-12_step200.json
```

The aggregate summary names three raw JSONL source files. Those files did not survive and are not recreated here.

## Recovery-worktree survivors

```text
src/phase_the_first/grapheme_packets.py
tests/test_grapheme_packets.py
```

## Capsule additions

```text
pyproject.toml direct regex dependency
uv.lock matching direct dependency metadata
tests/test_compact_circle_grid_survivors.py
docs/research_capsule/EXTENDED_CLARIFICATIONS_AND_RULING_LEDGER.md
docs/research_capsule/SURVIVOR_PROVENANCE.md
```

No missing raw journal has been fabricated. Trajectory-only numbers are explicitly marked in the ruling ledger.
