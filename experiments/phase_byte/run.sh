#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export PYTHONPATH="$ROOT/experiments/phase_byte${PYTHONPATH:+:$PYTHONPATH}"

pids=()
for seed in 17 41 89; do
  out="$ROOT/results/phase_byte_seed${seed}"
  rm -rf "$out"
  python "$ROOT/experiments/phase_byte/phase_byte_carrier.py" \
    --out "$out" --repo-root "$ROOT" --pair-steps 2500 --lm-steps 300 --seeds "$seed" \
    > "$ROOT/results/phase_byte_seed${seed}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done

python "$ROOT/experiments/phase_byte/make_report.py" \
  --root "$ROOT" --out "$ROOT/results/phase_byte_final"
