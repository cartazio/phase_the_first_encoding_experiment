#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cmake -S "$ROOT" -B "$ROOT/build" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "$ROOT/build" -j "${JOBS:-5}"
OMP_PROC_BIND=close OMP_PLACES=cores "$ROOT/build/ntt_timing" "$ROOT/results"
OMP_PROC_BIND=close OMP_PLACES=cores "$ROOT/build/sparse_phase_moments" "$ROOT/results"
(cd "$ROOT" && python3 test_phase_measure.py)
python3 "$ROOT/analyze.py"
