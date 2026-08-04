#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
"$ROOT/run_core.sh"
OMP_PROC_BIND=close OMP_PLACES=cores "$ROOT/build/phase_group_algebra_bench" "$ROOT/results"
python3 "$ROOT/analyze.py"
