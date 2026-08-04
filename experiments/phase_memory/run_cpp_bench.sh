#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd)
out=${1:-"$repo/results/phase_memory_cpp"}
runs=${RUNS:-5}
cpu=${CPU:-2}
cxx=${CXX:-g++}
mkdir -p "$out/repeated"

"$cxx" -std=c++20 -O3 -march=native -DNDEBUG \
  "$repo/benches/reference/phase_memory_cells.cpp" \
  -o "$out/phase_memory_cells"

for run in $(seq 1 "$runs"); do
  run_dir="$out/repeated/run$run"
  rm -rf "$run_dir"
  mkdir -p "$run_dir"
  if command -v taskset >/dev/null 2>&1; then
    taskset -c "$cpu" "$out/phase_memory_cells" "$run_dir" \
      >"$run_dir/stdout.txt" 2>"$run_dir/stderr.txt"
  else
    "$out/phase_memory_cells" "$run_dir" \
      >"$run_dir/stdout.txt" 2>"$run_dir/stderr.txt"
  fi
done

python3 "$repo/experiments/phase_memory/aggregate_cpp.py" \
  --runs "$out/repeated" \
  --out "$out/summary"

{
  echo "compiler=$($cxx --version | head -n 1)"
  echo "flags=-std=c++20 -O3 -march=native -DNDEBUG"
  echo "runs=$runs"
  echo "cpu=$cpu"
  grep '^model name' /proc/cpuinfo | head -n 1 || true
  grep '^Cpus_allowed_list' /proc/self/status || true
} > "$out/build_manifest.txt"
