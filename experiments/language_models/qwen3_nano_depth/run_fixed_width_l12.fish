#!/usr/bin/env fish

set -l project_root (realpath (dirname (status filename))/../../..)
cd $project_root
set -lx UV_PROJECT_ENVIRONMENT /tmp/phase-the-first-venv

set -l preset fixed_width_l12
set -l seed 5024853525237355514
set -l steps 5000
set -l output "logs/qwen3_nano_depth_$preset"_seed$seed"_5k.jsonl"
set -l dashboard "runs/qwen3_nano_depth_$preset"_seed$seed"_5k"

uv run python experiments/language_models/qwen3_nano_depth/run.py \
    --preset $preset \
    --steps $steps \
    --output $output \
    --dashboard $dashboard
