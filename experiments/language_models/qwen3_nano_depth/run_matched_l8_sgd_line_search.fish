#!/usr/bin/env fish

set -l project_root (realpath (dirname (status filename))/../../..)
cd $project_root
set -lx UV_PROJECT_ENVIRONMENT /tmp/phase-the-first-venv

set -l preset matched_l8
set -l seed 5024853525237355514
set -l steps 5000
set -l run_name (string join '' qwen3_nano_depth_ $preset _sgd_line_search_seed $seed _5k)
set -l output (string join '' logs/ $run_name .jsonl)
set -l dashboard (string join '' runs/ $run_name)

uv run python experiments/language_models/qwen3_nano_depth/run.py \
    --preset $preset \
    --optimizer sgd_line_search \
    --steps $steps \
    --output $output \
    --dashboard $dashboard
