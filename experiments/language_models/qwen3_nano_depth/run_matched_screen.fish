#!/usr/bin/env fish

set -l project_root (realpath (dirname (status filename))/../../..)
cd $project_root
set -lx UV_PROJECT_ENVIRONMENT /tmp/phase-the-first-venv

for preset in matched_l4 matched_l8 matched_l12
    set -l output "logs/qwen3_nano_depth_$preset"_seed5024853525237355514_5k.jsonl
    set -l dashboard "runs/qwen3_nano_depth_$preset"_seed5024853525237355514_5k
    uv run python experiments/language_models/qwen3_nano_depth/run.py \
        --preset $preset \
        --output $output \
        --dashboard $dashboard
    or exit $status
end
