#!/usr/bin/env fish
# Contribution-adjusted smooth-L1 with gradient-norm ratio control.
# Author: Carter Schonwald

set -lx UV_PROJECT_ENVIRONMENT /tmp/phase-the-first-venv
set root (realpath (dirname (status filename))/../../..)
cd $root

uv run python experiments/language_models/qwen3_nano_depth/run.py \
    --preset matched_l8 \
    --optimizer adamw_contribution_adjusted_l1 \
    --checkpoint-every 1000 \
    --regularization-warmup 500 \
    --regularization-ramp 500 \
    --steps 5000 \
    --output logs/qwen3_nano_depth_matched_l8_contribution_adjusted_l1_gradient_ratio_h64_checkpointed_seed5024853525237355514_5k.jsonl \
    --dashboard runs/qwen3_nano_depth_matched_l8_contribution_adjusted_l1_gradient_ratio_h64_checkpointed_seed5024853525237355514_5k
