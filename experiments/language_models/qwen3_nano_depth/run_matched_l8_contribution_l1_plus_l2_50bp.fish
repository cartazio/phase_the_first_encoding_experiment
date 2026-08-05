#!/usr/bin/env fish
# Joint contribution-adjusted smooth-L1 and matrix L2, each at 50 bp.
# Author: Carter Schonwald

set -lx UV_PROJECT_ENVIRONMENT /tmp/phase-the-first-venv
set root (realpath (dirname (status filename))/../../..)
cd $root

uv run python experiments/language_models/qwen3_nano_depth/run.py \
    --preset matched_l8 \
    --optimizer adamw_contribution_adjusted_l1_plus_l2 \
    --regularizer-gradient-ratio-target 0.005 \
    --checkpoint-every 1000 \
    --regularization-warmup 500 \
    --regularization-ramp 500 \
    --steps 5000 \
    --output logs/qwen3_nano_depth_matched_l8_contribution_l1_plus_l2_each50bp_seed5024853525237355514_5k.jsonl \
    --dashboard runs/qwen3_nano_depth_matched_l8_contribution_l1_plus_l2_each50bp_seed5024853525237355514_5k
