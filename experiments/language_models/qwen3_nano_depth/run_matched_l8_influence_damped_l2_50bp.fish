#!/usr/bin/env fish
# Tensor-relative influence-damped L2 at 50 bp of task-gradient norm.
# Author: Carter Schonwald

set -lx UV_PROJECT_ENVIRONMENT /tmp/phase-the-first-venv
set root (realpath (dirname (status filename))/../../..)
cd $root

uv run python experiments/language_models/qwen3_nano_depth/run.py \
    --preset matched_l8 \
    --optimizer adamw_influence_damped_l2 \
    --regularizer-gradient-ratio-target 0.005 \
    --contribution-microbatches 4 \
    --contribution-history 64 \
    --controller-history 64 \
    --checkpoint-every 1000 \
    --regularization-warmup 500 \
    --regularization-ramp 500 \
    --steps 5000 \
    --output logs/qwen3_nano_depth_matched_l8_influence_damped_l2_gradctl_h64_50bp_seed5024853525237355514_5k.jsonl \
    --dashboard runs/qwen3_nano_depth_matched_l8_influence_damped_l2_gradctl_h64_50bp_seed5024853525237355514_5k
