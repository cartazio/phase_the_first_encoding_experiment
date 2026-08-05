#!/usr/bin/env fish

set -l project_root (realpath (dirname (status filename))/../../..)
cd $project_root
set -lx UV_PROJECT_ENVIRONMENT /tmp/phase-the-first-venv

set -l preset matched_l8
set -l seed 5024853525237355514
set -l steps 5000
set -l perturb_every 10
set -l perturb_sigma 50.0
set -l perturb_eval_batches 4
set -l perturb_min_improvement_bpb 0.001
set -l perturb_candidates 4
set -l flavor (string join '' perturb_e $perturb_every _s50_c4_p4_t001)
set -l run_name (string join '' qwen3_nano_depth_ $preset _ $flavor _seed $seed _5k)
set -l output (string join '' logs/ $run_name .jsonl)
set -l dashboard (string join '' runs/ $run_name)

uv run python experiments/language_models/qwen3_nano_depth/run.py \
    --preset $preset \
    --steps $steps \
    --perturb-every $perturb_every \
    --perturb-sigma $perturb_sigma \
    --perturb-eval-batches $perturb_eval_batches \
    --perturb-min-improvement-bpb $perturb_min_improvement_bpb \
    --perturb-candidates $perturb_candidates \
    --output $output \
    --dashboard $dashboard
