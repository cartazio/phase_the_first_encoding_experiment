#!/usr/bin/env fish

set experiment_dir (status dirname)
set repo_root (realpath "$experiment_dir/../../..")
cd "$repo_root"; or exit 91

set -lx UV_PROJECT_ENVIRONMENT /tmp/phase-the-first-venv

function run_flavor --argument-names order flavor seed
    set run_name "phase_scalar_hybrid_v0_$flavor"_w256_l8_b256_s64_seed"$seed"_10k
    set output "logs/$run_name.jsonl"
    set dashboard "runs/$run_name"
    set checkpoint "logs/$run_name.step-10000.pt"
    set summary ".run/$run_name.weight_histograms.json"

    for artifact in "$output" "$dashboard" "$checkpoint" "$summary"
        if test -e "$artifact"
            echo "refusing to overwrite $artifact" >&2
            return 92
        end
    end

    echo "starting sweep run $order: flavor=$flavor seed=$seed"
    uv run phase-the-first \
        --initialization "$flavor" \
        --seed "$seed" \
        --steps 10000 \
        --batch-size 256 \
        --sequence-length 64 \
        --layers 8 \
        --model-width 256 \
        --heads 8 \
        --eval-interval 250 \
        --eval-batches 64 \
        --checkpoint-interval 10000 \
        --output "$output" \
        --tensorboard-dir "$dashboard"
    or return $status

    uv run python \
        experiments/language_models/phase_scalar_hybrid/analyze_checkpoint_weights.py \
        "$checkpoint" \
        --tensorboard-dir "$dashboard" \
        --summary "$summary"
    or return $status
end

run_flavor 1 wild 8173987681777626529; or exit $status
run_flavor 2 baseline 890157533113527217; or exit $status
run_flavor 3 wild 8113622171911024953; or exit $status
run_flavor 4 baseline 5024853525237355514; or exit $status
