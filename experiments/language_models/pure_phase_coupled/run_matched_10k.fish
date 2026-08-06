#!/usr/bin/env fish

# Run the two input-codebook treatments sequentially on one GPU.
# Each treatment owns its metrics, checkpoints, dashboard events, and text logs.

set experiment_dir (path resolve (dirname (status filename)))
set repository_root (path resolve $experiment_dir/../../..)
cd $repository_root; or exit $status

function run_treatment --argument-names encoding run_name
    set jsonl $repository_root/logs/$run_name.jsonl
    set dashboard $repository_root/runs/$run_name
    set stdout $repository_root/logs/$run_name.stdout
    set stderr $repository_root/logs/$run_name.stderr

    for target in $jsonl $dashboard $stdout $stderr
        if test -e $target
            echo "refusing to clobber existing run artifact: $target" >&2
            return 1
        end
    end

    env PYTHONUNBUFFERED=1 uv run python \
        experiments/language_models/pure_phase_coupled/run.py \
        --token-encoding $encoding \
        --steps 10000 \
        --batch-size 32 \
        --sequence-length 256 \
        --seed 1847293651 \
        --eval-batches 16 \
        --warmup-steps 500 \
        --training-heartbeat-interval 100 \
        --validation-interval 1000 \
        --intermediates-per-doubling 3 \
        --output $jsonl \
        --tensorboard-dir $dashboard \
        >$stdout 2>$stderr
end

run_treatment \
    maximin \
    pure_phase_coupled_l4_p256_tok8_maximin_b32_s256_seed1847293651_10k
or exit $status

run_treatment \
    coprime_residues \
    pure_phase_coupled_l4_p256_tok8_coprime_residues_b32_s256_seed1847293651_10k
