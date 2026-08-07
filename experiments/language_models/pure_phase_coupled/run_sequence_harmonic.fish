#!/usr/bin/env fish

# Train the phase-only model with immutable full-circle sequence characters
# supplied to every layer and an m=2 score with a compact amplitude and
# circular phase offset.

argparse 'l/layers=' 'c/corpus=' 'p/spans=' 'd/dataset=' -- $argv; or exit 2

set experiment_dir (path resolve (dirname (status filename)))
set repository_root (path resolve $experiment_dir/../../..)
set layers 8
if set --query _flag_layers
    set layers $_flag_layers
end
if not string match --quiet --regex '^[1-9][0-9]*$' $layers
    echo "layers must be a positive integer" >&2
    exit 2
end

set steps 10000
if test (count $argv) -ge 1
    set steps $argv[1]
end
if not string match --quiet --regex '^[1-9][0-9]*$' $steps
    echo "steps must be a positive integer" >&2
    exit 2
end

if test (count $argv) -ge 2
    set launch_stamp $argv[2]
else
    set launch_stamp (env TZ=America/New_York date +%Y-%m-%d_%H-%M-%S_NYC)
end
if not string match --quiet --regex '^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_NYC$' $launch_stamp
    echo "launch stamp must have form YYYY-MM-DD_HH-MM-SS_NYC" >&2
    exit 2
end

set seed 1847293651
set periods 17,67,257,1021
set harmonics 2
set dataset math_scifi_v1
if set --query _flag_dataset
    set dataset $_flag_dataset
end
if not string match --quiet --regex '^[a-z0-9][a-z0-9_-]*$' $dataset
    echo "dataset must be a lowercase filesystem-safe label" >&2
    exit 2
end

set corpus_arguments
if set --query _flag_corpus; or set --query _flag_spans
    if not set --query _flag_corpus; or not set --query _flag_spans
        echo "--corpus and --spans must be supplied together" >&2
        exit 2
    end
    set corpus_arguments --corpus (path resolve $_flag_corpus) --spans (path resolve $_flag_spans)
end

set run_name {$dataset}__seqharmonic_m2_compactamp_phaseoffset__seqperiods17-67-257-1021__centered_orthogonal_bits__depth_scaled__l{$layers}__{$steps}step__joint_256_arrangement_distance_nll__seed{$seed}__$launch_stamp
set jsonl $repository_root/logs/$run_name.jsonl
set dashboard $repository_root/runs/$run_name
set stdout $repository_root/logs/$run_name.stdout
set stderr $repository_root/logs/$run_name.stderr
# Touch this file to request a checkpoint at the next training heartbeat.
set checkpoint_request $repository_root/logs/$run_name.checkpoint-request

for target in $jsonl $dashboard $stdout $stderr $checkpoint_request
    if test -e $target
        echo "refusing to clobber existing run artifact: $target" >&2
        exit 1
    end
end

set heartbeat 100
set validation 1000
set eval_batches 16
set intermediates 3
if test $steps -lt 1000
    set heartbeat (math "max(1, min(10, $steps))")
    set validation $steps
    set eval_batches 2
    set intermediates 1
end

cd $repository_root; or exit $status
env PYTHONUNBUFFERED=1 uv run python \
    experiments/language_models/pure_phase_coupled/run.py \
    --token-encoding centered_orthogonal_bits \
    --readout joint_byte_arrangement_distance \
    --per-layer-sequence-phase \
    --sequence-phase-periods $periods \
    --attention-score-harmonics $harmonics \
    --steps $steps \
    --layers $layers \
    --residual-output-initialization depth_scaled_xavier \
    --batch-size 32 \
    --sequence-length 256 \
    --seed $seed \
    --eval-batches $eval_batches \
    --warmup-steps 500 \
    --training-heartbeat-interval $heartbeat \
    --validation-interval $validation \
    --intermediates-per-doubling $intermediates \
    --checkpoint-request $checkpoint_request \
    $corpus_arguments \
    --output $jsonl \
    --tensorboard-dir $dashboard \
    >$stdout 2>$stderr

set run_status $status
echo $run_name
exit $run_status
