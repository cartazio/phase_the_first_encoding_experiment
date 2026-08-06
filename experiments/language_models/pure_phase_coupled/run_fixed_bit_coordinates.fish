#!/usr/bin/env fish

# Train fixed byte-bit phase slots with normalized shorter-arc L1 measurement.
# The selected encoding supplies each slot's set-bit angle; no decoder is learned.

argparse 'd/depth-scaled' 'e/encoding=' 'l/layers=' -- $argv; or exit 2

set experiment_dir (path resolve (dirname (status filename)))
set repository_root (path resolve $experiment_dir/../../..)
set layers 4
if set --query _flag_layers
    set layers $_flag_layers
end
set encoding binary_bits
if set --query _flag_encoding
    set encoding $_flag_encoding
end
if not contains -- $encoding binary_bits prime_binary_bits centered_orthogonal_bits
    echo "encoding must be binary_bits, prime_binary_bits, or centered_orthogonal_bits" >&2
    exit 2
end
set residual_initialization unscaled_xavier
if set --query _flag_depth_scaled
    set residual_initialization depth_scaled_xavier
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
set initialization_label unscaled
if test $residual_initialization = depth_scaled_xavier
    set initialization_label depth_scaled
end
set objective_label fixed_arc_l1
if test $encoding = centered_orthogonal_bits
    set objective_label orthogonal_ray_nll
end
set run_name {$encoding}__{$initialization_label}__l{$layers}__{$steps}step__{$objective_label}__seed{$seed}__$launch_stamp
set jsonl $repository_root/logs/$run_name.jsonl
set dashboard $repository_root/runs/$run_name
set stdout $repository_root/logs/$run_name.stdout
set stderr $repository_root/logs/$run_name.stderr

for target in $jsonl $dashboard $stdout $stderr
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
    --token-encoding $encoding \
    --readout fixed_bit_coordinates \
    --steps $steps \
    --layers $layers \
    --residual-output-initialization $residual_initialization \
    --batch-size 32 \
    --sequence-length 256 \
    --seed $seed \
    --eval-batches $eval_batches \
    --warmup-steps 500 \
    --training-heartbeat-interval $heartbeat \
    --validation-interval $validation \
    --intermediates-per-doubling $intermediates \
    --output $jsonl \
    --tensorboard-dir $dashboard \
    >$stdout 2>$stderr

set run_status $status
echo $run_name
exit $run_status
