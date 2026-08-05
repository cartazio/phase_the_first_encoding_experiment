#!/usr/bin/env fish

# Author: Carter Schonwald
# Provenance: semantic continuation of scripts/run_evil_10k_wsl---draft-v1.fish
# at Git commit 1d6cb1cf079d34fcbff077b65280c78b0040b4e3.

if test (count $argv) -lt 2 -o (count $argv) -gt 4
    echo "usage: run_10k.fish ARM TAG [CHECKPOINT [TARGET_STEPS]]" >&2
    exit 64
end

set -l arm $argv[1]
set -l tag $argv[2]
if not contains -- $arm real phase coord_real plain_real polar_native polar_angle
    echo "arm must be real, phase, coord_real, plain_real, polar_native, or polar_angle" >&2
    exit 64
end
if not string match -qr '^[a-z0-9_-]+$' -- $tag
    echo "TAG must contain only lowercase letters, digits, underscore, or hyphen" >&2
    exit 64
end

set -l mlp_ratio 4
set -l mlp_width
if test $arm = phase
    set mlp_ratio 2
else if contains -- $arm coord_real plain_real
    set mlp_width 896
end

set -l script_dir (path resolve (dirname (status filename)))
set -l repo (path resolve $script_dir/../../..)
set -l experiment $script_dir/run.py
set -l output $repo/logs/polar_$tag.jsonl
set -l status_file $repo/.run/$tag.status
mkdir -p $repo/.run
set -l command \
    uv run --project $repo python $experiment \
    --arm $arm \
    --mlp-ratio $mlp_ratio \
    --steps 10000 \
    --batch-size 256 \
    --sequence-length 64 \
    --eval-interval 250 \
    --eval-batches 64 \
    --checkpoint-interval 500 \
    --output $output
if test -n "$mlp_width"
    set -a command --mlp-width $mlp_width
end
if test (count $argv) -eq 3
    set -a command --resume $argv[3]
else if test (count $argv) -eq 4
    set -a command --resume $argv[3] --target-steps $argv[4]
end

printf 'starting\n' > $status_file
set -lx PYTHONUNBUFFERED 1
cd $repo; or exit 70
$command
set -l exit_code $status
if test $exit_code -eq 0
    printf 'complete\n' > $status_file
else
    printf 'failed:%s\n' $exit_code > $status_file
end
exit $exit_code
