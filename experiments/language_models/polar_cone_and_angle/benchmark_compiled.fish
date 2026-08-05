#!/usr/bin/env fish

# Author: Carter Schonwald
# Provenance: semantic continuation of scripts/run_evil_compiled_wsl---draft-v1.fish
# at Git commit 3f9332068cd3e761ceffa4bf177119453534aef5.

if test (count $argv) -ne 4
    echo "usage: benchmark_compiled.fish ARM MLP_RATIO STEPS TAG" >&2
    exit 64
end

set -l arm $argv[1]
set -l mlp_ratio $argv[2]
set -l steps $argv[3]
set -l tag $argv[4]

if not contains -- $arm real phase coord_real plain_real polar_native polar_angle
    echo "arm must be real, phase, coord_real, plain_real, polar_native, or polar_angle" >&2
    exit 64
end
if not string match -qr '^[1-9][0-9]*$' -- $mlp_ratio
    echo "MLP_RATIO must be a positive integer" >&2
    exit 64
end
if not string match -qr '^[1-9][0-9]*$' -- $steps
    echo "STEPS must be a positive integer" >&2
    exit 64
end
if not string match -qr '^[a-z0-9_-]+$' -- $tag
    echo "TAG must contain only lowercase letters, digits, underscore, or hyphen" >&2
    exit 64
end

set -l script_dir (path resolve (dirname (status filename)))
set -l repo (path resolve $script_dir/../../..)
set -l experiment $script_dir/run.py
set -l output $repo/logs/benchmark_$tag.jsonl
set -l status_file $repo/.run/$tag.status
mkdir -p $repo/.run

printf 'starting\n' > $status_file
set -lx PYTHONUNBUFFERED 1
cd $repo; or exit 70
uv run --project $repo python $experiment \
    --arm $arm \
    --mlp-ratio $mlp_ratio \
    --steps $steps \
    --batch-size 256 \
    --sequence-length 64 \
    --eval-interval $steps \
    --eval-batches 8 \
    --checkpoint-interval 0 \
    --output $output
set -l exit_code $status
if test $exit_code -eq 0
    printf 'complete\n' > $status_file
else
    printf 'failed:%s\n' $exit_code > $status_file
end
exit $exit_code
