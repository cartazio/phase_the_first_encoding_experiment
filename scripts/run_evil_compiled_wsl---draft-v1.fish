#!/usr/bin/env fish

if test (count $argv) -ne 4
    echo "usage: run_evil_compiled_wsl---draft-v1.fish ARM MLP_RATIO STEPS TAG" >&2
    exit 64
end

set -l arm $argv[1]
set -l mlp_ratio $argv[2]
set -l steps $argv[3]
set -l tag $argv[4]

if not contains -- $arm real phase
    echo "arm must be real or phase" >&2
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

set -l repo /mnt/c/Users/carte/Documents/Codex/2026-08-04/phase-token-transformer
set -l python /tmp/phase-token-transformer-venv/bin/python
set -l experiment $repo/experiments/phase_token_transformer/evil_paired_phase_lm---draft-v1.py
set -l output $repo/logs/evil_$tag.jsonl
set -l status_file $repo/.run/$tag.status

printf 'starting\n' > $status_file
set -lx PYTHONUNBUFFERED 1
$python $experiment \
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
