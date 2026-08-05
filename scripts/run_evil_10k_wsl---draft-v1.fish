#!/usr/bin/env fish

if test (count $argv) -lt 2 -o (count $argv) -gt 4
    echo "usage: run_evil_10k_wsl---draft-v1.fish ARM TAG [CHECKPOINT [TARGET_STEPS]]" >&2
    exit 64
end

set -l arm $argv[1]
set -l tag $argv[2]
if not contains -- $arm real phase coord_real plain_real
    echo "arm must be real, phase, coord_real, or plain_real" >&2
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

set -l repo /mnt/c/Users/carte/Documents/Codex/2026-08-04/phase-token-transformer
set -l python /tmp/phase-token-transformer-venv/bin/python
set -l experiment $repo/experiments/phase_token_transformer/evil_paired_phase_lm---draft-v1.py
set -l output $repo/logs/evil_$tag.jsonl
set -l status_file $repo/.run/$tag.status
set -l command \
    $python $experiment \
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
$command
set -l exit_code $status
if test $exit_code -eq 0
    printf 'complete\n' > $status_file
else
    printf 'failed:%s\n' $exit_code > $status_file
end
exit $exit_code
