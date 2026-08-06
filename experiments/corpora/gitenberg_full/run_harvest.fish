#!/usr/bin/env fish
# Run the resumable full-English GITenberg harvest with stable status artifacts.
# Author: Carter Schonwald

set -l script_directory (path resolve (path dirname (status filename)))
set -l repository_root (path resolve "$script_directory/../../..")
set -l output_root "$repository_root/data/gitenberg_full"
set -l workers 16
if test (count $argv) -ge 1
    set workers $argv[1]
end
if test $workers -lt 1
    echo "workers must be positive" >&2
    exit 2
end

mkdir -p "$output_root"
set -l stdout_log "$output_root/full_harvest.stdout.jsonl"
set -l stderr_log "$output_root/full_harvest.stderr.log"
set -l status_file "$output_root/full_harvest.status"
set -l pid_file "$output_root/full_harvest.pid"

printf '%s\n' $fish_pid >"$pid_file"
printf 'running workers=%s pid=%s\n' $workers $fish_pid >"$status_file"
cd "$repository_root"
env UV_LINK_MODE=copy uv run phase-gitenberg-full harvest --workers $workers \
    >>"$stdout_log" 2>>"$stderr_log"
set -l exit_code $status
printf 'exited code=%s pid=%s\n' $exit_code $fish_pid >"$status_file"
rm -f "$pid_file"
exit $exit_code
