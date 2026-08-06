#!/usr/bin/env fish
# Assemble the frozen full-English snapshot with durable status artifacts.
# Author: Carter Schonwald

set -l script_directory (path resolve (path dirname (status filename)))
set -l repository_root (path resolve "$script_directory/../../..")
set -l output_root "$repository_root/data/gitenberg_full"
set -l stdout_log "$output_root/snapshot_v1_assemble.stdout.json"
set -l stderr_log "$output_root/snapshot_v1_assemble.stderr.log"
set -l status_file "$output_root/snapshot_v1_assemble.status"
set -l pid_file "$output_root/snapshot_v1_assemble.pid"

if test -s "$pid_file"
    read -l previous_pid <"$pid_file"
    if string match --quiet --regex '^[1-9][0-9]*$' "$previous_pid"
        if kill -0 "$previous_pid" 2>/dev/null
            echo "assembly is already running as PID $previous_pid" >&2
            exit 1
        end
    end
end

printf '%s\n' $fish_pid >"$pid_file"
printf 'running pid=%s\n' $fish_pid >"$status_file"
cd "$repository_root"; or exit $status
env UV_LINK_MODE=copy uv run phase-gitenberg-full assemble --seed 1847293651 \
    >"$stdout_log" 2>"$stderr_log"
set -l exit_code $status
printf 'exited code=%s pid=%s\n' $exit_code $fish_pid >"$status_file"
rm -f "$pid_file"
exit $exit_code
