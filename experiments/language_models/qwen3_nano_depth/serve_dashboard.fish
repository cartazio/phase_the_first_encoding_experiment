#!/usr/bin/env fish

set -l project_root (realpath (dirname (status filename))/../../..)
cd $project_root
set -lx UV_PROJECT_ENVIRONMENT /tmp/phase-the-first-venv

exec uv run tensorboard --logdir runs --host 127.0.0.1 --port 6006
