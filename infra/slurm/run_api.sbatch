#!/bin/bash
# Run a command against an API model (a Gemini teacher on Agent Platform). No GPU, no vLLM server.
#
# Usage (from the repo root, after `source infra/env.sh`, with your credentials copied as in docs/GEMINI.md):
#   sbatch infra/slurm/run_api.sbatch uv run --no-sync python -m handoff.run \
#     --condition no_memory_teacher --teacher teacher_flash_38_vertex --benchmark ddxplus
#SBATCH -J handoff_api
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 4:00:00
#SBATCH -o slurm-%j.out
set -euo pipefail
source infra/env.sh
"$@"
