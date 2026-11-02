#!/bin/bash
# Run a command against an API model (e.g. a Gemini teacher). No GPU, no vLLM server.
#
# Usage (from the repo root, after `source infra/env.sh` and setting GEMINI_API_KEY as in docs/GEMINI.md;
# sbatch passes your environment, including the key, to the job):
#   sbatch infra/slurm/run_api.sbatch uv run --no-sync python -m handoff.run \
#     --condition no_memory_teacher --teacher teacher_flash_38 --benchmark math500
#SBATCH -J handoff_api
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 4:00:00
#SBATCH -o slurm-%j.out
set -euo pipefail
source infra/env.sh
"$@"
