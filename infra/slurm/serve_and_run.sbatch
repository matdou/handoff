#!/bin/bash
# Start a vLLM server for one student, run a command against it, then stop the server.
#
# Usage (from the repo root, after `source infra/env.sh`):
#   sbatch infra/slurm/serve_and_run.sbatch <model_config> [command...]
# The command can reach the server at $HANDOFF_BASE_URL. Without a command, a smoke test runs.
#SBATCH -J handoff
#SBATCH --gres=gpu:A6000:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o slurm-%j.out
set -euo pipefail
source infra/env.sh
MODEL=$1
shift

# Read one field from configs/models/$MODEL.yaml
cfg() {
  uv run --no-sync python -c "from handoff.config import load, ModelConfig; print(load(ModelConfig, 'models', '$MODEL').$1)"
}

# Port from the job id, because two of our jobs can land on the same node.
PORT=$((20000 + SLURM_JOB_ID % 20000))
export HANDOFF_BASE_URL=http://localhost:$PORT/v1
LOG=$HANDOFF_RESULTS/vllm/$SLURM_JOB_ID.log
mkdir -p "$HANDOFF_RESULTS/vllm"

# Start the server in the background (stdbuf: write the log line by line). It registers the weights under their
# HF id, so every config of these weights (e.g. thinking on or off) can use it.
stdbuf -oL -eL uv run --no-sync vllm serve "$(cfg model_id)" \
  --revision "$(cfg revision)" \
  --port "$PORT" \
  --max-model-len "$(cfg max_model_len)" \
  --reasoning-parser "$(cfg reasoning_parser)" \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  > "$LOG" 2>&1 &
SERVER_PID=$!

# Stop the server whenever this script exits.
trap 'kill $SERVER_PID' EXIT

# Wait until the server is up (~6 min, but 30-40+ min on a node with cold caches or when many jobs start at once).
echo "Waiting for vLLM, log: $LOG"
until curl -sf "localhost:$PORT/health" > /dev/null; do
  if ! ps -p $SERVER_PID > /dev/null; then echo "vLLM crashed:"; tail -50 "$LOG"; exit 1; fi
  if [ $SECONDS -gt 3600 ]; then echo "vLLM not ready after 60 min"; exit 1; fi
  sleep 10
done
echo "vLLM ready: $MODEL on $(hostname):$PORT"

if [ $# -gt 0 ]; then
  "$@"
else
  curl -s "$HANDOFF_BASE_URL/chat/completions" -H 'Content-Type: application/json' -d @- <<EOF
{"model": "$(cfg model_id)", "max_tokens": 512,
 "messages": [{"role": "user", "content": "What is 2+2? Answer with one number."}]}
EOF
  echo
fi
