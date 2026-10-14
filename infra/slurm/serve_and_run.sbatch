#!/bin/bash
# Serve one student with vLLM, run a command against it, then stop the server.
# Usage (from the repo root, after `source infra/env.sh`):
#   sbatch infra/slurm/serve_and_run.sbatch <model_config> [command...]
# The command sees HANDOFF_BASE_URL and HANDOFF_MODEL. Without one, a smoke chat request runs.
#SBATCH -J handoff
#SBATCH --gres=gpu:A6000:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o slurm-%j.out
set -euo pipefail
source infra/env.sh
MODEL=$1; shift

read -r id rev maxlen parser < <(uv run --no-sync python -c "
from handoff.config import load, ModelConfig; c = load(ModelConfig, 'models', '$MODEL')
print(c.model_id, c.revision, c.max_model_len, c.reasoning_parser)")

PORT=$((20000 + SLURM_JOB_ID % 20000))   # jobs can share a node
export HANDOFF_BASE_URL=http://localhost:$PORT/v1 HANDOFF_MODEL=$MODEL
LOG=$HANDOFF_RESULTS/vllm/$SLURM_JOB_ID.log
mkdir -p "$(dirname "$LOG")"

stdbuf -oL -eL uv run --no-sync vllm serve "$id" --revision "$rev" --served-model-name "$MODEL" \
  --port "$PORT" --max-model-len "$maxlen" --reasoning-parser "$parser" \
  --gpu-memory-utilization 0.90 --enable-prefix-caching > "$LOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null' EXIT

# A first cold start over GPFS can take ~20 min.
for _ in $(seq 240); do
  curl -sf "localhost:$PORT/health" >/dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "vLLM exited"; tail -50 "$LOG"; exit 1; }
  sleep 10
done
curl -sf "localhost:$PORT/health" >/dev/null || { echo "vLLM not healthy after 40 min"; tail -50 "$LOG"; exit 1; }
echo "vLLM healthy: $MODEL on $(hostname):$PORT"

if [ $# -gt 0 ]; then
  "$@"
else
  curl -s "$HANDOFF_BASE_URL/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"model\": \"$MODEL\", \"messages\": [{\"role\": \"user\", \"content\": \"What is 2+2? Answer with one number.\"}], \"max_tokens\": 512}"
  echo
fi
