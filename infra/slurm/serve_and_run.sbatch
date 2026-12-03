#!/bin/bash
# Start a vLLM server for each model, run a command against them, then stop the servers.
#
# Usage (from the repo root, after `source infra/env.sh`):
#   sbatch infra/slurm/serve_and_run.sbatch <model_config>[,<model_config>...] [command...]
# Each server gets its own GPU, so ask for one per model, e.g. for the student and a vLLM-served teacher:
#   sbatch --gres=gpu:A6000:2 infra/slurm/serve_and_run.sbatch student_gemma,teacher_proxy [command...]
# A server registers its weights under their HF id, so every config of those weights (e.g. thinking on or off) can
# use it. The command finds the servers in $HANDOFF_VLLM_URLS ("<model_id>=<url> ...", read by handoff.llm).
# Without a command, a smoke test runs.
#SBATCH -J handoff
#SBATCH --gres=gpu:A6000:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o slurm-%j.out
set -euo pipefail
source infra/env.sh
IFS=, read -ra MODELS <<< "$1"
shift
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-}"  # the GPUs Slurm gave this job
if [ ${#MODELS[@]} -gt ${#GPUS[@]} ]; then
  echo "${#MODELS[@]} models need ${#MODELS[@]} GPUs (sbatch --gres=gpu:A6000:${#MODELS[@]}), this job has ${#GPUS[@]}"
  exit 1
fi

# Read one field of a model config: cfg <model_config> <field>
cfg() {
  uv run --no-sync python -c "from handoff.config import load, ModelConfig; print(load(ModelConfig, 'models', '$1').$2)"
}

mkdir -p "$HANDOFF_RESULTS/vllm"
PIDS=() PORTS=() LOGS=()
HANDOFF_VLLM_URLS=""
for i in "${!MODELS[@]}"; do
  MODEL=${MODELS[$i]}
  ID=$(cfg "$MODEL" model_id)
  # From the job id, because two of our jobs can land on the same node. Under 32768: Linux gives the ports from there
  # up to any process's outgoing connections, and vLLM dies with "Address already in use" when it asks for a taken one.
  PORTS+=($((20000 + SLURM_JOB_ID % 3000 * 4 + i)))
  LOGS+=("$HANDOFF_RESULTS/vllm/${SLURM_JOB_ID}_$MODEL.log")
  # Start the server in the background on its own GPU (stdbuf: write the log line by line).
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} stdbuf -oL -eL uv run --no-sync vllm serve "$ID" \
    --revision "$(cfg "$MODEL" revision)" \
    --port "${PORTS[$i]}" \
    --max-model-len "$(cfg "$MODEL" max_model_len)" \
    --reasoning-parser "$(cfg "$MODEL" reasoning_parser)" \
    --max-num-seqs "$(cfg "$MODEL" max_num_seqs)" \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching \
    > "${LOGS[$i]}" 2>&1 &
  PIDS+=($!)
  HANDOFF_VLLM_URLS+="$ID=http://localhost:${PORTS[$i]}/v1 "
  echo "Waiting for vLLM ($MODEL on GPU ${GPUS[$i]}), log: ${LOGS[$i]}"
done
export HANDOFF_VLLM_URLS

# Stop the servers whenever this script exits.
trap 'kill "${PIDS[@]}"' EXIT

# Wait until every server is up (~6 min, but 30-40+ min on a node with cold caches or when many jobs start at once).
for i in "${!MODELS[@]}"; do
  until curl -sf "localhost:${PORTS[$i]}/health" > /dev/null; do
    if ! ps -p "${PIDS[$i]}" > /dev/null; then echo "vLLM crashed:"; tail -50 "${LOGS[$i]}"; exit 1; fi
    if [ $SECONDS -gt 3600 ]; then echo "vLLM not ready after 60 min"; exit 1; fi
    sleep 10
  done
done
echo "vLLM ready on $(hostname): $HANDOFF_VLLM_URLS"

if [ $# -gt 0 ]; then
  "$@"
else
  for SERVER in $HANDOFF_VLLM_URLS; do  # <model_id>=<url>
    curl -s "${SERVER#*=}/chat/completions" -H 'Content-Type: application/json' -d @- <<EOF
{"model": "${SERVER%%=*}", "max_tokens": 512,
 "messages": [{"role": "user", "content": "What is 2+2? Answer with one number."}]}
EOF
    echo
  done
fi
