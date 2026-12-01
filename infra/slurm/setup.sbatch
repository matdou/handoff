#!/bin/bash
# One-time setup (rerun after changing dependencies): install uv, build the venv, download the models.
#
# Usage (from the repo root): source infra/env.sh && sbatch infra/slurm/setup.sbatch [model_config ...]
#SBATCH -J handoff_setup
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 02:00:00
set -euo pipefail
source infra/env.sh

# Install uv if it's missing.
if ! command -v uv > /dev/null; then
  mkdir -p "$HANDOFF_ROOT/bin"
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$HANDOFF_ROOT/bin" UV_NO_MODIFY_PATH=1 sh
fi

uv sync --extra serve

# Download each model at the revision pinned in its config (default: the student and the teacher), and the memory's
# embedder and reranker.
for MODEL in ${@:-student_gemma_think teacher_proxy} embedder_qwen reranker_qwen; do
  ID=$(uv run python -c "from handoff.config import load, ModelConfig; print(load(ModelConfig, 'models', '$MODEL').model_id)")
  REV=$(uv run python -c "from handoff.config import load, ModelConfig; print(load(ModelConfig, 'models', '$MODEL').revision)")
  uv run hf download "$ID" --revision "$REV"
done

# Check that the GPU stack imports.
uv run python -c "import torch, vllm, sentence_transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'vllm', vllm.__version__)"
