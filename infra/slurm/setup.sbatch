#!/bin/bash
# One-time (and after dependency changes): install uv, sync the venv, download the students.
# Submit from the repo root: source infra/env.sh && sbatch infra/slurm/setup.sbatch
#SBATCH -J handoff_setup
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 02:00:00
set -euo pipefail
source infra/env.sh
mkdir -p "$HANDOFF_ROOT/bin"

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$HANDOFF_ROOT/bin" UV_NO_MODIFY_PATH=1 sh
uv sync --extra serve

for m in student_gemma student_qwen; do
  read -r id rev < <(uv run python -c "from handoff.config import load, ModelConfig; c=load(ModelConfig, 'models', '$m'); print(c.model_id, c.revision)")
  uv run hf download "$id" --revision "$rev"
done
uv run python -c "import torch, torchvision, torchaudio, vllm; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'vllm', vllm.__version__)"
