#!/bin/bash
# One-time DS-1000 setup: the Python that runs DS-1000's tests (3.10, DS-1000's pinned library versions, CPU only;
# separate from the project venv, whose versions differ), and the dataset download. Then it checks that the
# reference solutions pass.
#
# Usage (from the repo root): source infra/env.sh && sbatch infra/slurm/setup_ds1000.sbatch
#SBATCH -J ds1000_setup
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH -o slurm-%j.out
set -euo pipefail
source infra/env.sh

VENV=$(dirname "$(dirname "$HANDOFF_DS1000_PYTHON")")
[ -x "$HANDOFF_DS1000_PYTHON" ] || uv venv --python 3.10 "$VENV"
uv pip install --python "$HANDOFF_DS1000_PYTHON" torch==2.2.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python "$HANDOFF_DS1000_PYTHON" -r infra/ds1000-requirements.txt
uv cache clean
"$HANDOFF_DS1000_PYTHON" -c "import numpy, pandas, torch, tensorflow, sklearn; print('numpy', numpy.__version__, 'pandas', pandas.__version__, 'torch', torch.__version__, 'tensorflow', tensorflow.__version__, 'sklearn', sklearn.__version__)"

# Download the dataset (the run jobs are offline), then run every reference solution: all 1000 should pass.
HF_HUB_OFFLINE=0 HF_XET_CACHE=${HF_XET_CACHE:-$HANDOFF_ROOT/xet} uv run --no-sync python -c "from handoff.bench import ds1000; print(len(ds1000.load()), 'tasks')"
uv run --no-sync python -m handoff.bench.ds1000
