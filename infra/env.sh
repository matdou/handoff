# Source on Insomnia: `source infra/env.sh`. Keeps everything big out of $HOME (~50GB quota).
export HANDOFF_ROOT=${HANDOFF_ROOT:-/insomnia001/depts/edu/COMSE6998_008_2026_3/$USER}
export HF_HOME=$HANDOFF_ROOT/hf
export UV_CACHE_DIR=$HANDOFF_ROOT/uv_cache
export UV_PYTHON_INSTALL_DIR=$HANDOFF_ROOT/uv_python
export UV_PROJECT_ENVIRONMENT=$HANDOFF_ROOT/venv
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$HANDOFF_ROOT/vllm_cache}
export HANDOFF_RESULTS=${HANDOFF_RESULTS:-$HANDOFF_ROOT/results}
export HANDOFF_DS1000_PYTHON=${HANDOFF_DS1000_PYTHON:-$HANDOFF_ROOT/ds1000_venv/bin/python}  # runs DS-1000's tests, see setup_ds1000.sbatch
export PATH=$HANDOFF_ROOT/bin:$PATH

# sbatch reads these as defaults for -A / -p / --qos.
export SBATCH_ACCOUNT=${SBATCH_ACCOUNT:-edu}
export SBATCH_PARTITION=${SBATCH_PARTITION:-short}
export SBATCH_QOS=${SBATCH_QOS:-free}
export PYTHONUNBUFFERED=1
