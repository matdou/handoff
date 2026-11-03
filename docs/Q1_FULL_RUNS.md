# Q1 full runs: BFCL and DDXPlus

Teacher `teacher_proxy` and student `student_gemma_think`, both with thinking on. Condition `q1_frozen`, seeds 0, 1 and 2.

Run steps 0–4 of [SHARING_MODELS.md](SHARING_MODELS.md) once first. They're kept across logins; rerun them only if:
- someone pushed new code to `master`: step 0 (`git pull`), but not while your jobs are running or queued;
- that code changed `pyproject.toml`: step 3, to update your environment;
- the teammate moved or deleted their models: step 1's checks fail, and you need another source.

## Settings (every new shell, before `sbatch`)

```bash
cd ~/handoff
unset HANDOFF_RESULTS VLLM_CACHE_ROOT
export HANDOFF_ROOT=$HOME/handoff_root HF_HUB_OFFLINE=1
export HF_DATASETS_CACHE=$HOME/handoff_root/hf_datasets
source infra/env.sh
echo $HANDOFF_RESULTS $VLLM_CACHE_ROOT $HF_DATASETS_CACHE   # all three must start with /insomnia001/home/<uni>/handoff_root
```

## Command

```bash
for B in ddxplus bfcl; do for S in 0 1 2; do
sbatch -t 8:00:00 --gres=gpu:A6000:2 --exclude=ins082,ins091 infra/slurm/serve_and_run.sbatch student_gemma_think,teacher_proxy \
  uv run --no-sync python -m handoff.run --condition q1_frozen --student student_gemma_think --teacher teacher_proxy --benchmark $B --seed $S
done; done
```

If a job hits the time limit, submit the same command again: it resumes where it stopped.
