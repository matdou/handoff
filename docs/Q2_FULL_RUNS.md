# Q2 full runs: BFCL and DDXPlus

Teacher `teacher_proxy` and student `student_gemma_think`, both with thinking on. Condition `q2_continue`, seeds 0, 1 and 2. As in Q1, the teacher answers, judges and writes memory on the first half. On the second half, the student answers and also keeps judging and adding to that memory.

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
which uv                                                    # must print ~/handoff_root/bin/uv
```

This applies on every login node and in every new shell: if you skip it, jobs look for models, `uv` and results in the full class folder.

## Smoke test (6 tasks per benchmark, ~10 min)

```bash
for B in ddxplus bfcl; do
sbatch -t 2:00:00 --gres=gpu:A6000:2 --exclude=ins082,ins091 infra/slurm/serve_and_run.sbatch student_gemma_think,teacher_proxy \
  uv run --no-sync python -m handoff.run --condition q2_continue --student student_gemma_think --teacher teacher_proxy --benchmark $B --limit 6
done
```

Each log should end with `done: ...` and `judge agrees with the grader on ... of 6 tasks`: all 6 are judged, so the student judges in the second half. The accuracies mean nothing at 6 tasks.

## Command

```bash
for S in 0 1 2; do
sbatch -t 10:00:00 --gres=gpu:A6000:2 --exclude=ins082,ins091 infra/slurm/serve_and_run.sbatch student_gemma_think,teacher_proxy \
  uv run --no-sync python -m handoff.run --condition q2_continue --student student_gemma_think --teacher teacher_proxy --benchmark ddxplus --seed $S
J=$(sbatch --parsable -t 12:00:00 --gres=gpu:A6000:2 --exclude=ins082,ins091 infra/slurm/serve_and_run.sbatch student_gemma_think,teacher_proxy \
  uv run --no-sync python -m handoff.run --condition q2_continue --student student_gemma_think --teacher teacher_proxy --benchmark bfcl --seed $S)
echo "Submitted batch job $J (bfcl seed $S, part 1)"
sbatch -t 8:00:00 --dependency=afterany:$J --gres=gpu:A6000:2 --exclude=ins082,ins091 infra/slurm/serve_and_run.sbatch student_gemma_think,teacher_proxy \
  uv run --no-sync python -m handoff.run --condition q2_continue --student student_gemma_think --teacher teacher_proxy --benchmark bfcl --seed $S
done
```

This submits 9 jobs: one per DDXPlus seed, and two per BFCL seed.
- **DDXPlus** took ~4 h per seed.
- **BFCL** can take over 12 h, the limit on `short`, so part 2 waits (`Dependency`) until part 1 ends, then resumes where it stopped. If part 1 finishes everything, part 2 prints `800 done, 0 to go` and exits.

If a job hits its time limit, submit the same command again: it resumes where it stopped. Resuming doesn't change the results.

**Don't use `-p burst`:** `burst` jobs get preempted. Ours were stopped after ~30 minutes, over and over, and most of each slot went to starting vLLM.

## Checks

Once `squeue -u $USER` is empty, run the settings block, then:

```bash
sacct -u $USER -S <submit date> -X -o JobID,State,ExitCode,Elapsed
grep -H "to go\|^done:\|agrees\|Traceback" slurm-<jobid>.out
for B in ddxplus bfcl; do for S in 0 1 2; do
F=$HANDOFF_RESULTS/q2_continue_teacher_proxy_student_gemma_think_${B}_seed${S}/items.jsonl
echo "$B seed $S: $( [ -f $F ] && wc -l < $F || echo 0 )"
done; done
```

- Jobs show `COMPLETED 0:0`. A BFCL part 1 may show `TIMEOUT`; that's fine if its part 2 completed.
- Each run has a `done:` line and no `Traceback`.
- Rows: 1764 for DDXPlus, 800 for BFCL.
- Take accuracies from the `done:` lines. In a resumed run, rows in `items.jsonl` aren't in stream order, so counting the first half by line position is wrong.
