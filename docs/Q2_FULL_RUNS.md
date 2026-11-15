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

**Avoid `-p burst`:** `burst` jobs can be preempted. Ours were stopped after ~30 minutes, over and over, and most of each slot went to starting vLLM. Other jobs have run 20 h on it untouched, so it varies (see [INSOMNIA.md](INSOMNIA.md)).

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

## Results (Nov 2026)

All 6 runs finished every task (DDXPlus 1764 rows, BFCL 800, no duplicates), with no failed requests and all rows from commit `52e9741`. That commit differs from Q1's `970b1e3` only in how a failed request is handled, and none failed, so the two are comparable. Each run resumed after `burst` preemptions or a time limit, which doesn't change results. 1–2 BFCL answers per seed stopped at the token limit (`length`) and count as wrong.

| Benchmark | Seed | Teacher, first half | Student, second half | Judge agreement: teacher | Judge agreement: student |
|---|---|---|---|---|---|
| DDXPlus | 0 | 76.0 | 73.1 | 77.8 | 73.6 |
| DDXPlus | 1 | 73.2 | 73.5 | 75.4 | 72.3 |
| DDXPlus | 2 | 74.0 | 71.3 | 75.5 | 70.6 |
| **DDXPlus** | **mean** | **74.4 ± 1.4** | **72.6 ± 1.2** | **76.2** | **72.2** |
| BFCL | 0 | 63.5 | 47.0 | 67.2 | 59.0 |
| BFCL | 1 | 61.2 | 48.5 | 69.0 | 61.5 |
| BFCL | 2 | 62.5 | 51.0 | 67.2 | 59.8 |
| **BFCL** | **mean** | **62.4 ± 1.2** | **48.8 ± 2.0** | **67.8** | **60.1** |
| MATH-500 | 0 | 98.8 | 91.6 | 98.8 | 94.4 |
| MATH-500 | 1 | 99.2 | 90.0 | 99.2 | 91.6 |
| MATH-500 | 2 | 98.4 | 92.8 | 98.8 | 94.8 |
| **MATH-500** | **mean** | **98.8 ± 0.4** | **91.5 ± 1.4** | **98.9** | **93.6** |
| Spider | 0 | 82.6 | 76.1 | 81.8 | 75.6 |
| Spider | 1 | 81.6 | 77.7 | 81.5 | 77.4 |
| Spider | 2 | 82.5 | 76.7 | 81.4 | 76.9 |
| **Spider** | **mean** | **82.2 ± 0.6** | **76.8 ± 0.8** | **81.6** | **76.6** |

Accuracy in %, mean ± sample std over seeds. Judge agreement is how often the judge's verdict matches the grader: the teacher judges the first half, the student the second.

Student on the second half, compared with the same student without the teacher ([STUDENT_BASELINE.md](STUDENT_BASELINE.md), [STUDENT_REASONING_BANK_BASELINE.md](STUDENT_REASONING_BANK_BASELINE.md)) and with Q1 ([Q1_FULL_RUNS.md](Q1_FULL_RUNS.md)):

| Benchmark | No memory | Own memory | Q1: teacher's memory, frozen | Q2: teacher's memory, student keeps learning |
|---|---|---|---|---|
| DDXPlus | 65.0 ± 1.1 | 66.9 ± 3.2 | 73.0 ± 1.1 | **72.6 ± 1.2** |
| BFCL | 44.8 ± 0.7 | 46.3 ± 2.2 | 48.3 ± 2.4 | **48.8 ± 2.0** |
| MATH-500 | 93.5 ± 1.7 | 91.9 ± 1.2 | 92.8 ± 1.2 | **91.5 ± 1.4** |
| Spider | 76.9 ± 0.6 | 76.3 ± 1.1 | 76.8 ± 0.4 | **76.8 ± 0.8** |

- **Q2 is the same as Q1:** −0.4 points on DDXPlus and +0.5 on BFCL, both well within the seed spread. When the student keeps adding to the teacher's memory, it neither helps nor hurts.
- **The teacher's memory still carries the gain:** DDXPlus +7.6 over no memory and +5.7 over the student's own memory; BFCL +4.0 and +2.5.
- **The student is a worse judge than the teacher:** 72 vs 76% agreement on DDXPlus, and 60 vs 68% on BFCL. So the memories it adds rest on noisier verdicts. This is a likely reason continuing to learn doesn't improve on frozen memory.
