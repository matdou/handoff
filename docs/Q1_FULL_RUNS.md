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

## Results (Nov 2026)

All 6 runs finished every task (DDXPlus 1764 rows, BFCL 800), with no failed requests and all rows from commit `970b1e3`. The teacher solves the first half and builds memory; the student answers the second half with that memory frozen.

| Benchmark | Seed | Teacher, first half | Student, second half | Judge agreement |
|---|---|---|---|---|
| DDXPlus | 0 | 75.7 | 73.1 | 77.1 |
| DDXPlus | 1 | 72.9 | 71.8 | 74.1 |
| DDXPlus | 2 | 76.2 | 74.0 | 77.2 |
| **DDXPlus** | **mean** | **74.9 ± 1.8** | **73.0 ± 1.1** | **76.1** |
| BFCL | 0 | 61.3 | 50.7 | 69.5 |
| BFCL | 1 | 62.7 | 48.2 | 66.5 |
| BFCL | 2 | 63.2 | 46.0 | 67.8 |
| **BFCL** | **mean** | **62.4 ± 1.0** | **48.3 ± 2.4** | **67.9** |
| MATH-500 | 0 | 98.8 | 92.8 | 99.2 |
| MATH-500 | 1 | 98.8 | 91.6 | 98.8 |
| MATH-500 | 2 | 97.6 | 94.0 | 98.8 |
| **MATH-500** | **mean** | **98.4 ± 0.7** | **92.8 ± 1.2** | **98.9** |
| Spider | 0 | 82.0 | 77.0 | 80.7 |
| Spider | 1 | 81.7 | 77.1 | 81.7 |
| Spider | 2 | 82.8 | 76.4 | 81.6 |
| **Spider** | **mean** | **82.2 ± 0.6** | **76.8 ± 0.4** | **81.3** |

Accuracy in %, mean ± sample std over seeds. Judge agreement is how often the teacher's judge matches the grader on the first half.

Student on the second half, compared with the same student without the teacher ([STUDENT_BASELINE.md](STUDENT_BASELINE.md), [STUDENT_REASONING_BANK_BASELINE.md](STUDENT_REASONING_BANK_BASELINE.md)):

| Benchmark | No memory | Own memory | Teacher's memory (Q1) |
|---|---|---|---|
| DDXPlus | 65.0 ± 1.1 | 66.9 ± 3.2 | **73.0 ± 1.1** (+8.0 / +6.1) |
| BFCL | 44.8 ± 0.7 | 46.3 ± 2.2 | **48.3 ± 2.4** (+3.5 / +2.0) |
| MATH-500 | 93.5 ± 1.7 | 91.9 ± 1.2 | **92.8 ± 1.2** (−0.7 / +0.9) |
| Spider | 76.9 ± 0.6 | 76.3 ± 1.1 | **76.8 ± 0.4** (−0.1 / +0.5) |

- **DDXPlus:** the handoff clearly helps. The student gains 8 points over no memory and 6 over its own memory, well beyond the seed spread.
- **BFCL:** a smaller gain. +3.5 over no memory, but only +2.0 over its own memory, within the seed spread. The student stays far below the teacher (48 vs 62).
- The BFCL runs hit the 8 h limit once and were resumed (272, 352 and 336 tasks done). Resuming doesn't change results. One BFCL answer each in seeds 0 and 2 stopped at the token limit (`length`), and counts as wrong.
