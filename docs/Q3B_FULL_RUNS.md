# Q3b full runs: BFCL and DDXPlus

Teacher `teacher_proxy` and student `student_gemma_think`, both with thinking on. Condition `q3b_reverse_shadow`, seeds 0, 1 and 2. On the first half the student answers, and the teacher judges each answer and writes the memory; the teacher never answers a task. On the second half the student answers with that memory frozen, as in Q1.

Raw rows: `/insomnia001/depts/edu/COMSE6998_008_2026_3/mgd2163/results_nov/` (readable by `somedu`).

## Command

Settings as in [SHARING_MODELS.md](SHARING_MODELS.md) step 5, or `HANDOFF_RESULTS=~/results VLLM_CACHE_ROOT=~/vllm_cache HF_HUB_OFFLINE=1` with your own models.

```bash
for B in ddxplus bfcl; do for S in 0 1 2; do
sbatch -A edu -p short --qos=free -t 8:00:00 --gres=gpu:A6000:2 --exclude=ins082,ins091 \
  infra/slurm/serve_and_run.sbatch student_gemma_think,teacher_proxy \
  uv run --no-sync python -m handoff.run --condition q3b_reverse_shadow --student student_gemma_think --teacher teacher_proxy --benchmark $B --seed $S
done; done
```

Each took about 3 h (DDXPlus 3.4 h, BFCL 3 h at seed 0). If a job hits its limit, submit the same command again: it resumes.

## Results (Nov 2026)

All 6 runs finished every task (DDXPlus 1764 rows, BFCL 800), with no failed requests.

| Benchmark | Seed | Student, first half | Student, second half | Judge agreement (teacher, first half) |
|---|---|---|---|---|
| DDXPlus | 0 | 74.8 | 74.7 | 79.6 |
| DDXPlus | 1 | 70.9 | 74.7 | 77.3 |
| DDXPlus | 2 | 74.6 | 73.6 | 79.5 |
| **DDXPlus** | **mean** | **73.4 ± 2.2** | **74.3 ± 0.6** | **78.8** |
| BFCL | 0 | 43.5 | 49.2 | 70.8 |
| BFCL | 1 | 47.2 | 50.2 | 67.8 |
| BFCL | 2 | 45.5 | 47.2 | 63.8 |
| **BFCL** | **mean** | **45.4 ± 1.9** | **48.9 ± 1.5** | **67.5** |

Accuracy in %, mean ± sample std over seeds.

Student on the second half, with the same student without the teacher ([STUDENT_BASELINE.md](STUDENT_BASELINE.md), [STUDENT_REASONING_BANK_BASELINE.md](STUDENT_REASONING_BANK_BASELINE.md)) and with Q1 ([Q1_FULL_RUNS.md](Q1_FULL_RUNS.md)):

| Benchmark | No memory | Own memory | Q1: teacher answers | Q3b: teacher judges the student |
|---|---|---|---|---|
| DDXPlus | 65.0 ± 1.1 | 66.9 ± 3.2 | 73.0 ± 1.1 | **74.3 ± 0.6** |
| BFCL | 44.8 ± 0.7 | 46.3 ± 2.2 | 48.3 ± 2.4 | **48.9 ± 1.5** |

- **Q3b matches Q1.** Paired by seed, Q3b minus Q1 is +1.6, +2.9 and −0.4 on DDXPlus (mean +1.4), and −1.6, +2.0 and +1.2 on BFCL (mean +0.5): within the seed spread.
- **For much less teacher work.** The teacher judges and writes memory but never answers. On the first half (seed 0, token counts priced at Gemini 3.8 Flash rates), Q3b's teacher costs 72% of Q1's on DDXPlus ($7.11 vs $9.89) and 15% on BFCL ($4.61 vs $30.42), where answering re-sends a long tool conversation at every step.
- **The student gains before the handoff too.** On DDXPlus its first half is at 73.4, against 64.7 with no memory.
- **BFCL stays far below the teacher** (about 49 vs 63–65 for the 31B alone), and the teacher's verdicts match the grader less often there (67.5% vs 78.8%).
