# Q3a full runs: BFCL and DDXPlus

Teacher `teacher_proxy` and student `student_gemma_think`, both with thinking on. Condition `q3a_shadow` (shadow mode), seeds 0, 1 and 2.
- **First half:** the teacher and the student both answer each task, with the same memory items. The teacher judges both answers, and the student writes the memory items by contrasting its answer with the teacher's.
- **Second half:** the student answers alone, with that memory frozen.

Unlike Q1 and Q2, the student writes all the memory; the teacher only answers and judges. See [How shadow mode works](#how-shadow-mode-works) for the details.

Run steps 0–4 of [SHARING_MODELS.md](SHARING_MODELS.md) once first. They're kept across logins; rerun them only if:
- someone pushed new code to `master`: step 0 (`git pull`), but not while your jobs are running or queued;
- that code changed `pyproject.toml`: step 3, to update your environment;
- the teammate moved or deleted their models: step 1's checks fail, and you need another source.

Code from before shadow mode was added stops with `Phases with several actors (q3a_shadow) aren't supported yet.`; then run step 0.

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

If the class volume has room (`df -h /insomnia001/depts/edu/COMSE6998_008_2026_3`) and you set up your environment there ([INSOMNIA.md](INSOMNIA.md)), you can instead keep everything in your class folder and read only the models from a teammate:

```bash
unset HANDOFF_RESULTS VLLM_CACHE_ROOT
export HF_HUB_CACHE=/insomnia001/depts/edu/COMSE6998_008_2026_3/<tm>/hf/hub HF_HUB_OFFLINE=1
source infra/env.sh
```

The runs below were made this way.

## Smoke test (6 tasks per benchmark, up to ~1 h)

```bash
for B in ddxplus bfcl; do
sbatch -t 2:00:00 --gres=gpu:A6000:2 --exclude=ins082,ins091,ins094 infra/slurm/serve_and_run.sbatch student_gemma_think,teacher_proxy \
  uv run --no-sync python -m handoff.run --condition q3a_shadow --student student_gemma_think --teacher teacher_proxy --benchmark $B --limit 6
done
```

Each log should end with four lines:
- `done: accuracy ..., first half ..., second half ...`: the teacher's accuracy on the first half, the student's on the second.
- `shadow (student_gemma_think): accuracy ... (3 tasks)`: the student's on the first half.
- `judge agrees with the grader on ... of 3 tasks` and `judge on the shadow's answers agrees with the grader on ... of 3 tasks`: the teacher judges both answers.

The accuracies mean nothing at 6 tasks. `ins094` is excluded because a smoke run there started vLLM, then answered no request for over an hour (Nov 2026).

## Command

```bash
for S in 0 1 2; do
sbatch -t 10:00:00 --gres=gpu:A6000:2 --exclude=ins082,ins091,ins094 infra/slurm/serve_and_run.sbatch student_gemma_think,teacher_proxy \
  uv run --no-sync python -m handoff.run --condition q3a_shadow --student student_gemma_think --teacher teacher_proxy --benchmark ddxplus --seed $S
J=$(sbatch --parsable -t 12:00:00 --gres=gpu:A6000:2 --exclude=ins082,ins091,ins094 infra/slurm/serve_and_run.sbatch student_gemma_think,teacher_proxy \
  uv run --no-sync python -m handoff.run --condition q3a_shadow --student student_gemma_think --teacher teacher_proxy --benchmark bfcl --seed $S)
echo "Submitted batch job $J (bfcl seed $S, part 1)"
sbatch -t 8:00:00 --dependency=afterany:$J --gres=gpu:A6000:2 --exclude=ins082,ins091,ins094 infra/slurm/serve_and_run.sbatch student_gemma_think,teacher_proxy \
  uv run --no-sync python -m handoff.run --condition q3a_shadow --student student_gemma_think --teacher teacher_proxy --benchmark bfcl --seed $S
done
```

This submits 9 jobs: one per DDXPlus seed, and two per BFCL seed.
- **DDXPlus** took 4.3–4.7 h per seed.
- **BFCL** took 9.9–11.2 h per seed, so part 1 finished everything. It can take over 12 h, the limit on `short`, so part 2 waits (`Dependency`) until part 1 ends, then resumes where it stopped.
- **If part 1 finishes everything**, part 2 still starts vLLM before printing `800 done, 0 to go`, which can hold two GPUs for up to an hour. Once part 1's `items.jsonl` has 800 rows, `scancel` part 2. If it runs anyway and fails, nothing is lost.

If a job hits its time limit, submit the same command again: it resumes where it stopped. Resuming doesn't change the results. Avoid `-p burst`, whose jobs can be preempted over and over (see [Q2_FULL_RUNS.md](Q2_FULL_RUNS.md)).

## Checks

Once `squeue -u $USER` is empty, run the settings block, then:

```bash
sacct -u $USER -S <submit date> -X -o JobID,State,ExitCode,Elapsed
grep -H "to go\|^done:\|^shadow\|agrees\|Traceback" slurm-<jobid>.out
for B in ddxplus bfcl; do for S in 0 1 2; do
F=$HANDOFF_RESULTS/q3a_shadow_teacher_proxy_student_gemma_think_${B}_seed${S}/items.jsonl
echo "$B seed $S: $( [ -f $F ] && wc -l < $F || echo 0 )"
done; done
```

- Jobs show `COMPLETED 0:0`. A BFCL part 1 may show `TIMEOUT`; that's fine if its part 2 completed.
- Each run has a `done:` line, a `shadow` line, two `agrees` lines, and no `Traceback`.
- Rows: 1764 for DDXPlus, 800 for BFCL.
- Take accuracies from these lines. In a resumed run, rows in `items.jsonl` aren't in stream order, so counting the first half by line position is wrong.

## Results (Nov 2026)

All 6 runs finished every task in one job each (DDXPlus 1764 rows, BFCL 800, no duplicates), with no failed requests and all rows from commit `7fc86ad`. That's the commit that added shadow mode, before this doc was added to it; the code is the same.
- **Cut off at the token limit** (`length`, counted as wrong): on BFCL, 1–3 of the teacher's answers per seed and 1 of the student's in all. None on DDXPlus.
- **Unreadable verdicts:** one, on BFCL seed 2. It counts as a failure, as in the run.

| Benchmark | Seed | Teacher, first half | Student, first half | Student, second half | Judge agreement: teacher's answers | Judge agreement: student's answers |
|---|---|---|---|---|---|---|
| DDXPlus | 0 | 76.3 | 74.9 | 73.8 | 77.7 | 79.3 |
| DDXPlus | 1 | 74.7 | 72.0 | 75.6 | 76.9 | 76.1 |
| DDXPlus | 2 | 77.4 | 75.3 | 74.8 | 78.7 | 79.5 |
| **DDXPlus** | **mean** | **76.2 ± 1.4** | **74.1 ± 1.8** | **74.8 ± 0.9** | **77.7** | **78.3** |
| BFCL | 0 | 63.0 | 46.0 | 50.2 | 67.0 | 69.8 |
| BFCL | 1 | 63.5 | 48.5 | 49.5 | 69.3 | 68.8 |
| BFCL | 2 | 57.0 | 44.8 | 50.5 | 67.2 | 70.8 |
| **BFCL** | **mean** | **61.2 ± 3.6** | **46.4 ± 1.9** | **50.1 ± 0.5** | **67.8** | **69.8** |

Accuracy in %, mean ± sample std over seeds; per-seed values are the log lines'. On the first half, the student answers alongside the teacher, and its accuracy is the `shadow` line. Judge agreement is how often the judge's verdict matches the grader; the teacher judges both answers.

Student on the second half, compared with the same student without the teacher ([STUDENT_BASELINE.md](STUDENT_BASELINE.md), [STUDENT_REASONING_BANK_BASELINE.md](STUDENT_REASONING_BANK_BASELINE.md)) and with Q1 and Q2 ([Q1_FULL_RUNS.md](Q1_FULL_RUNS.md), [Q2_FULL_RUNS.md](Q2_FULL_RUNS.md)):

| Benchmark | No memory | Own memory | Q1: teacher's memory, frozen | Q2: teacher's memory, student keeps learning | Q3a: student's memory from contrasting with the teacher |
|---|---|---|---|---|---|
| DDXPlus | 65.0 ± 1.1 | 66.9 ± 3.2 | 73.0 ± 1.1 | 72.6 ± 1.2 | **74.8 ± 0.9** |
| BFCL | 44.8 ± 0.7 | 46.3 ± 2.2 | 48.3 ± 2.4 | 48.8 ± 2.0 | **50.1 ± 0.5** |

- **Q3a matches or beats Q1, though the student writes all the memory.** +1.8 points on DDXPlus (+0.7, +3.8 and +0.8 by seed; runs with the same seed answer the same tasks) and +1.8 on BFCL (−0.5, +1.3 and +4.5). That's within the seed spread, so with 3 seeds it's not a clear win. Over no memory: +9.8 on DDXPlus and +5.3 on BFCL.
- **The student already gains while it learns.** On the first half, answering with the memory it's building, it scores 74.1 on DDXPlus and 46.4 on BFCL. On the same half it scores 64.7 ± 0.3 and 43.5 ± 1.4 with no memory, and 66.5 ± 0.6 and 41.5 ± 1.3 with its own self-judged memory.
- **The contrast has more to work with on BFCL.** Teacher and student give different answers on 83% of BFCL first-half tasks, but on only 9–10% of DDXPlus ones. The teacher is right where the student is wrong on 72–88 of 400 BFCL tasks per seed, and on 29–44 of 882 DDXPlus tasks.
- **The teacher, now reading the student's memory,** scores 76.2 on DDXPlus (Q1: 74.9) and 61.2 ± 3.6 on BFCL (Q1: 62.4 ± 1.0). The BFCL spread comes from seed 2, at 57.0 against 63.2 in Q1; one seed can't tell whether the student's memory hurt it.
- **The teacher judges the student's answers as reliably as its own:** 78.3 vs 77.7% agreement on DDXPlus, and 69.8 vs 67.8% on BFCL, as in Q1 (76.1, 67.9). It approves fewer of them: 93.6 vs 96.9% on DDXPlus, and 61.3 vs 82.3% on BFCL.

## How shadow mode works

- **The teacher reads the student's memory too.** Both answer each task with the same retrieved memory items, which the student wrote on earlier tasks. The proposal doesn't say whether the teacher should see memory. Giving both the same input means their answers differ only by the model.
- **Who does what:** the teacher judges both answers. The student, as extractor, sees both answers with their verdicts and writes at most 3 memory items from how they differ. The prompt is `CONTRAST` in `src/handoff/reasoningbank.py`, adapted from ReasoningBank's prompt for several trajectories.
- **Each answer gets half the usual space in the extractor's prompt.** The extractor sees the last 6,000 characters of each answer, half of the 12,000 a single answer gets in Q1 and Q2. The judge still sees 12,000, as in Q1 and Q2. BFCL conversations run about 1 character per token, so two full ones plus their verdicts could overflow the 32k context.
  - On BFCL, 110–119 of 400 first-half tasks per seed had an answer over 6,000 characters, so the extractor saw only its end. 41–58 answers per seed and model were over 12,000 and would be clipped in Q1 and Q2 too.
  - The largest extractor prompt was 12.8k tokens.
- **Rows:** a row's fields are the teacher's, so `correct` on the first half is the teacher's. The student's attempt and the verdict on it are in the row's `shadow`.
