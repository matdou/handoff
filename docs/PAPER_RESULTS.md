# Paper results: learning from the teacher, and the teacher on demand

> **These numbers are being redone.** Everything on this page comes from commit `9550536`, which ran tasks in batches of 16: a batch only read what earlier batches had stored. The code no longer has batches: the stream runs as if one task at a time, and a task reads what every task before it left (see the [README](../README.md#reasoningbank)). The 72 runs are being made again that way; until this note goes, the numbers and the description of the runs below are the earlier ones.

Teacher `teacher_proxy` and student `student_gemma_think`, both with thinking on. DDXPlus (1,764 tasks) and BFCL multi-turn (800 tasks), seeds 0, 1 and 2. This page has the numbers behind the paper's Tables 1–3 and Figure 1, the commands that produce them, and where the rows are. The appendix's numbers are in [PAPER_APPENDIX.md](PAPER_APPENDIX.md).

- **Part 1, a fixed handoff (Table 1).** The teacher works on the first 50% of the stream, then the memory is frozen and the student answers the last 50% alone. The conditions differ in who answers, judges and writes the memory on the first 50%:
  - `q1_frozen`: the teacher does all three.
  - `q3a_shadow` (shadow): both answer, the teacher judges both answers, and the student writes the memory items by contrasting them.
  - `q3b_reverse_shadow` (reverse shadow): the student answers, and the teacher judges the answer and writes the memory items.
- **Part 2, the teacher on demand (Tables 2 and 3, Figure 1).** There is no handoff. The teacher stays on call for the whole stream, but only works on the tasks that are new to the memory. The stream itself sets the similarity under which a task counts as new, so there is nothing to tune. `q3a_on_demand` and `q3b_on_demand` use Q3a's and Q3b's roles on the new tasks; the student answers every other task alone. See [How on demand works](#how-on-demand-works).

## Results (Nov 2026)

All 72 runs finished every task (DDXPlus 1,764 rows, BFCL 800), with no failed request. Tables 1–3, their differences, Figure 1 and the phase 2 scores at the bottom of this page are the output of `handoff.paper` (see [Tables](#tables)).

- **A gain** is the difference between two runs of the same seed, task by task, in points.
- **±** is the standard error of that mean difference. The tasks of one type in a seed (a diagnosis on DDXPlus, a scenario on BFCL) count as one group, because they read the same few memory items and go right or wrong together.
- **Teacher tokens** are the input and output tokens of every call the teacher makes (answers, verdicts, memory items), as a share of what its own ReasoningBank run spends on the whole stream.

### Table 1: the paradigms

Handoff after 50% of the stream. Accuracy (%) of the student alone on the last 50%, and in brackets the gain over the student's own ReasoningBank (`half_stream_student`: its memory is frozen at 50% too).

| | Answers / judges / writes | Teacher tokens (DDXPlus / BFCL) | DDXPlus | BFCL |
|---|---|---|---|---|
| Student, no memory | | none | 65.0 (−1.9 ± 1.6) | 44.8 (−1.5 ± 1.5) |
| Student's own ReasoningBank | student / student / student | none | 66.9 | 46.2 |
| Q1, plain handover | teacher / teacher / teacher | 50.0% / 50.3% | 73.0 (+6.0 ± 2.1) | 48.3 (+2.1 ± 1.5) |
| **Q3a, shadow** | both / teacher / student | 51.1% / 50.9% | 74.8 (+7.8 ± 1.9) | 50.1 (+3.8 ± 1.6) |
| **Q3b, reverse shadow** | student / teacher / teacher | 35.4% / 4.5% | 74.3 (+7.4 ± 1.8) | 48.9 (+2.7 ± 1.4) |
| The teacher itself | | all | 74.2 (+7.3 ± 2.3) | 62.5 (+16.2 ± 1.8) |

"The teacher itself" is the teacher's own ReasoningBank run (`full_stream_teacher`), scored on the same last 50%.

Differences, on the same tasks:

| | DDXPlus | BFCL |
|---|---|---|
| Q3a minus Q1 | +1.8 ± 1.3 | +1.8 ± 1.5 |
| Q3b minus Q1 | +1.4 ± 1.4 | +0.6 ± 1.4 |
| Q3a minus Q3b | +0.4 ± 1.0 | +1.2 ± 1.5 |

By seed, on the last 50%:

| Benchmark | Seed | No memory | Own ReasoningBank | Q1 | Q3a | Q3b | The teacher itself |
|---|---|---|---|---|---|---|---|
| DDXPlus | 0 | 64.6 | 65.6 | 73.1 | 73.8 | 74.7 | 74.6 |
| DDXPlus | 1 | 66.2 | 70.5 | 71.8 | 75.6 | 74.7 | 73.6 |
| DDXPlus | 2 | 64.2 | 64.6 | 74.0 | 74.8 | 73.6 | 74.4 |
| **DDXPlus** | **mean** | **65.0** | **66.9** | **73.0** | **74.8** | **74.3** | **74.2** |
| BFCL | 0 | 45.5 | 48.8 | 50.7 | 50.2 | 49.2 | 60.5 |
| BFCL | 1 | 44.5 | 44.8 | 48.2 | 49.5 | 50.2 | 64.0 |
| BFCL | 2 | 44.2 | 45.2 | 46.0 | 50.5 | 47.2 | 63.0 |
| **BFCL** | **mean** | **44.8** | **46.2** | **48.3** | **50.1** | **48.9** | **62.5** |

- **Both shadow designs teach the student.** Over its own memory it gains 7.8 ± 1.9 (Q3a) and 7.4 ± 1.8 (Q3b) points on DDXPlus, and 3.8 ± 1.6 and 2.7 ± 1.4 on BFCL. On DDXPlus the student alone scores what the teacher itself does (74.8 and 74.3 against 74.2).
- **Against the plain handover (Q1), the edge is not established at 50%:** +1.8 ± 1.3 and +1.8 ± 1.5 for Q3a, +1.4 ± 1.4 and +0.6 ± 1.4 for Q3b.
- **Q3b costs the least teacher work:** 35.4% of the teacher's tokens on DDXPlus and 4.5% on BFCL, against about 50% for Q1 and Q3a. In Q3b the teacher never answers a task.

### Table 2: the teacher on demand

Whole stream. Accuracy (%), and in brackets the gain over the student's own ReasoningBank (`full_stream_student`). In Q3a the teacher's answer is the one that counts on the tasks it works on.

| | Teacher on, DDXPlus (tasks / tokens) | DDXPlus | Teacher on, BFCL (tasks / tokens) | BFCL |
|---|---|---|---|---|
| Student's own ReasoningBank | none | 66.6 | none | 46.0 |
| **On demand, Q3a** | 12.5% / 13.7% | 74.2 (+7.6 ± 2.2) | 21.8% / 21.0% | 51.2 (+5.2 ± 1.1) |
| **On demand, Q3b** | 12.5% / 9.2% | 70.3 (+3.7 ± 2.0) | 21.8% / 2.0% | 49.2 (+3.2 ± 1.0) |
| Teacher's own ReasoningBank | all | 74.5 (+7.9 ± 2.3) | all | 62.1 (+16.1 ± 1.4) |

Differences, on the same tasks:

| | DDXPlus | BFCL |
|---|---|---|
| On demand Q3a minus the teacher's own | −0.3 ± 1.7 | −10.9 ± 1.2 |
| On demand Q3b minus the teacher's own | −4.2 ± 2.0 | −12.9 ± 1.4 |
| On demand, Q3a minus Q3b | +3.9 ± 1.8 | +2.0 ± 1.1 |

- **On DDXPlus with Q3a, on demand is level with the teacher's own run** (74.2 against 74.5), with the teacher working on one task in eight.
- **On BFCL the gains are smaller,** and far from the teacher's own run, which is 16.1 ± 1.4 points above the student's.
- **Q3b on BFCL costs 2.0% of the teacher's tokens,** because the teacher never answers. Q3a costs 21.0% there.

### Figure 1: the teacher disengages

On demand: the teacher's share of the tasks in each tenth of the stream (%), mean over the 3 seeds.

| Tenth | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| DDXPlus | 38 | 11 | 9 | 8 | 9 | 7 | 9 | 10 | 14 | 11 |
| BFCL | 59 | 42 | 35 | 28 | 18 | 17 | 6 | 8 | 4 | 2 |

The teacher works on 204, 233 and 227 of the 1,764 DDXPlus tasks (seeds 0, 1, 2), and on 174, 180 and 170 of the 800 BFCL tasks. The three on-demand conditions (Q3a, Q3b, Q1) call the same tasks new.

### Table 3: ablations

Whole stream. Gain over the student's own ReasoningBank. Each row gives the teacher the same share of the tasks.

| Teacher works on | Roles | Teacher tokens (DDXPlus / BFCL) | DDXPlus | BFCL |
|---|---|---|---|---|
| The new tasks (on demand) | Q3a | 13.7% / 21.0% | +7.6 ± 2.2 | +5.2 ± 1.1 |
| The new tasks (on demand) | Q3b | 9.2% / 2.0% | +3.7 ± 2.0 | +3.2 ± 1.0 |
| As many tasks, at random | Q3a | 13.3% / 22.1% | +2.9 ± 1.8 | +5.0 ± 1.1 |
| As many tasks, at random | Q3b | 9.1% / 2.1% | +2.7 ± 2.2 | +0.5 ± 1.1 |
| The new tasks | Q1 (the teacher answers and writes the memory) | 13.3% / 20.8% | +3.9 ± 2.0 | +6.9 ± 1.2 |

Differences, on the same tasks:

| | DDXPlus | BFCL |
|---|---|---|
| At random minus on demand, Q3a | −4.6 ± 1.8 | −0.2 ± 1.1 |
| At random minus on demand, Q3b | −0.9 ± 2.2 | −2.8 ± 1.0 |
| Q1 roles minus Q3a, on demand | −3.7 ± 1.5 | +1.7 ± 1.0 |
| Q1 roles minus Q3b, on demand | +0.2 ± 1.8 | +3.6 ± 1.1 |

By seed, on the whole stream:

| Benchmark | Seed | Student's own | On demand, Q3a | On demand, Q3b | At random, Q3a | At random, Q3b | On demand, Q1 | Teacher's own |
|---|---|---|---|---|---|---|---|---|
| DDXPlus | 0 | 66.6 | 75.5 | 70.7 | 70.3 | 67.6 | 71.5 | 75.9 |
| DDXPlus | 1 | 66.3 | 74.4 | 70.7 | 70.6 | 69.8 | 69.0 | 73.2 |
| DDXPlus | 2 | 67.0 | 72.7 | 69.4 | 67.9 | 70.7 | 71.1 | 74.5 |
| **DDXPlus** | **mean** | **66.6** | **74.2** | **70.3** | **69.6** | **69.4** | **70.6** | **74.5** |
| BFCL | 0 | 47.1 | 50.9 | 51.1 | 51.4 | 45.8 | 52.4 | 60.6 |
| BFCL | 1 | 45.6 | 51.2 | 48.5 | 52.1 | 48.5 | 52.9 | 63.1 |
| BFCL | 2 | 45.1 | 51.4 | 48.0 | 49.2 | 45.1 | 53.2 | 62.5 |
| **BFCL** | **mean** | **46.0** | **51.2** | **49.2** | **50.9** | **46.5** | **52.8** | **62.1** |

- **Picking the new tasks beats drawing as many at random in two of the four cells:** Q3a on DDXPlus (by 4.6 ± 1.8) and Q3b on BFCL (by 2.8 ± 1.0). The other two are ties.
- **Q1's roles on the same new tasks** are 3.7 ± 1.5 points below Q3a on DDXPlus at the same teacher cost. On BFCL they are the highest row: 3.6 ± 1.1 above Q3b, at ten times its teacher tokens, and 1.7 ± 1.0 above Q3a, which is not a clear gap.

## Conditions

One run per condition, benchmark and seed: 12 × 2 × 3 = 72 runs.

| Condition | What runs | Used in |
|---|---|---|
| `no_memory_student` | the student, no memory | Table 1 |
| `half_stream_student` | the student's own ReasoningBank on the first 50%, frozen for the last 50% | Table 1 (its gains are over this run) |
| `q1_frozen`, `q3a_shadow`, `q3b_reverse_shadow` | the handoff at 50%, with Q1's, Q3a's or Q3b's roles before it | Table 1 |
| `full_stream_teacher` | the teacher's own ReasoningBank on the whole stream | Tables 1 and 2, and the unit of teacher tokens |
| `full_stream_student` | the student's own ReasoningBank on the whole stream | Tables 2 and 3 (their gains are over this run) |
| `q3a_on_demand`, `q3b_on_demand` | the teacher on demand, with Q3a's or Q3b's roles on the new tasks | Tables 2 and 3, Figure 1 |
| `q3a_at_random`, `q3b_at_random` | ablation: the same roles on as many tasks, drawn at random | Table 3 |
| `q1_on_demand` | ablation: the teacher on demand with Q1's roles on the new tasks | Table 3 |

## Commands

Settings (every new shell, before `sbatch`) are those of `docs/Q3_A_FULL_RUNS.md` (removed with the earlier write-ups; in the history, up to commit `9550536`).

### Smoke test

Any condition runs on its first tasks with `--limit`.

```bash
sbatch -t 2:00:00 --gres=gpu:A6000:2 --exclude=ins082,ins091 infra/slurm/serve_and_run.sbatch student_gemma_think,teacher_proxy \
  uv run --no-sync python -m handoff.run --condition q3a_on_demand --student student_gemma_think --teacher teacher_proxy --benchmark ddxplus --limit 48
```

The log ends with a `done:` line, `on demand: ... of 48 tasks were new`, a `shadow` line and two `agrees` lines. `q3a_at_random` prints `at random: 4 of 48 tasks were drawn` instead.

### Full runs

The runs with one model need one GPU:

```bash
for B in ddxplus bfcl; do for S in 0 1 2; do
for C in no_memory_student half_stream_student full_stream_student; do
sbatch -t 6:00:00 --exclude=ins082,ins091 infra/slurm/serve_and_run.sbatch student_gemma_think \
  uv run --no-sync python -m handoff.run --condition $C --student student_gemma_think --benchmark $B --seed $S
done
sbatch -t 12:00:00 --exclude=ins082,ins091 infra/slurm/serve_and_run.sbatch teacher_proxy \
  uv run --no-sync python -m handoff.run --condition full_stream_teacher --teacher teacher_proxy --benchmark $B --seed $S
done; done
```

The runs with both models need two:

```bash
for C in q1_frozen q3a_shadow q3b_reverse_shadow q3a_on_demand q3b_on_demand q1_on_demand q3a_at_random q3b_at_random; do
for B in ddxplus bfcl; do for S in 0 1 2; do
sbatch -t 12:00:00 --gres=gpu:A6000:2 --exclude=ins082,ins091 infra/slurm/serve_and_run.sbatch student_gemma_think,teacher_proxy \
  uv run --no-sync python -m handoff.run --condition $C --student student_gemma_think --teacher teacher_proxy --benchmark $B --seed $S
done; done; done
```

That's 24 one-GPU jobs and 48 two-GPU jobs.

- **If a job hits its time limit,** submit the same command again: it resumes where it stopped, and resuming doesn't change the results.
- **The teacher's own BFCL run** takes about 19 h, more than `short` allows: it needs a second job, or `-p burst --qos=burst` (see [INSOMNIA.md](INSOMNIA.md)).
- **The at-random runs need no share on the command line.** The share of the tasks that on demand gave the teacher is in their condition file, by benchmark and seed.

Hours with tasks finishing, per run (vLLM's start not included):

| Condition | DDXPlus | BFCL |
|---|---|---|
| `no_memory_student` | 0.5 | 1.0 |
| `half_stream_student` | 1.2–1.3 | 2.4–2.8 |
| `full_stream_student` | 2.0 | 3.6–3.8 |
| `full_stream_teacher` | 7.3–7.9 | 19.2–19.7 |
| `q1_frozen` | 4.0–4.2 | 8.8–10.4 |
| `q3a_shadow` | 4.1–4.6 | 9.6–11.1 |
| `q3b_reverse_shadow` | 3.2–3.4 | 2.8 |
| `q3a_on_demand`, `q3a_at_random` | 3.3–3.6 | 5.7–7.0 |
| `q3b_on_demand`, `q3b_at_random` | 2.8–3.5 | 3.2–3.9 |
| `q1_on_demand` | 4.1–4.5 | 4.7–5.0 |

The on-demand and at-random runs were made two per job, sharing the two servers, so each would be faster alone.

### Checks

Once `squeue -u $USER` is empty:

```bash
grep -H "to go\|^done:\|^on demand\|^at random\|^shadow\|agrees\|Traceback" slurm-<jobid>.out
wc -l $HANDOFF_RESULTS/*_seed?/items.jsonl
```

- Each run's last log has a `done:` line and no `Traceback`. The on-demand runs also have an `on demand:` line, and the at-random runs an `at random:` line.
- Rows: 1764 for DDXPlus, 800 for BFCL.
- A job's state is not proof that its run finished: count the rows.

### Tables

Copy the run folders to a machine with the repo, then:

```bash
uv run python -m handoff.paper <results_dir> [<results_dir> ...]
```

It prints Tables 1–3 with their differences, Figure 1's numbers and the [phase 2 scores](#phase-2-only-the-students-answers-in-the-on-demand-runs) as on this page, and stops if a run is missing or incomplete. Each run is read from the first directory that has all of its rows.

## How on demand works

- **The rule.** Before each task, retrieval finds the most similar stored task, as in any ReasoningBank run (`top_k: 1`). The task is new if nothing is stored yet, or if that similarity is below the cut-off.
- **A new task** gets the condition's phase 1 roles, and the memory items written from it are stored.
- **Any other task** goes to the student alone (phase 2's roles), which answers with the memory items of the most similar stored task. The answer isn't judged and nothing is stored.
- **The stream sets the cut-off.** A task's similarity to the most similar earlier task is high when a task of its kind came before, and low when it is the first of its kind. The cut-off is the point that best divides those similarities into the two groups, among the tasks seen so far (Otsu's method: `split` and `MemoryBank.stream_cutoffs` in `src/handoff/memory.py`). It is set again at every batch and only reads tasks that have already arrived.
- **Where it ends up.** It starts at 0.74–0.80 on DDXPlus and 0.62–0.68 on BFCL (second batch), and ends at 0.83–0.85 and 0.82–0.83.
- **Batches.** Tasks run 16 at a time, and a batch only sees what earlier batches stored (`batch_size` in `configs/memory/reasoningbank.yaml`). The first batch has no cut-off yet, so its 16 tasks are all new, and two similar tasks in one batch are both new.
- **Only new tasks are stored.** The memory ends with the items of 204–233 DDXPlus tasks and 170–180 BFCL tasks, against 1,764 and 800 in a full ReasoningBank run.
- **Rows.** `new` says which way a task went, and `cutoff` where the cut-off was (`null` in the first batch). Every row is `phase` 1. A new task's row is a phase 1 row of its roles: in Q3a its fields are the teacher's, and the student's attempt is in `shadow`. Any other row is the student's, with `judge` and `extractor` empty.
- **At random.** `q3a_at_random` and `q3b_at_random` give phase 1's roles a share of the tasks drawn with the seed, whatever the tasks are; both draw the same tasks. A row's `drawn` says which way its task went. The shares (`at_random` in the condition files) are what on demand gives the teacher on each stream, counted from the task embeddings before the runs: 205, 233 and 227 DDXPlus tasks and 174, 179 and 170 BFCL tasks. The on-demand runs themselves called 204, 233 and 227, and 174, 180 and 170 tasks new: a run embeds the tasks itself, and its similarities differ from the saved ones in the last digits.

## Where the rows are

On Insomnia. The class-folder paths are under `/insomnia001/depts/edu/COMSE6998_008_2026_3/` and readable by `somedu`. The commit is the one each row records.

| Runs | Folder | Commit | Made |
|---|---|---|---|
| `no_memory_student`, `half_stream_student` on DDXPlus | `mm5166/results_student_baselines/` | `064f3b2` | Oct 27 |
| `no_memory_student`, `half_stream_student` on BFCL | `/insomnia001/home/mm5166/results_bfcl_rerun/` (a home folder) | `6ff7016` | Oct 28 |
| `q1_frozen` | `rk3443/results/` | `970b1e3` | Nov 2–4 |
| `full_stream_student` | `mgd2163/results_nov/` | `aeaab39` | Nov 8 |
| `q3b_reverse_shadow`, `full_stream_teacher` | `mgd2163/results_nov/` | `e0fe613` (seed 0), `aeaab39` (seeds 1, 2) | Nov 3–8 |
| `full_stream_teacher` on BFCL, seeds 1 and 2 | `mm5166/results_full_stream/` | `aeaab39`, then `0f52361` and `731af5f` | finished Nov 18, from a copy of the 410 and 383 rows in `results_nov` |
| `q3a_shadow` | `mm5166/results/` | `7fc86ad` | Nov 10 |
| `q3a_on_demand`, `q3b_on_demand`, `q1_on_demand`, `q3a_at_random`, `q3b_at_random` | `mm5166/results_full_stream/` | `3c911a1` | Nov 20–21 |

- **Cut off at the token limit** (`length`, counted as wrong), on BFCL only: 6 answers in the teacher's own runs, 2 in Q1's, 6 in Q3a's and 1 in `q1_on_demand`'s.
- **Unreadable verdicts** (counted as a failure, as in the run), on BFCL only: 5 in `half_stream_student`, 11 in `full_stream_student`, 3 in the teacher's own runs, 2 in Q1's and 1 in Q3a's.

**The on-demand and at-random rows carry the names the code gave them then.** At `3c911a1`, on demand and at random were options of `handoff.run` rather than conditions: `--handoff-at 1 --on-demand stream`, or `--handoff-at 1 --at-random <share>`, on `q3a_shadow`, `q3b_reverse_shadow` or `q1_frozen`. They are conditions now and the options are gone, but a run does the same:
- Run on the six streams with stand-in models and the saved task embeddings, the two versions write the same rows in all 30 runs, field for field (the run's name, commit and time aside).
- Against the paper's rows, the at-random conditions draw the same tasks in all 12 runs, and on demand calls the same tasks new but for 0 to 3 per run (the embeddings' last digits again).

To score those rows with `handoff.paper`, link them under the names this commit gives them, in a copy of `results_full_stream`:

```bash
T=teacher_proxy_student_gemma_think
for B in ddxplus bfcl; do for S in 0 1 2; do
ln -s q3a_shadow_${T}_${B}_seed${S}_handoff1_ondemandstream q3a_on_demand_${T}_${B}_seed${S}
ln -s q3b_reverse_shadow_${T}_${B}_seed${S}_handoff1_ondemandstream q3b_on_demand_${T}_${B}_seed${S}
ln -s q1_frozen_${T}_${B}_seed${S}_handoff1_ondemandstream q1_on_demand_${T}_${B}_seed${S}
ln -s q3a_shadow_${T}_${B}_seed${S}_handoff1_atrandom* q3a_at_random_${T}_${B}_seed${S}
ln -s q3b_reverse_shadow_${T}_${B}_seed${S}_handoff1_atrandom* q3b_at_random_${T}_${B}_seed${S}
done; done
```

Our jobs were also queued differently from the commands above. The A6000 nodes were full, so each run was a chain of jobs under one job name, with `--dependency=singleton` and `-t <limit> --time-min=1:30:00`: Slurm starts such a job in any free gap of 1.5 h or more, and each job resumes the run.

## Phase 2 only: the student's answers in the on-demand runs

In an on-demand run, phase 2's roles are the student alone, on every task that is not new (see [How on demand works](#how-on-demand-works)). The whole-stream scores of Tables 2 and 3 count those answers together with the answers on the new tasks, which are the teacher's in Q3a and Q1. Here only phase 2's tasks are scored, so every answer is the student's: it is not judged, and nothing is stored from it. The at-random runs are scored the same way, on the tasks that were not drawn.

- **Share of the tasks:** how many of the stream's tasks, or of its last 50%, phase 2's roles answer.
- **Accuracy (%)** is over the three seeds' tasks together.
- **The gain, in brackets,** is over the student's own ReasoningBank (`full_stream_student`) on the same tasks. On demand and at random leave different tasks to the student, so compare their gains, not their accuracies.

### Whole stream

| | DDXPlus: share of the tasks | DDXPlus | BFCL: share of the tasks | BFCL |
|---|---|---|---|---|
| On demand, Q3a | 87.5% | 75.1 (+7.8 ± 2.3) | 78.2% | 47.6 (+2.0 ± 1.2) |
| On demand, Q3b | 87.5% | 71.8 (+4.5 ± 2.1) | 78.2% | 49.5 (+3.9 ± 1.2) |
| On demand, Q1 | 87.5% | 71.4 (+4.1 ± 2.0) | 78.2% | 49.3 (+3.7 ± 1.3) |
| At random, Q3a | 87.4% | 69.1 (+2.5 ± 1.8) | 78.2% | 48.2 (+2.1 ± 1.1) |
| At random, Q3b | 87.4% | 69.3 (+2.7 ± 2.2) | 78.2% | 46.2 (+0.1 ± 1.2) |

By run, with the number of tasks phase 2's roles answer (the three on-demand conditions call the same tasks new, and the two at-random ones draw the same tasks):

| Benchmark | Seed | On demand, Q3a | On demand, Q3b | On demand, Q1 | Tasks, on demand | At random, Q3a | At random, Q3b | Tasks, at random |
|---|---|---|---|---|---|---|---|---|
| DDXPlus | 0 | 76.1 | 72.4 | 72.6 | 1,560 of 1,764 | 69.9 | 67.7 | 1,559 |
| DDXPlus | 1 | 75.6 | 72.4 | 69.9 | 1,531 | 70.3 | 69.4 | 1,531 |
| DDXPlus | 2 | 73.5 | 70.6 | 71.8 | 1,537 | 67.0 | 70.8 | 1,537 |
| BFCL | 0 | 47.8 | 52.2 | 49.5 | 626 of 800 | 47.8 | 44.7 | 626 |
| BFCL | 1 | 47.4 | 48.1 | 48.9 | 620 | 49.3 | 48.5 | 621 |
| BFCL | 2 | 47.6 | 48.3 | 49.5 | 630 | 47.6 | 45.6 | 630 |

### Last 50% of the stream

The same, on phase 2's tasks among the last 50% of the stream only.

| | DDXPlus: share of the tasks | DDXPlus | BFCL: share of the tasks | BFCL |
|---|---|---|---|---|
| On demand, Q3a | 89.8% | 74.7 (+7.4 ± 2.2) | 92.5% | 49.0 (+1.4 ± 1.6) |
| On demand, Q3b | 89.8% | 71.3 (+4.1 ± 2.1) | 92.5% | 49.7 (+2.2 ± 1.6) |
| On demand, Q1 | 89.8% | 70.7 (+3.5 ± 1.8) | 92.5% | 50.2 (+2.6 ± 1.7) |
| At random, Q3a | 86.7% | 70.2 (+3.7 ± 2.0) | 77.2% | 49.4 (+1.0 ± 1.6) |
| At random, Q3b | 86.7% | 71.9 (+5.4 ± 2.3) | 77.2% | 49.0 (+0.5 ± 1.6) |

By run:

| Benchmark | Seed | On demand, Q3a | On demand, Q3b | On demand, Q1 | Tasks, on demand | At random, Q3a | At random, Q3b | Tasks, at random |
|---|---|---|---|---|---|---|---|---|
| DDXPlus | 0 | 74.6 | 71.5 | 71.6 | 811 of 882 | 72.6 | 70.5 | 777 |
| DDXPlus | 1 | 75.3 | 73.0 | 69.6 | 770 | 71.3 | 72.2 | 759 |
| DDXPlus | 2 | 74.1 | 69.6 | 70.9 | 795 | 66.6 | 73.1 | 758 |
| BFCL | 0 | 49.6 | 50.4 | 50.7 | 371 of 400 | 48.9 | 46.9 | 307 |
| BFCL | 1 | 48.6 | 49.2 | 48.1 | 364 | 48.7 | 51.3 | 306 |
| BFCL | 2 | 48.8 | 49.6 | 51.7 | 375 | 50.6 | 48.7 | 314 |

- **On DDXPlus the gains are the student's own.** On phase 2's tasks alone they are what the whole stream shows: +7.8 ± 2.3 against +7.6 ± 2.2 for Q3a, and +4.5 ± 2.1 against +3.7 ± 2.0 for Q3b.
- **On BFCL with Q3a, most of the whole-stream gain is the teacher's answers.** Alone, the student gains 2.0 ± 1.2 points, against 5.2 ± 1.1 on the whole stream. With Q3b every answer is the student's, and it gains 3.9 ± 1.2 alone.
- **On the last 50% the picture is the same on DDXPlus.** On BFCL the gains there are small against their errors (+1.4 ± 1.6 and +2.2 ± 1.6).
- **On demand leaves the teacher fewer of the late tasks than at random does:** phase 2's roles answer 89.8% of DDXPlus's last 50% and 92.5% of BFCL's on demand, against 86.7% and 77.2% at random.
