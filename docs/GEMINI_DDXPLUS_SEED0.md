# Gemini teacher on DDXPlus, seed 0

Teacher `teacher_flash_38_vertex` (Gemini 3.8 Flash on Agent Platform). Students `student_gemma_think` (Gemma 4 E4B, thinking on) and `teacher_proxy` (Gemma 4 31B, used here as a student). DDXPlus (1,764 tasks), seed 0, the same stream as [PAPER_RESULTS.md](PAPER_RESULTS.md). The runs with the earlier teacher, Gemma 4 31B (`teacher_proxy`), are the paper's seed 0 rows, rescored here from the same files.

The handoff is at 50%, so as in the paper's Table 1, every score below is the **accuracy (%) on the last 50% of the stream** (882 tasks), unless a column says otherwise. "With memory" is `full_stream_teacher` for a teacher and `half_stream_student` for a student (its memory frozen at 50%, like the handoffs').

- **A gain** is the difference between two runs, task by task, in points.
- **±** is the standard error of that mean difference, with the tasks of one diagnosis counted as one group (as in the paper). With one seed and 49 diagnoses it is wider than the paper's three-seed ±.
- **Teacher tokens** are the input and output tokens (thinking included) of every call Gemini makes, as a share of what its own ReasoningBank run (`full_stream_teacher`) spends.

## Results (Nov 2026)

Status on Nov 26: all 8 Gemini runs have finished, every task with no failed request. Error bars and judging numbers below cover the runs finished on Nov 25; the Gemma 4 31B runs (Q1, Q3a, Q3b) are in the tables above, the scores by half and the token table. The first try at them was hit by Gemini's rate limit and restarted (see [Lessons for the next seeds](#lessons-for-the-next-seeds)).

### 1. Teacher baselines: Gemini 3.8 Flash

| Run | 2nd half |
|---|---|
| No memory (`no_memory_teacher`) | 81.0 |
| With memory (`full_stream_teacher`) | 81.7 |

With memory minus without: +0.8 ± 1.5. Memory does not change Gemini's own score on DDXPlus.

### 2. Student baselines: Gemma 4 E4B

| Run | 2nd half |
|---|---|
| No memory (`no_memory_student`) | 64.6 |
| With memory (`half_stream_student`) | 65.6 |

### 3. Student baselines: Gemma 4 31B

| Run | 2nd half |
|---|---|
| No memory (`no_memory_teacher`) | 72.0 |
| With memory (`half_stream_student`) | 75.5 |
| With memory over the whole stream (`full_stream_teacher`, from the paper's runs) | 74.6 |

### 4. Teacher: Gemma 4 31B → Student: Gemma 4 E4B (the paper's runs)

| Run | 2nd half | Gain over the student's own memory |
|---|---|---|
| Q1 | 73.1 | +7.5 ± 3.4 |
| Q3a | 73.8 | +8.2 ± 3.1 |
| Q3b | 74.7 | +9.1 ± 3.6 |

### 5. Teacher: Gemini 3.8 Flash → Student: Gemma 4 E4B

| Run | 2nd half | Gain over the student's own memory | Gain over the same run with Gemma 4 31B as teacher |
|---|---|---|---|
| Q1 | 81.6 | +16.0 ± 4.9 | +8.5 ± 3.6 |
| Q3a | 78.5 | +12.8 ± 4.5 | +4.6 ± 2.8 |
| Q3b | 80.2 | +14.5 ± 4.9 | +5.4 ± 3.1 |

### 6. Teacher: Gemini 3.8 Flash → Student: Gemma 4 31B

| Run | 2nd half |
|---|---|
| Q1 | 80.8 |
| Q3a | 78.8 |
| Q3b | 79.8 |

With Gemini's memory, Gemma 4 31B scores 3.3–5.3 points above its own memory (75.5, `half_stream_student`), and with Q1 close to Gemini itself (81.7). Its own memory adds 3.5 points over no memory (72.0). The order is the same as with Gemma 4 E4B: Q1, then Q3b, then Q3a.

### Differences, on the same tasks (2nd half)

| | Gemini as teacher | Gemma 4 31B as teacher (paper, 3 seeds) |
|---|---|---|
| Q3a minus Q1 | −3.2 ± 1.4 | +1.8 ± 1.3 |
| Q3b minus Q1 | −1.5 ± 1.1 | +1.4 ± 1.4 |
| Q3a minus Q3b | −1.7 ± 1.4 | +0.4 ± 1.0 |
| Q1 minus the teacher itself | −0.1 ± 1.0 | −1.5 (seed 0) |
| Q3a minus the teacher itself | −3.3 ± 1.2 | −0.8 (seed 0) |
| Q3b minus the teacher itself | −1.6 ± 1.1 | +0.1 (seed 0) |

- **Gemini's memory lifts Gemma 4 E4B by 13–16 points**, about twice what Gemma 4 31B's memory gave (7.5–9.1). With Q1 the student scores what Gemini itself does (81.6 against 81.7).
- **The order of the paradigms flips.** With Gemma 4 31B as teacher, Q3a and Q3b were slightly above Q1. With Gemini, Q1 is highest, and Q3a is 3.2 ± 1.4 points below it. This is one seed.

### Every score, by half

| Run | Teacher → student | 1st half | 2nd half | Whole |
|---|---|---|---|---|
| `no_memory_teacher` | Gemini | 81.7 | 81.0 | 81.3 |
| `full_stream_teacher` | Gemini | 82.4 | 81.7 | 82.1 |
| `q1_frozen` | Gemini → Gemma 4 E4B | 82.8 | 81.6 | 82.2 |
| `q3a_shadow` | Gemini → Gemma 4 E4B | 83.9 | 78.5 | 81.2 |
| `q3b_reverse_shadow` | Gemini → Gemma 4 E4B | 79.7 | 80.2 | 79.9 |
| `q1_frozen` | Gemini → Gemma 4 31B | 82.5 | 80.8 | 81.7 |
| `q3a_shadow` | Gemini → Gemma 4 31B | 82.8 | 78.8 | 80.8 |
| `q3b_reverse_shadow` | Gemini → Gemma 4 31B | 80.4 | 79.8 | 80.1 |
| `no_memory_student` | Gemma 4 E4B | 64.6 | 64.6 | 64.6 |
| `half_stream_student` | Gemma 4 E4B | 65.9 | 65.6 | 65.8 |
| `no_memory_teacher` | Gemma 4 31B | 73.0 | 72.0 | 72.5 |
| `full_stream_teacher` | Gemma 4 31B | 77.2 | 74.6 | 75.9 |
| `half_stream_student` | Gemma 4 31B | 76.3 | 75.5 | 75.9 |
| `q1_frozen` | Gemma 4 31B → Gemma 4 E4B | 75.7 | 73.1 | 74.4 |
| `q3a_shadow` | Gemma 4 31B → Gemma 4 E4B | 76.3 | 73.8 | 75.1 |
| `q3b_reverse_shadow` | Gemma 4 31B → Gemma 4 E4B | 74.8 | 74.7 | 74.8 |

On the 1st half, Q1 and Q3a score the teacher's answers and Q3b the student's (with the teacher's memory as it grows).

### Judging, shadowing and memory

| Run | Teacher → student | Judge agrees with the grader | Student's shadow answers (1st half) | Memory items |
|---|---|---|---|---|
| `full_stream_teacher` | Gemini | 82.8% of 1,764 | | 2,021 |
| `q1_frozen` | Gemini → Gemma 4 E4B | 84.6% of 882 | | 1,012 |
| `q3a_shadow` | Gemini → Gemma 4 E4B | 84.2% of 882 (85.3% on the student's answers) | 78.8 | 1,715 |
| `q3b_reverse_shadow` | Gemini → Gemma 4 E4B | 84.1% of 882 | | 1,010 |
| `full_stream_teacher` | Gemma 4 31B | 77.7% of 1,764 | | 4,228 |
| `q1_frozen` | Gemma 4 31B → Gemma 4 E4B | 77.1% of 882 | | 2,116 |
| `q3a_shadow` | Gemma 4 31B → Gemma 4 E4B | 77.7% of 882 (79.3% on the student's answers) | 74.9 | 2,166 |
| `q3b_reverse_shadow` | Gemma 4 31B → Gemma 4 E4B | 79.6% of 882 | | 2,103 |

Gemini's verdicts match the grader 6–7 points more often than Gemma 4 31B's, and it writes about half as many memory items.

### Teacher tokens and cost

| Run | Gemini input tokens | Gemini output tokens (thinking included) | Teacher tokens | Cost |
|---|---|---|---|---|
| `full_stream_teacher` | 3,633,053 | 1,867,579 | 100% | $9.73 |
| `no_memory_teacher` | 849,395 | 823,867 | 30.4% | $3.73 |
| `q1_frozen` → Gemma 4 E4B | 1,803,664 | 944,810 | 50.0% | $4.90 |
| `q3a_shadow` → Gemma 4 E4B | 1,730,541 | 1,016,328 | 49.9% | $5.11 |
| `q3b_reverse_shadow` → Gemma 4 E4B | 1,228,596 | 724,714 | 35.5% | $3.64 |
| `q1_frozen` → Gemma 4 31B | 1,804,402 | 936,418 | 49.8% | $4.86 |
| `q3a_shadow` → Gemma 4 31B | 1,676,454 | 962,234 | 48.0% | $4.87 |
| `q3b_reverse_shadow` → Gemma 4 31B | 1,228,164 | 733,522 | 35.7% | $3.67 |
| **Total** | | | | **$40.51** |

The teacher-token shares match the paper's (Q1 50.0%, Q3a 51.1%, Q3b 35.4%). Cost is at $0.75 per 1M input and $3.75 per 1M output tokens. It counts the calls the rows record: it leaves out requests that were asked again or failed, and counts no discount for cached input, so the bill can differ by a few dollars.

## Checks

- Every finished run has all 1,764 tasks in stream order, no failed request, and no answer cut off at the token limit. Answers that name no diagnosis on the list: 1 in Q3a and 1 in Q3b (Gemini runs), counted wrong.
- In `q1_frozen` and `q3a_shadow`, Gemini answers every 1st-half task and Gemma 4 E4B every 2nd-half task. In `q3b_reverse_shadow`, Gemma 4 E4B answers every task.
- All runs use the same stream order. The Gemini runs record commit `f640c0b`. The others record the commits listed in [PAPER_RESULTS.md](PAPER_RESULTS.md#where-the-rows-are).

## Runs

| Run | Slurm job | Rows |
|---|---|---|
| `no_memory_teacher_teacher_flash_38_vertex_ddxplus_seed0` | 14070415 | `rk3443`'s `~/handoff_root/results/` |
| `full_stream_teacher_teacher_flash_38_vertex_ddxplus_seed0` | 14072275 | same |
| `q1_frozen_teacher_flash_38_vertex_student_gemma_think_ddxplus_seed0` | 14070417 | same |
| `q3a_shadow_teacher_flash_38_vertex_student_gemma_think_ddxplus_seed0` | 14070419 | same |
| `q3b_reverse_shadow_teacher_flash_38_vertex_student_gemma_think_ddxplus_seed0` | 14070421 | same |
| `q1_frozen_teacher_flash_38_vertex_teacher_proxy_ddxplus_seed0` | 14106359 | done (no failed request) |
| `q3a_shadow_teacher_flash_38_vertex_teacher_proxy_ddxplus_seed0` | 14106360 | done (no failed request, 6h17m) |
| `q3b_reverse_shadow_teacher_flash_38_vertex_teacher_proxy_ddxplus_seed0` | 14106361 | done (no failed request, 4h46m) |
| `no_memory_teacher_teacher_proxy_ddxplus_seed0` (Gemma 4 31B, no memory; no Gemini calls) | 14141757 | done (1h53m) |
| `half_stream_student_teacher_proxy_ddxplus_seed0` (Gemma 4 31B, its own memory frozen at 50%; no Gemini calls) | 14141758 | done (4h42m) |

## Lessons for the next seeds

### Runs with memory need a GPU, even with an API teacher

`full_stream_teacher` first ran without a GPU (job 14070416) and hung for almost 5 hours before its first task, with no Gemini calls made. Runs with memory load the embedding model (Qwen3-Embedding-0.6B) before the first task, and on a GPU node the job was given no GPU for, it froze in the NVIDIA driver. Submit every run with memory with `--gres=gpu:A6000:1`, also through `run_api.sbatch`. Only `no_memory_teacher` runs without one.

### Too many Gemini requests at once: Vertex rejects them (429)

**What happened.** On Nov 25, the 8 BFCL seed 0 jobs started while the first DDXPlus Gemma 4 31B job (Q1) was running, each with 16 tasks in flight (the default `--concurrency`). A BFCL task makes about 10 Gemini calls in a row, so the request rate jumped, and Agent Platform answered many with `429 Resource exhausted`. The client retries each request 8 times, but within about a minute, which was not enough.

| Run | Failed tasks |
|---|---|
| BFCL `no_memory_teacher` | 347 of 800 |
| BFCL `full_stream_teacher` | 183 of 282, then cancelled |
| DDXPlus `q1_frozen`, Gemma 4 31B student | 162 of 684, then cancelled |

With only DDXPlus jobs, two at a time, there were no failed requests.

**Why it matters.** A task whose answer request fails is counted wrong. In a run with memory, a task whose judge or extractor request fails adds nothing to the memory, so every later task learns from a memory with gaps. Resuming reruns the failed tasks, but not the tasks that already ran with the gaps. Rejected requests are not billed, but the calls a task made before one was rejected are, and no row records them: a BFCL task makes about 10 calls in a row. By Nov 27 the November bill was about $86 above what all rows record (damaged runs included), most of it likely from this incident.

**What to do.**
- **At most 3 Gemini jobs at once.** Chain the rest with `--dependency=afterany:<previous job>`, so each one starts when the one before it ends.
- **Lower `--concurrency`:** 4 on BFCL and 8 on DDXPlus, instead of the default 16.
- **About an hour after jobs start, count the failed tasks.** Anything above a handful means cancel and lower the load:
  ```bash
  grep -c '"error"' ~/handoff_root/results/*flash_38_vertex*seed<S>/items.jsonl
  ```
- **A run without memory** (`no_memory_teacher`) can be fixed by submitting it again: only its failed tasks run again, and the result is clean.
- **A run with memory that has failed tasks has to start over.** Move its folder aside first (e.g. to `~/handoff_root/results_damaged/`), then submit it again.

The submission used after the incident (seed 0), three chains of one job at a time:

```bash
cd ~/handoff
unset HANDOFF_RESULTS VLLM_CACHE_ROOT
export HANDOFF_ROOT=$HOME/handoff_root HF_HUB_OFFLINE=1
export HF_DATASETS_CACHE=$HOME/handoff_root/hf_datasets
source infra/env.sh
EX=ins082,ins091,ins094,ins046
GPU="--gres=gpu:A6000:1 --exclude=$EX"
S=0
RUN="uv run --no-sync python -m handoff.run --teacher teacher_flash_38_vertex --seed $S"

# Chain 1: DDXPlus, Gemma 4 31B student
p=
for C in q1_frozen q3a_shadow q3b_reverse_shadow; do
  p=$(sbatch --parsable -t 10:00:00 $GPU ${p:+--dependency=afterany:$p} infra/slurm/serve_and_run.sbatch teacher_proxy \
      $RUN --condition $C --student teacher_proxy --benchmark ddxplus --concurrency 8); echo "ddxplus $C 31B: $p"
done

# Chain 2: BFCL teacher runs, then Gemma 4 E4B student
p=$(sbatch --parsable -t 4:00:00 infra/slurm/run_api.sbatch $RUN --condition no_memory_teacher --benchmark bfcl --concurrency 4); echo "bfcl no_memory_teacher: $p"
p=$(sbatch --parsable -t 12:00:00 $GPU --dependency=afterany:$p infra/slurm/run_api.sbatch $RUN --condition full_stream_teacher --benchmark bfcl --concurrency 4); echo "bfcl full_stream_teacher: $p"
for C in q1_frozen q3a_shadow q3b_reverse_shadow; do
  p=$(sbatch --parsable -t 12:00:00 $GPU --dependency=afterany:$p infra/slurm/serve_and_run.sbatch student_gemma_think \
      $RUN --condition $C --student student_gemma_think --benchmark bfcl --concurrency 4); echo "bfcl $C E4B: $p"
done

# Chain 3: BFCL, Gemma 4 31B student
p=
for C in q1_frozen q3a_shadow q3b_reverse_shadow; do
  p=$(sbatch --parsable -t 12:00:00 $GPU ${p:+--dependency=afterany:$p} infra/slurm/serve_and_run.sbatch teacher_proxy \
      $RUN --condition $C --student teacher_proxy --benchmark bfcl --concurrency 4); echo "bfcl $C 31B: $p"
done
```

For a new seed, change `S`, and add a chain for the DDXPlus runs that seed 0 ran first (`no_memory_teacher`, `full_stream_teacher`, and Q1, Q3a and Q3b with `student_gemma_think`, at `--concurrency 8`), keeping three chains in all. If a job hits its time limit, submit the same line again: it resumes where it stopped. BFCL runs with a student take 7–13h, so for runs left overnight, queue that line in advance with `--dependency=afterany:<job>`: if the job finished, the follow-up finds nothing to run and ends once vLLM has loaded.
