# Gemini teacher on BFCL, seed 0

Teacher `teacher_flash_38_vertex` (Gemini 3.8 Flash on Agent Platform). Students `student_gemma_think` (Gemma 4 E4B, thinking on) and `teacher_proxy` (Gemma 4 31B, used here as a student). BFCL multi-turn (800 tasks), seed 0, the same stream as [PAPER_RESULTS.md](PAPER_RESULTS.md). The runs with the earlier teacher, Gemma 4 31B (`teacher_proxy`), are the paper's seed 0 rows. The DDXPlus counterpart is [GEMINI_DDXPLUS_SEED0.md](GEMINI_DDXPLUS_SEED0.md).

The handoff is at 50%, so as in the paper's Table 1, every score below is the **accuracy (%) on the last 50% of the stream** (400 tasks). "With memory" is `full_stream_teacher` for a teacher and `half_stream_student` for a student (its memory frozen at 50%, like the handoffs').

## Results (Nov 2026)

Status on Nov 28: all 8 Gemini runs have finished, every task with no failed request. Gemma 4 31B's own baselines (no memory, `half_stream_student`) have finished too, so seed 0 is complete. Q3b with Gemma 4 E4B was cancelled at 296 of 800 tasks when the credit ran out, and resumed on a new billing account from the same rows, with its memory intact.

### 1. Teacher baselines: Gemini 3.8 Flash

| Run | 2nd half |
|---|---|
| No memory (`no_memory_teacher`) | 69.2 |
| With memory (`full_stream_teacher`) | 64.0 |

Memory costs Gemini 5.2 points on BFCL (64.0 against 69.2), where on DDXPlus it changed nothing. This is one seed.

### 2. Student baselines: Gemma 4 E4B

| Run | 2nd half |
|---|---|
| No memory (`no_memory_student`) | 45.5 |
| With memory (`half_stream_student`) | 48.8 |

### 3. Student baselines: Gemma 4 31B

| Run | 2nd half |
|---|---|
| No memory (`no_memory_teacher`) | 64.5 |
| With memory (`half_stream_student`) | 64.5 |
| With memory over the whole stream (`full_stream_teacher`, from the paper's runs) | 60.5 |

### 4. Teacher: Gemma 4 31B → Student: Gemma 4 E4B (the paper's runs)

| Run | 2nd half |
|---|---|
| Q1 | 50.7 |
| Q3a | 50.2 |
| Q3b | 49.2 |

### 5. Teacher: Gemini 3.8 Flash → Student: Gemma 4 E4B

| Run | 2nd half |
|---|---|
| Q1 | 51.0 |
| Q3a | 49.5 |
| Q3b | 46.0 |

### 6. Teacher: Gemini 3.8 Flash → Student: Gemma 4 31B

| Run | 2nd half |
|---|---|
| Q1 | 65.8 |
| Q3a | 64.2 |
| Q3b | 63.0 |

Gemini without memory (69.2) already scores 4.7 points above Gemma 4 31B with its own memory (64.5), so the gap the student can close is larger than on DDXPlus.

- **Gemma 4 E4B gains little from Gemini's memory:** Q1 scores 51.0, 2.2 points above its own memory (48.8) and 0.3 above Q1 with Gemma 4 31B as teacher (50.7). On DDXPlus the same handoff gave +16.0.
- **Gemma 4 31B gains a little with Q1:** 65.8, 1.3 points above its own memory (64.5), and 1.8 above Gemini with its own memory (64.0), though still 3.4 below Gemini without memory (69.2).
- **Q3a does not help Gemma 4 E4B more than Q1:** 49.5, 1.5 below Q1 and 0.7 above its own memory (48.8). On the 1st half, Gemini's own answers in Q3a score 65.0 against 71.8 in Q1: in Q3a the memory they use is extracted by the student.
- **Q3b scores lowest with Gemma 4 E4B:** 46.0, 2.8 below its own memory (48.8), 0.5 above no memory (45.5), and 3.2 below Q3b with Gemma 4 31B as teacher (49.2). With Gemini, the order is Q1 > Q3a > Q3b, as on DDXPlus.
- **Q3a with Gemma 4 31B:** 64.2, 1.6 below Q1 and 0.3 below its own memory (64.5).
- **Q3b with Gemma 4 31B:** 63.0, 2.8 below Q1 and 1.5 below its own memory (64.5). Both students rank the paradigms Q1 > Q3a > Q3b.
- **Gemma 4 31B's own memory does not help it on BFCL:** frozen at 50% (`half_stream_student`) it scores 64.5, the same as without memory, and kept growing over the whole stream (`full_stream_teacher`) 60.5. Gemini's memory lowers Gemini's own score too (69.2 without, 64.0 with).
- These are differences of single scores on 400 tasks, one seed, without error bars.

### Every score, by half

| Run | Teacher → student | 1st half | 2nd half | Whole |
|---|---|---|---|---|
| `no_memory_teacher` | Gemini | 65.2 | 69.2 | 67.2 |
| `full_stream_teacher` | Gemini | 67.2 | 64.0 | 65.6 |
| `q1_frozen` | Gemini → Gemma 4 E4B | 71.8 | 51.0 | 61.4 |
| `q1_frozen` | Gemini → Gemma 4 31B | 70.8 | 65.8 | 68.2 |
| `q3a_shadow` | Gemini → Gemma 4 E4B | 65.0 | 49.5 | 57.2 |
| `q3a_shadow` | Gemini → Gemma 4 31B | 70.8 | 64.2 | 67.5 |
| `q3b_reverse_shadow` | Gemini → Gemma 4 E4B | 45.5 | 46.0 | 45.8 |
| `q3b_reverse_shadow` | Gemini → Gemma 4 31B | 58.5 | 63.0 | 60.8 |
| `no_memory_teacher` | Gemma 4 31B | 59.2 | 64.5 | 61.9 |
| `half_stream_student` | Gemma 4 31B | 63.8 | 64.5 | 64.1 |

On the 1st half, Q1 and Q3a score the teacher's answers (Gemini, with the memory as it grows), and Q3b the student's.

### Teacher tokens and cost

| Run | Gemini input tokens | Gemini output tokens (thinking included) | Teacher tokens | Cost |
|---|---|---|---|---|
| `full_stream_teacher` | 66,798,067 | 4,039,716 | 100% | $65.25 |
| `no_memory_teacher` | 66,972,511 | 2,563,169 | 98.2% | $59.84 |
| `q1_frozen` → Gemma 4 E4B | 33,435,362 | 2,003,681 | 50.0% | $32.59 |
| `q1_frozen` → Gemma 4 31B | 34,313,686 | 2,122,436 | 51.4% | $33.69 |
| `q3a_shadow` → Gemma 4 E4B | 34,540,667 | 2,214,915 | 51.9% | $34.21 |
| `q3a_shadow` → Gemma 4 31B | 34,745,784 | 2,138,403 | 52.1% | $34.08 |
| `q3b_reverse_shadow` → Gemma 4 E4B | 1,868,007 | 453,979 | 3.3% | $3.10 |
| `q3b_reverse_shadow` → Gemma 4 31B | 1,949,350 | 443,852 | 3.4% | $3.13 |
| **Total** | | | | **$265.89** |

The Gemma 4 31B Q3a run was still running when its row was counted, but past the handoff, where Gemini makes no more calls. In Q3b, Gemini only judges and extracts on the 1st half: one call each per task, against about 10 to answer one, so Q3b costs about a tenth of Q1. With DDXPlus ($40.51), the Gemini runs of seed 0 come to **$306.40**, without the damaged runs and the smoke tests.

Same pricing and caveats as the [DDXPlus table](GEMINI_DDXPLUS_SEED0.md#teacher-tokens-and-cost). On BFCL, input is about 70% of the cost: each task is a multi-turn conversation resent with every call. Without memory, Gemini spends almost as much as with it, since judging and extracting add few tokens next to the conversation.

## Checks

- `no_memory_teacher`: all 800 tasks, no failed request in the final rows. Its first try lost 347 tasks to Vertex's rate limit (429), and a resubmission reran them, then 4 more (see below). A run without memory resumes cleanly, since each task is independent: the failed rows are kept in `errors.jsonl`.

## Runs

Submitted as three chains of one job at a time (see [Lessons for the next seeds](GEMINI_DDXPLUS_SEED0.md#lessons-for-the-next-seeds)), at `--concurrency 4`.

| Run | Slurm job | Status |
|---|---|---|
| `no_memory_teacher_teacher_flash_38_vertex_bfcl_seed0` | 14099889, then 14106362 and 14111352 (reruns of failed tasks) | done |
| `full_stream_teacher_teacher_flash_38_vertex_bfcl_seed0` | 14106363 | done (no failed request, 6h29m) |
| `q1_frozen_teacher_flash_38_vertex_student_gemma_think_bfcl_seed0` | 14106364 | done (no failed request, 10h32m) |
| `q3a_shadow_teacher_flash_38_vertex_student_gemma_think_bfcl_seed0` | 14106365, then 14122405 | 14106365 cancelled before it started; 14122405 done (no failed request, 6h57m) |
| `q3b_reverse_shadow_teacher_flash_38_vertex_student_gemma_think_bfcl_seed0` | 14106366, then 14127356 and 14138353 | 14106366 cancelled before it started; 14127356 cancelled at 296 of 800 tasks (0 errors, every row judged and extracted), when the credit ran out; 14138353 resumed it on a new billing account: done (no failed request, 2h34m) |
| `q1_frozen_teacher_flash_38_vertex_teacher_proxy_bfcl_seed0` | 14106367, then 14121419 | done (no failed request): 14106367 stopped at the 12h limit with 725 of 800 tasks, 14121419 resumed it (1h14m) |
| `q3a_shadow_teacher_flash_38_vertex_teacher_proxy_bfcl_seed0` | 14106368, then 14122406 and 14135987 | 14106368 cancelled before it started; 14122406 stopped at the 12h limit with 592 of 800 tasks; 14135987 resumed it: done (no failed request, 2h49m) |
| `q3b_reverse_shadow_teacher_flash_38_vertex_teacher_proxy_bfcl_seed0` | 14106369, then 14141595 | 14106369 cancelled before it started; 14141595 done on the new billing account (no failed request, 11h02m) |
| `no_memory_teacher_teacher_proxy_bfcl_seed0` (Gemma 4 31B, no memory; no Gemini calls) | 14141759, then 14155016 | 14141759 stopped at the 12h limit with 684 of 800 tasks; 14155016 resumed it: done (1h47m) |
| `half_stream_student_teacher_proxy_bfcl_seed0` (Gemma 4 31B, its own memory frozen at 50%; no Gemini calls) | 14141760, then 14155017 | 14141760 stopped at the 12h limit with 508 of 800 tasks; 14155017 resumed it: done (5h21m) |

The first `full_stream_teacher` try (job 14099890) was cancelled after 183 of its 282 tasks failed with 429s. Its rows are in `~/handoff_root/results_damaged/` and are not used.
