# Gemini teacher on BFCL, seed 0

Teacher `teacher_flash_38_vertex` (Gemini 3.8 Flash on Agent Platform). Students `student_gemma_think` (Gemma 4 E4B, thinking on) and `teacher_proxy` (Gemma 4 31B, used here as a student). BFCL multi-turn (800 tasks), seed 0, the same stream as [PAPER_RESULTS.md](PAPER_RESULTS.md). The runs with the earlier teacher, Gemma 4 31B (`teacher_proxy`), are the paper's seed 0 rows. The DDXPlus counterpart is [GEMINI_DDXPLUS_SEED0.md](GEMINI_DDXPLUS_SEED0.md).

The handoff is at 50%, so as in the paper's Table 1, every score below is the **accuracy (%) on the last 50% of the stream** (400 tasks). "With memory" is `full_stream_teacher` for a teacher and `half_stream_student` for a student (its memory frozen at 50%, like the handoffs').

## Results (Nov 2026)

Status on Nov 27: 4 of the 8 Gemini runs have finished (both teacher baselines and both Q1 runs), every task with no failed request. The Q3a and Q3b runs were cancelled before they started, to save the remaining Gemini credit (—).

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
| No memory | — |
| With memory (`full_stream_teacher`, from the paper's runs) | 60.5 |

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
| Q3a | — |
| Q3b | — |

### 6. Teacher: Gemini 3.8 Flash → Student: Gemma 4 31B

| Run | 2nd half |
|---|---|
| Q1 | 65.8 |
| Q3a | — |
| Q3b | — |

Gemini without memory (69.2) already scores 8.7 points above Gemma 4 31B with its own memory (60.5), so the gap the student can close is larger than on DDXPlus.

- **Gemma 4 E4B gains little from Gemini's memory:** Q1 scores 51.0, 2.2 points above its own memory (48.8) and 0.3 above Q1 with Gemma 4 31B as teacher (50.7). On DDXPlus the same handoff gave +16.0.
- **Gemma 4 31B gains more:** Q1 scores 65.8, 5.3 points above its own memory (60.5), and 1.8 above Gemini with its own memory (64.0), though still 3.4 below Gemini without memory (69.2).
- These are differences of single scores on 400 tasks, one seed, without error bars.

### Every score, by half

| Run | Teacher → student | 1st half | 2nd half | Whole |
|---|---|---|---|---|
| `no_memory_teacher` | Gemini | 65.2 | 69.2 | 67.2 |
| `full_stream_teacher` | Gemini | 67.2 | 64.0 | 65.6 |
| `q1_frozen` | Gemini → Gemma 4 E4B | 71.8 | 51.0 | 61.4 |
| `q1_frozen` | Gemini → Gemma 4 31B | 70.8 | 65.8 | 68.2 |

On the 1st half, Q1 scores the teacher's answers (Gemini learning its memory).

### Teacher tokens and cost

| Run | Gemini input tokens | Gemini output tokens (thinking included) | Teacher tokens | Cost |
|---|---|---|---|---|
| `full_stream_teacher` | 66,798,067 | 4,039,716 | 100% | $65.25 |
| `no_memory_teacher` | 66,972,511 | 2,563,169 | 98.2% | $59.84 |
| `q1_frozen` → Gemma 4 E4B | 33,435,362 | 2,003,681 | 50.0% | $32.59 |
| `q1_frozen` → Gemma 4 31B | 34,313,686 | 2,122,436 | 51.4% | $33.69 |
| **Total, finished runs** | | | | **$191.37** |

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
| `q3a_shadow_teacher_flash_38_vertex_student_gemma_think_bfcl_seed0` | 14106365 | cancelled before it started |
| `q3b_reverse_shadow_teacher_flash_38_vertex_student_gemma_think_bfcl_seed0` | 14106366 | cancelled before it started |
| `q1_frozen_teacher_flash_38_vertex_teacher_proxy_bfcl_seed0` | 14106367, then 14121419 | done (no failed request): 14106367 stopped at the 12h limit with 725 of 800 tasks, 14121419 resumed it (1h14m) |
| `q3a_shadow_teacher_flash_38_vertex_teacher_proxy_bfcl_seed0` | 14106368 | cancelled before it started |
| `q3b_reverse_shadow_teacher_flash_38_vertex_teacher_proxy_bfcl_seed0` | 14106369 | cancelled before it started |

The first `full_stream_teacher` try (job 14099890) was cancelled after 183 of its 282 tasks failed with 429s. Its rows are in `~/handoff_root/results_damaged/` and are not used.
