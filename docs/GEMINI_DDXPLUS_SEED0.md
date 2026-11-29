# Gemini teacher on DDXPlus, seed 0

- **Teacher:** Gemini 3.8 Flash (`teacher_flash_38_vertex`)
- **Students:** Gemma 4 E4B (`student_gemma_think`) and Gemma 4 31B (`teacher_proxy`)
- **Dataset:** DDXPlus (1,764 tasks)
- **Seed:** 0
- **Handoff:** 50%
- **With memory:** `full_stream_teacher` for a teacher, `half_stream_student` for a student

## Results

### 1. Teacher baselines: Gemini 3.8 Flash

| Run | 2nd half |
|---|---|
| No memory (`no_memory_teacher`) | 81.0 |
| With memory (`full_stream_teacher`) | 81.7 |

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

| Run | 2nd half |
|---|---|
| Q1 | 73.1 |
| Q3a | 73.8 |
| Q3b | 74.7 |

### 5. Teacher: Gemini 3.8 Flash → Student: Gemma 4 E4B

| Run | 2nd half |
|---|---|
| Q1 | 81.6 |
| Q3a | 78.5 |
| Q3b | 80.2 |

### 6. Teacher: Gemini 3.8 Flash → Student: Gemma 4 31B

| Run | 2nd half |
|---|---|
| Q1 | 80.8 |
| Q3a | 78.8 |
| Q3b | 79.8 |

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


## Lessons for the next seeds

Read before submitting Gemini runs. Each rule comes from a mistake in seed 0.

1. **Set the environment before `source infra/env.sh`:** `unset HANDOFF_RESULTS VLLM_CACHE_ROOT; export HANDOFF_ROOT=$HOME/handoff_root HF_HUB_OFFLINE=1 HF_DATASETS_CACHE=$HOME/handoff_root/hf_datasets`. Otherwise rows go to the class folder, and a resubmitted run starts over instead of resuming.
2. **Give every run with memory a GPU** (`--gres=gpu:A6000:1`), even with an API teacher (`run_api.sbatch`). Without one, the embedding model froze and the job hung for 5 hours. Only `no_memory_teacher` runs without a GPU.
3. **Keep Gemini's request rate low:** at most 3 Gemini jobs at once (chain the rest with `--dependency=afterany:<job>`), `--concurrency 4` on BFCL and 8 on DDXPlus. With 9 jobs at the default 16, Vertex rejected requests (`429 Resource exhausted`): BFCL `no_memory_teacher` lost 347 of 800 tasks, BFCL `full_stream_teacher` 183 of 282, DDXPlus Q1 (Gemma 4 31B) 162 of 684.
4. **An hour after jobs start, count failed tasks;** more than a handful means cancel and lower the load:
   ```bash
   grep -c '"error": *"' ~/handoff_root/results/*flash_38_vertex*seed<S>/items.jsonl
   ```
   A failed task is counted wrong, and in a run with memory it leaves a gap that later tasks learn from. A run without memory: submit it again, only failed tasks rerun. A run with memory: move its folder to `~/handoff_root/results_damaged/` and start over.
5. **Expect BFCL runs to hit the 12h limit** (student runs take 7–13h). Submit the same line again: it resumes where it stopped, with the same memory. In a chain, the next job starts when one times out, so resubmit the stopped one before the next starts, or make the next wait for it.
