# Gemini teacher on BFCL, seed 0

- **Teacher:** Gemini 3.8 Flash (`teacher_flash_38_vertex`)
- **Students:** Gemma 4 E4B (`student_gemma_think`) and Gemma 4 31B (`teacher_proxy`)
- **Dataset:** BFCL multi-turn (800 tasks)
- **Seed:** 0
- **Handoff:** 50%
- **With memory:** `full_stream_teacher` for a teacher, `half_stream_student` for a student

Before submitting Gemini runs, read [Lessons for the next seeds](GEMINI_DDXPLUS_SEED_0.md#lessons-for-the-next-seeds).

## Results

### 1. Teacher baselines: Gemini 3.8 Flash

| Run | 2nd half |
|---|---|
| No memory (`no_memory_teacher`) | 69.2 |
| With memory (`full_stream_teacher`) | 64.0 |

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
