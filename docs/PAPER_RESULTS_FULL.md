# Paper results, every run

Every run behind the paper, finished or queued, and every system the paper puts together from runs, measured every way
the rows allow: a superset of [PAPER_RESULTS.md](PAPER_RESULTS.md), which has the paper's own tables. Same models,
benchmarks and streams (DDXPlus 1,764 tasks, BFCL 800; seeds 0, 1, 2), same rows as the paper (as of 2026-12-11).

- **Accuracy**: % of tasks whose served answer is correct, mean of the three streams. **±**: the standard
  deviation over the three streams. **− Student**, **− MaC&TTD**: the row minus that system on the same tasks, in
  points, taken on each stream, with the standard deviation of the three differences.
- **Teacher calls**: % of the tasks whose served answer is the teacher's.
- **Tokens**: over every call of a model (answers, verdicts, notes, the student's attempt beside the teacher, the call
  that states a confidence); output includes thinking, and **thinking** is the part of the output spent thinking.
- **Time**: seconds from a task's start to its served answer, as the runs recorded them (up to 16 tasks in flight, so
  waiting for the server is in it; the verdicts and notes come after the answer and are not in it).
- **ρ**: how many student tokens a teacher token costs. A row is cheaper than the Teacher above the ρ given, and cheaper
  than Student + own memory below it (input + output tokens, the paper's Section on cost).
- **--**: the runs are not finished yet. **n/a**: does not apply.
- Our trigger's decisions come from MaC&TTD's runs, or from the runs with the same trigger while those are not whole
  (it reads task texts only, so every run with it sends the same tasks): the assembled rows use them.

## 1. The runs

One row per configuration: a run of a condition, or a system put together from runs. Status: rows done in seeds 0 / 1 / 2.

| Configuration | Made from | Servers | DDXPlus | BFCL | Code (commit) |
| --- | --- | --- | :-: | :-: | :-: |
| Student | `no_memory_student` | student | complete | complete | 9ecb109 |
| Student + own memory | `full_stream_student` | student | complete | complete | 9ecb109 |
| Cascade | `no_memory_student_confidence` + `no_memory_teacher`: the confidence pass's answers; the Teacher's on the tasks with the lowest answer probability, as many as MaC&TTD sends | n/a | complete | complete | n/a |
| **MaC&TTD (ours)** | `q3a_on_demand_teacher_no_memory` | student, teacher | complete | complete | 3a529e5 |
| Teacher | `no_memory_teacher` | teacher | complete | complete | 2ffc149, 9ecb109, aeaab39, e0fe613 |
| Student, confidence recorded | `no_memory_student_confidence` | student | complete | complete | c7c412a |
| Student + own memory on demand | `on_demand_student` | student | complete | complete | 0307d2b |
| Own notes, our trigger | `on_demand_student` + `no_memory_teacher`: the Teacher's answers on the tasks MaC&TTD sends; elsewhere the answers of the student on demand with its own notes | n/a | complete | complete | n/a |
| No notes, our trigger | `no_memory_student` + `no_memory_teacher`: the Teacher's answers on the tasks MaC&TTD sends; elsewhere the Student's (no memory) | n/a | complete | complete | n/a |
| Trigger: stated confidence | `q3a_unsure_stated` | student, teacher | running | running | -- |
| Trigger: answer probability | `q3a_unsure_probability` | student, teacher | running | running | -- |
| Trigger: at random | `q3a_at_random_teacher_no_memory` | student, teacher | complete | complete | c7c412a |
| Random cascade, no memory (expected) | `no_memory_student` + `no_memory_teacher`: expected accuracy when as many tasks as MaC&TTD sends are drawn at random: the Student's plus that share of the Teacher's lead | n/a | complete | complete | n/a |

## 2. Accuracy, whole stream

Accuracy of the served answers, by stream (seed) and part of the stream.

**DDXPlus**

| Configuration | Accuracy (%) | Seed 0 | Seed 1 | Seed 2 | First half | Second half | Last 10% | Teacher calls (%) | − Student | − MaC&TTD |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Student | 65.0 ± 0.5 | 65.5 | 64.6 | 64.8 | 64.0 | 66.0 | 63.1 | 0.0 | n/a | -7.5 ± 2.5 |
| Student + own memory | 69.3 ± 0.2 | 69.2 | 69.5 | 69.0 | 68.6 | 69.9 | 69.5 | 0.0 | +4.3 ± 0.6 | -3.2 ± 2.3 |
| Cascade | 65.0 ± 0.2 | 65.2 | 64.9 | 64.9 | 65.6 | 64.4 | 62.5 | 6.6 | +0.0 ± 0.3 | -7.5 ± 2.5 |
| **MaC&TTD (ours)** | 72.5 ± 2.5 | 73.3 | 74.5 | 69.6 | 72.1 | 72.8 | 73.9 | 6.6 | +7.5 ± 2.5 | n/a |
| Teacher | 73.2 ± 0.2 | 73.2 | 73.0 | 73.4 | 73.5 | 72.9 | 71.8 | 100.0 | +8.2 ± 0.4 | +0.7 ± 2.7 |
| Student, confidence recorded | 64.5 ± 0.4 | 64.2 | 64.3 | 65.0 | 64.8 | 64.3 | 62.5 | 0.0 | -0.5 ± 0.8 | -7.9 ± 2.9 |
| Student + own memory on demand | 62.9 ± 4.1 | 61.5 | 67.5 | 59.8 | 62.8 | 63.0 | 62.3 | 0.0 | -2.1 ± 4.3 | -9.6 ± 2.5 |
| Own notes, our trigger | 63.9 ± 3.8 | 62.4 | 68.3 | 61.1 | 64.2 | 63.6 | 62.3 | 6.6 | -1.1 ± 4.1 | -8.6 ± 2.4 |
| No notes, our trigger | 65.9 ± 0.5 | 66.4 | 65.4 | 65.9 | 65.3 | 66.5 | 63.6 | 6.6 | +0.9 ± 0.1 | -6.6 ± 2.7 |
| Trigger: stated confidence | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: answer probability | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: at random | 67.0 ± 1.0 | 66.0 | 68.0 | 66.8 | 64.7 | 69.2 | 69.9 | 6.6 | +2.0 ± 1.4 | -5.5 ± 2.4 |
| Random cascade, no memory (expected) | 65.5 | 66.0 | 65.2 | 65.3 | n/a | n/a | n/a | 6.6 | n/a | n/a |

**BFCL V4 multi-turn**

| Configuration | Accuracy (%) | Seed 0 | Seed 1 | Seed 2 | First half | Second half | Last 10% | Teacher calls (%) | − Student | − MaC&TTD |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Student | 45.5 ± 1.3 | 47.0 | 44.4 | 45.2 | 45.8 | 45.3 | 45.4 | 0.0 | n/a | -4.2 ± 1.9 |
| Student + own memory | 45.6 ± 1.3 | 44.4 | 47.0 | 45.4 | 45.2 | 46.0 | 47.1 | 0.0 | +0.0 ± 2.6 | -4.2 ± 2.1 |
| Cascade | 48.0 ± 2.2 | 47.1 | 46.2 | 50.5 | 48.2 | 47.8 | 52.1 | 13.9 | +2.4 ± 2.6 | -1.8 ± 1.0 |
| **MaC&TTD (ours)** | 49.8 ± 1.3 | 49.2 | 48.9 | 51.2 | 51.2 | 48.3 | 51.7 | 13.9 | +4.2 ± 1.9 | n/a |
| Teacher | 63.6 ± 0.5 | 63.0 | 63.9 | 63.9 | 62.8 | 64.4 | 67.5 | 100.0 | +18.0 ± 1.8 | +13.8 ± 1.2 |
| Student, confidence recorded | 44.2 ± 1.8 | 44.1 | 42.5 | 46.0 | 43.8 | 44.7 | 47.9 | 0.0 | -1.3 ± 1.9 | -5.6 ± 0.7 |
| Student + own memory on demand | 43.9 ± 2.7 | 44.6 | 46.1 | 40.9 | 43.1 | 44.7 | 47.1 | 0.0 | -1.7 ± 3.1 | -5.9 ± 4.0 |
| Own notes, our trigger | 46.6 ± 3.0 | 47.4 | 49.1 | 43.2 | 47.7 | 45.5 | 47.5 | 13.9 | +1.0 ± 3.4 | -3.2 ± 4.3 |
| No notes, our trigger | 47.8 ± 1.8 | 49.9 | 46.6 | 46.8 | 49.4 | 46.1 | 45.8 | 13.9 | +2.2 ± 0.7 | -2.0 ± 2.6 |
| Trigger: stated confidence | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: answer probability | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: at random | 50.5 ± 1.0 | 49.9 | 50.0 | 51.7 | 49.4 | 51.7 | 52.9 | 13.9 | +5.0 ± 1.9 | +0.8 ± 0.3 |
| Random cascade, no memory (expected) | 48.0 | 49.2 | 47.0 | 48.0 | n/a | n/a | n/a | 13.9 | n/a | n/a |

## 3. Tokens, requests, price and time, whole stream

Tokens: millions a stream, mean of the three. Requests: calls to a model per task (a BFCL task is a conversation of several). Time on the teacher's tasks: the tasks whose served answer is the teacher's.

**DDXPlus**

| Configuration | Student tokens in / out (M) | Student thinking (M) | Teacher tokens in / out (M) | Teacher thinking (M) | Teacher tokens (% of Teacher row) | Student requests / task | Teacher requests / task | Cheaper than the Teacher when ρ > | Cheaper than Student + own memory when ρ < | Time / task (s) | Time on the teacher's tasks (s) |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Student | 0.88 / 1.59 | 1.58 | n/a | n/a | n/a | 1.0 | n/a | 0.9 | always | 17 | n/a |
| Student + own memory | 4.07 / 4.80 | 4.06 | n/a | n/a | n/a | 3.0 | n/a | 3.4 | n/a | 17 | n/a |
| Cascade | 0.88 / 1.58 | 1.57 | 0.06 / 0.13 | 0.13 | 7 | 1.0 | 0.1 | 1.0 | 34.9 | 22 | 77 |
| **MaC&TTD (ours)** | 1.47 / 1.69 | 1.65 | 0.19 / 0.35 | 0.32 | 21 | 1.1 | 0.2 | 1.5 | 10.5 | 22 | 57 |
| Teacher | n/a | n/a | 0.88 / 1.74 | 1.73 | 100 | n/a | 1.0 | n/a | 3.4 | 57 | 57 |
| Student, confidence recorded | 1.85 / 2.99 | 2.96 | n/a | n/a | n/a | 2.0 | n/a | 1.8 | always | 17 | n/a |
| Student + own memory on demand | 1.57 / 1.80 | 1.75 | n/a | n/a | n/a | 1.1 | n/a | 1.3 | always | 18 | n/a |
| Own notes, our trigger | 1.57 / 1.80 | 1.75 | 0.05 / 0.12 | 0.12 | 7 | 1.1 | 0.1 | 1.4 | 31.1 | 21 | 63 |
| No notes, our trigger | 0.83 / 1.49 | 1.48 | 0.05 / 0.12 | 0.12 | 7 | 0.9 | 0.1 | 0.9 | 37.2 | 20 | 63 |
| Trigger: stated confidence | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: answer probability | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: at random | 1.49 / 1.78 | 1.74 | 0.21 / 0.35 | 0.31 | 21 | 1.1 | 0.2 | 1.6 | 10.0 | 19 | 40 |

**BFCL V4 multi-turn**

| Configuration | Student tokens in / out (M) | Student thinking (M) | Teacher tokens in / out (M) | Teacher thinking (M) | Teacher tokens (% of Teacher row) | Student requests / task | Teacher requests / task | Cheaper than the Teacher when ρ > | Cheaper than Student + own memory when ρ < | Time / task (s) | Time on the teacher's tasks (s) |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Student | 50.56 / 2.35 | 2.09 | n/a | n/a | n/a | 10.1 | n/a | 1.0 | always | 71 | n/a |
| Student + own memory | 59.49 / 4.36 | 3.78 | n/a | n/a | n/a | 12.6 | n/a | 1.2 | n/a | 85 | n/a |
| Cascade | 50.71 / 2.35 | 2.08 | 6.65 / 0.49 | 0.44 | 13 | 10.1 | 1.4 | 1.2 | 1.5 | 237 | 1264 |
| **MaC&TTD (ours)** | 56.05 / 2.83 | 2.54 | 7.01 / 0.62 | 0.54 | 14 | 10.7 | 1.6 | 1.3 | 0.7 | 135 | 483 |
| Teacher | n/a | n/a | 50.21 / 2.76 | 2.41 | 100 | n/a | 10.0 | n/a | 1.2 | 974 | 974 |
| Student, confidence recorded | 52.36 / 3.02 | 2.75 | n/a | n/a | n/a | 11.1 | n/a | 1.0 | always | 75 | n/a |
| Student + own memory on demand | 56.98 / 2.95 | 2.66 | n/a | n/a | n/a | 11.0 | n/a | 1.1 | always | 85 | n/a |
| Own notes, our trigger | 56.98 / 2.95 | 2.66 | 6.57 / 0.40 | 0.35 | 13 | 11.0 | 1.3 | 1.3 | 0.6 | 214 | 1018 |
| No notes, our trigger | 44.10 / 2.01 | 1.78 | 6.57 / 0.40 | 0.35 | 13 | 8.8 | 1.3 | 1.0 | 2.5 | 202 | 1018 |
| Trigger: stated confidence | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: answer probability | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: at random | 56.69 / 2.84 | 2.55 | 7.24 / 0.61 | 0.53 | 15 | 10.8 | 1.7 | 1.3 | 0.6 | 94 | 184 |

## 4. The last 10% of the stream

When the memory has been built. Tokens per task in thousands.

**DDXPlus** (10.0% of the tasks)

| Configuration | Accuracy (%) | − Student | − MaC&TTD | Teacher calls (%) | Student tokens / task in / out (K) | Teacher tokens / task in / out (K) | Teacher tokens (% of Teacher row) | Time / task (s) |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Student | 63.1 ± 1.7 | n/a | -10.8 ± 3.5 | 0.0 | 0.5 / 0.9 | n/a | n/a | 17 |
| Student + own memory | 69.5 ± 1.8 | +6.4 ± 0.7 | -4.4 ± 3.2 | 0.0 | 2.3 / 2.7 | n/a | n/a | 17 |
| Cascade | 62.5 ± 0.6 | -0.6 ± 1.5 | -11.4 ± 2.6 | 7.2 | 0.5 / 0.9 | 0.0 / 0.1 | 7 | 21 |
| **MaC&TTD (ours)** | 73.9 ± 2.0 | +10.8 ± 3.5 | n/a | 4.7 | 0.8 / 0.9 | 0.1 / 0.2 | 16 | 21 |
| Teacher | 71.8 ± 2.7 | +8.7 ± 4.1 | -2.1 ± 3.3 | 100.0 | n/a | 0.5 / 1.0 | 100 | 57 |
| Student, confidence recorded | 62.5 ± 1.7 | -0.6 ± 0.0 | -11.4 ± 3.5 | 0.0 | 1.0 / 1.7 | n/a | n/a | 17 |
| Student + own memory on demand | 62.3 ± 4.3 | -0.8 ± 3.5 | -11.6 ± 4.6 | 0.0 | 0.9 / 1.0 | n/a | n/a | 18 |
| Own notes, our trigger | 62.3 ± 4.3 | -0.8 ± 3.5 | -11.6 ± 4.6 | 4.7 | 0.9 / 1.0 | 0.0 / 0.1 | 5 | 21 |
| No notes, our trigger | 63.6 ± 2.0 | +0.6 ± 1.0 | -10.2 ± 4.0 | 4.7 | 0.5 / 0.9 | 0.0 / 0.1 | 5 | 20 |
| Trigger: stated confidence | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: answer probability | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: at random | 69.9 ± 1.1 | +6.8 ± 2.5 | -4.0 ± 1.0 | 6.8 | 0.9 / 1.0 | 0.1 / 0.2 | 24 | 19 |

**BFCL V4 multi-turn** (10.0% of the tasks)

| Configuration | Accuracy (%) | − Student | − MaC&TTD | Teacher calls (%) | Student tokens / task in / out (K) | Teacher tokens / task in / out (K) | Teacher tokens (% of Teacher row) | Time / task (s) |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Student | 45.4 ± 5.1 | n/a | -6.2 ± 4.3 | 0.0 | 61.1 / 2.9 | n/a | n/a | 67 |
| Student + own memory | 47.1 ± 2.9 | +1.7 ± 4.4 | -4.6 ± 2.6 | 0.0 | 75.7 / 5.6 | n/a | n/a | 86 |
| Cascade | 52.1 ± 1.9 | +6.7 ± 6.9 | +0.4 ± 2.6 | 15.0 | 61.7 / 2.7 | 8.8 / 0.7 | 15 | 240 |
| **MaC&TTD (ours)** | 51.7 ± 0.7 | +6.2 ± 4.3 | n/a | 0.8 | 69.2 / 3.6 | 0.6 / 0.0 | 1 | 85 |
| Teacher | 67.5 ± 4.3 | +22.1 ± 9.4 | +15.8 ± 5.1 | 100.0 | n/a | 61.7 / 3.3 | 100 | 878 |
| Student, confidence recorded | 47.9 ± 1.9 | +2.5 ± 3.3 | -3.8 ± 1.2 | 0.0 | 63.7 / 3.7 | n/a | n/a | 69 |
| Student + own memory on demand | 47.1 ± 5.2 | +1.7 ± 4.0 | -4.6 ± 4.7 | 0.0 | 69.7 / 3.5 | n/a | n/a | 88 |
| Own notes, our trigger | 47.5 ± 4.5 | +2.1 ± 3.6 | -4.2 ± 4.0 | 0.8 | 69.7 / 3.5 | 0.4 / 0.0 | 1 | 95 |
| No notes, our trigger | 45.8 ± 4.7 | +0.4 ± 0.7 | -5.8 ± 4.0 | 0.8 | 60.6 / 2.9 | 0.4 / 0.0 | 1 | 74 |
| Trigger: stated confidence | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: answer probability | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: at random | 52.9 ± 3.1 | +7.5 ± 7.8 | +1.2 ± 3.8 | 14.6 | 70.0 / 3.5 | 9.1 / 0.9 | 15 | 95 |

## 5. The tasks our trigger leaves to the student

The same tasks in every row: those MaC&TTD's trigger does not send to the teacher. Tokens per task in thousands.

**DDXPlus** (93.4% of the tasks)

| Configuration | Accuracy (%) | − Student | − MaC&TTD | Teacher calls (%) | Student tokens / task in / out (K) | Teacher tokens / task in / out (K) | Teacher tokens (% of Teacher row) | Time / task (s) |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Student | 65.4 ± 0.5 | n/a | -7.2 ± 2.8 | 0.0 | 0.5 / 0.9 | n/a | n/a | 17 |
| Student + own memory | 69.5 ± 0.4 | +4.1 ± 0.5 | -3.1 ± 2.9 | 0.0 | 2.3 / 2.7 | n/a | n/a | 17 |
| Cascade | 65.3 ± 0.3 | -0.1 ± 0.3 | -7.3 ± 2.8 | 6.6 | 0.5 / 0.9 | 0.0 / 0.1 | 7 | 22 |
| **MaC&TTD (ours)** | 72.6 ± 2.5 | +7.2 ± 2.8 | n/a | 0.0 | 0.8 / 0.9 | n/a | n/a | 19 |
| Teacher | 73.2 ± 0.3 | +7.8 ± 0.5 | +0.6 ± 2.7 | 100.0 | n/a | 0.5 / 1.0 | 100 | 57 |
| Student, confidence recorded | 64.9 ± 0.8 | -0.5 ± 0.9 | -7.7 ± 3.2 | 0.0 | 1.1 / 1.7 | n/a | n/a | 17 |
| Student + own memory on demand | 63.3 ± 4.1 | -2.1 ± 4.5 | -9.3 ± 2.7 | 0.0 | 0.8 / 0.9 | n/a | n/a | 18 |
| Own notes, our trigger | 63.3 ± 4.1 | -2.1 ± 4.5 | -9.3 ± 2.7 | 0.0 | 0.8 / 0.9 | n/a | n/a | 18 |
| No notes, our trigger | 65.4 ± 0.5 | +0.0 ± 0.0 | -7.2 ± 2.8 | 0.0 | 0.5 / 0.9 | n/a | n/a | 17 |
| Trigger: stated confidence | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: answer probability | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: at random | 67.1 ± 1.1 | +1.7 ± 1.6 | -5.5 ± 2.7 | 6.7 | 0.9 / 1.0 | 0.1 / 0.2 | 22 | 19 |

**BFCL V4 multi-turn** (86.1% of the tasks)

| Configuration | Accuracy (%) | − Student | − MaC&TTD | Teacher calls (%) | Student tokens / task in / out (K) | Teacher tokens / task in / out (K) | Teacher tokens (% of Teacher row) | Time / task (s) |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Student | 45.3 ± 2.2 | n/a | -2.3 ± 2.5 | 0.0 | 64.0 / 2.9 | n/a | n/a | 70 |
| Student + own memory | 45.4 ± 1.1 | +0.1 ± 3.2 | -2.1 ± 2.2 | 0.0 | 75.4 / 5.5 | n/a | n/a | 86 |
| Cascade | 47.8 ± 2.2 | +2.5 ± 3.1 | +0.2 ± 0.7 | 13.5 | 64.4 / 2.9 | 8.2 / 0.6 | 13 | 230 |
| **MaC&TTD (ours)** | 47.6 ± 1.5 | +2.3 ± 2.5 | n/a | 0.0 | 70.6 / 3.4 | n/a | n/a | 79 |
| Teacher | 63.7 ± 0.9 | +18.4 ± 2.7 | +16.1 ± 0.9 | 100.0 | n/a | 63.3 / 3.4 | 100 | 967 |
| Student, confidence recorded | 44.0 ± 1.6 | -1.3 ± 2.3 | -3.6 ± 0.4 | 0.0 | 66.5 / 3.8 | n/a | n/a | 75 |
| Student + own memory on demand | 43.9 ± 3.0 | -1.4 ± 3.7 | -3.7 ± 4.5 | 0.0 | 71.3 / 3.4 | n/a | n/a | 85 |
| Own notes, our trigger | 43.9 ± 3.0 | -1.4 ± 3.7 | -3.7 ± 4.5 | 0.0 | 71.3 / 3.4 | n/a | n/a | 85 |
| No notes, our trigger | 45.3 ± 2.2 | +0.0 ± 0.0 | -2.3 ± 2.5 | 0.0 | 64.0 / 2.9 | n/a | n/a | 70 |
| Trigger: stated confidence | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: answer probability | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: at random | 51.1 ± 1.2 | +5.8 ± 2.8 | +3.5 ± 0.7 | 14.0 | 71.7 / 3.5 | 9.1 / 0.8 | 15 | 93 |

## 6. The tasks our trigger sends to the teacher

The same tasks in every row: those MaC&TTD's trigger sends to the teacher. Tokens per task in thousands.

**DDXPlus** (6.6% of the tasks)

| Configuration | Accuracy (%) | − Student | − MaC&TTD | Teacher calls (%) | Student tokens / task in / out (K) | Teacher tokens / task in / out (K) | Teacher tokens (% of Teacher row) | Time / task (s) |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Student | 58.7 ± 5.1 | n/a | -12.0 ± 2.3 | 0.0 | 0.4 / 0.9 | n/a | n/a | 17 |
| Student + own memory | 65.4 ± 9.8 | +6.7 ± 5.2 | -5.3 ± 6.3 | 0.0 | 2.1 / 2.6 | n/a | n/a | 16 |
| Cascade | 60.6 ± 5.9 | +2.0 ± 0.9 | -10.0 ± 3.1 | 7.3 | 0.4 / 0.9 | 0.0 / 0.1 | 8 | 22 |
| **MaC&TTD (ours)** | 70.7 ± 3.5 | +12.0 ± 2.3 | n/a | 100.0 | 1.7 / 1.8 | 1.6 / 3.0 | 308 | 57 |
| Teacher | 72.9 ± 2.4 | +14.2 ± 3.6 | +2.2 ± 3.3 | 100.0 | n/a | 0.4 / 1.1 | 100 | 63 |
| Student, confidence recorded | 59.0 ± 5.3 | +0.3 ± 0.5 | -11.7 ± 2.7 | 0.0 | 0.9 / 1.6 | n/a | n/a | 17 |
| Student + own memory on demand | 57.7 ± 7.5 | -1.0 ± 2.4 | -13.0 ± 4.4 | 0.0 | 2.1 / 2.6 | n/a | n/a | 17 |
| Own notes, our trigger | 72.9 ± 2.4 | +14.2 ± 3.6 | +2.2 ± 3.3 | 100.0 | 2.1 / 2.6 | 0.4 / 1.1 | 100 | 63 |
| No notes, our trigger | 72.9 ± 2.4 | +14.2 ± 3.6 | +2.2 ± 3.3 | 100.0 | n/a | 0.4 / 1.1 | 100 | 63 |
| Trigger: stated confidence | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: answer probability | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: at random | 65.0 ± 5.6 | +6.3 ± 0.7 | -5.7 ± 2.9 | 5.5 | 0.7 / 0.9 | 0.1 / 0.2 | 18 | 18 |

**BFCL V4 multi-turn** (13.9% of the tasks)

| Configuration | Accuracy (%) | − Student | − MaC&TTD | Teacher calls (%) | Student tokens / task in / out (K) | Teacher tokens / task in / out (K) | Teacher tokens (% of Teacher row) | Time / task (s) |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Student | 47.1 ± 3.9 | n/a | -16.6 ± 2.3 | 0.0 | 58.2 / 3.1 | n/a | n/a | 75 |
| Student + own memory | 46.6 ± 3.0 | -0.5 ± 2.7 | -17.1 ± 1.0 | 0.0 | 68.1 / 5.3 | n/a | n/a | 82 |
| Cascade | 49.2 ± 2.6 | +2.0 ± 4.3 | -14.5 ± 4.0 | 16.5 | 57.1 / 3.0 | 9.1 / 0.8 | 16 | 284 |
| **MaC&TTD (ours)** | 63.7 ± 2.1 | +16.6 ± 2.3 | n/a | 100.0 | 67.0 / 4.6 | 63.1 / 5.6 | 110 | 483 |
| Teacher | 63.2 ± 4.0 | +16.0 ± 5.4 | -0.5 ± 3.3 | 100.0 | n/a | 59.1 / 3.6 | 100 | 1018 |
| Student, confidence recorded | 45.6 ± 2.8 | -1.6 ± 4.4 | -18.1 ± 4.1 | 0.0 | 59.0 / 3.7 | n/a | n/a | 77 |
| Student + own memory on demand | 43.6 ± 0.8 | -3.6 ± 3.9 | -20.1 ± 1.8 | 0.0 | 71.0 / 5.6 | n/a | n/a | 87 |
| Own notes, our trigger | 63.2 ± 4.0 | +16.0 ± 5.4 | -0.5 ± 3.3 | 100.0 | 71.0 / 5.6 | 59.1 / 3.6 | 100 | 1018 |
| No notes, our trigger | 63.2 ± 4.0 | +16.0 ± 5.4 | -0.5 ± 3.3 | 100.0 | n/a | 59.1 / 3.6 | 100 | 1018 |
| Trigger: stated confidence | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: answer probability | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: at random | 47.1 ± 0.8 | -0.0 ± 4.2 | -16.6 ± 2.8 | 13.1 | 65.8 / 3.7 | 8.6 / 0.7 | 15 | 99 |

## 7. Accuracy by tenth of the stream

Accuracy (%) on each tenth of the stream, mean of the three streams.

**DDXPlus**

| Configuration | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Student | 62.5 | 65.5 | 64.8 | 62.7 | 64.4 | 68.5 | 65.9 | 65.9 | 66.5 | 63.1 |
| Student + own memory | 65.7 | 70.3 | 67.8 | 68.4 | 71.0 | 68.9 | 68.8 | 72.9 | 69.3 | 69.5 |
| Cascade | 65.7 | 66.9 | 64.8 | 65.5 | 65.0 | 65.7 | 64.8 | 64.8 | 64.2 | 62.5 |
| **MaC&TTD (ours)** | 70.1 | 72.7 | 73.3 | 72.0 | 72.7 | 73.1 | 69.7 | 75.7 | 71.6 | 73.9 |
| Teacher | 73.6 | 75.0 | 74.2 | 72.5 | 72.0 | 76.1 | 68.9 | 73.8 | 74.1 | 71.8 |
| Student, confidence recorded | 64.6 | 65.9 | 64.2 | 64.6 | 64.6 | 65.7 | 64.4 | 65.2 | 63.6 | 62.5 |
| Student + own memory on demand | 61.6 | 64.2 | 61.4 | 61.0 | 65.7 | 64.4 | 63.3 | 63.1 | 62.1 | 62.3 |
| Own notes, our trigger | 66.1 | 65.5 | 61.8 | 61.6 | 65.9 | 65.2 | 64.2 | 64.2 | 62.1 | 62.3 |
| No notes, our trigger | 66.3 | 66.7 | 65.2 | 63.4 | 65.0 | 69.5 | 66.3 | 66.5 | 66.7 | 63.6 |
| Trigger: stated confidence | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: answer probability | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: at random | 62.5 | 61.7 | 65.9 | 66.9 | 66.5 | 67.2 | 65.5 | 72.9 | 70.6 | 69.9 |

**BFCL V4 multi-turn**

| Configuration | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Student | 43.3 | 48.8 | 44.6 | 46.2 | 45.8 | 44.6 | 46.2 | 47.5 | 42.9 | 45.4 |
| Student + own memory | 46.2 | 45.0 | 40.0 | 44.2 | 50.4 | 48.8 | 42.9 | 47.1 | 44.2 | 47.1 |
| Cascade | 43.8 | 46.7 | 47.9 | 51.2 | 51.2 | 47.5 | 45.8 | 49.2 | 44.2 | 52.1 |
| **MaC&TTD (ours)** | 54.6 | 55.4 | 47.5 | 45.8 | 52.9 | 51.2 | 48.8 | 45.4 | 44.6 | 51.7 |
| Teacher | 61.7 | 62.9 | 62.5 | 61.7 | 65.0 | 65.8 | 59.2 | 65.8 | 63.8 | 67.5 |
| Student, confidence recorded | 37.5 | 44.6 | 43.8 | 45.8 | 47.1 | 45.0 | 43.3 | 45.0 | 42.1 | 47.9 |
| Student + own memory on demand | 42.9 | 42.9 | 40.0 | 44.6 | 45.0 | 44.2 | 40.4 | 48.3 | 43.3 | 47.1 |
| Own notes, our trigger | 53.3 | 48.3 | 46.2 | 45.0 | 45.4 | 46.2 | 41.2 | 48.3 | 44.2 | 47.5 |
| No notes, our trigger | 53.3 | 53.8 | 48.8 | 46.7 | 44.6 | 46.7 | 47.1 | 47.5 | 43.3 | 45.8 |
| Trigger: stated confidence | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: answer probability | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: at random | 45.0 | 50.0 | 48.3 | 50.0 | 53.8 | 53.3 | 49.6 | 49.6 | 52.9 | 52.9 |

## 8. Teacher calls by tenth of the stream

% of each tenth's tasks whose served answer is the teacher's.

**DDXPlus**

| Configuration | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Cascade | 8.3 | 6.6 | 6.4 | 7.8 | 5.5 | 5.1 | 6.1 | 6.8 | 6.6 | 7.2 |
| **MaC&TTD (ours)** | 25.2 | 8.1 | 5.3 | 4.9 | 4.2 | 4.0 | 3.0 | 3.6 | 3.2 | 4.7 |
| Teacher | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Own notes, our trigger | 25.2 | 8.1 | 5.3 | 4.9 | 4.2 | 4.0 | 3.0 | 3.6 | 3.2 | 4.7 |
| No notes, our trigger | 25.2 | 8.1 | 5.3 | 4.9 | 4.2 | 4.0 | 3.0 | 3.6 | 3.2 | 4.7 |
| Trigger: stated confidence | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: answer probability | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: at random | 7.0 | 7.0 | 5.1 | 7.2 | 4.2 | 6.6 | 7.0 | 9.4 | 6.1 | 6.8 |

**BFCL V4 multi-turn**

| Configuration | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Cascade | 16.7 | 12.9 | 17.5 | 13.8 | 15.0 | 11.7 | 11.7 | 12.9 | 11.7 | 15.0 |
| **MaC&TTD (ours)** | 52.1 | 30.4 | 20.0 | 11.7 | 7.9 | 7.5 | 2.9 | 1.7 | 3.8 | 0.8 |
| Teacher | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Own notes, our trigger | 52.1 | 30.4 | 20.0 | 11.7 | 7.9 | 7.5 | 2.9 | 1.7 | 3.8 | 0.8 |
| No notes, our trigger | 52.1 | 30.4 | 20.0 | 11.7 | 7.9 | 7.5 | 2.9 | 1.7 | 3.8 | 0.8 |
| Trigger: stated confidence | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: answer probability | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: at random | 15.4 | 11.2 | 12.5 | 15.4 | 11.7 | 12.1 | 15.8 | 14.6 | 15.4 | 14.6 |

## 9. The memory

Rows with a memory. Learned from: the task was judged and notes were asked for. Verdicts: the judge's, on the served answer and, beside the teacher, on the student's attempt; success and agreement over the readable ones.

**DDXPlus**

| Configuration | Tasks that read notes (%) | Tasks learned from (%) | Tasks that left notes (%) | Notes stored a stream | Notes per task that left some | Verdicts a stream | Verdicts of success (%) | Verdicts that agree with the grade (%) |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Student + own memory | 99.9 | 100.0 | 100.0 | 4,794 | 2.72 | 1,764 | 97.1 | 70.7 |
| **MaC&TTD (ours)** | 99.9 | 6.6 | 6.6 | 259 | 2.21 | 234 | 92.7 | 75.6 |
| Student + own memory on demand | 99.9 | 6.6 | 6.6 | 313 | 2.67 | 117 | 95.7 | 61.3 |
| Own notes, our trigger | 99.9 | 6.6 | 6.6 | 313 | 2.67 | 117 | 95.7 | 61.3 |
| Trigger: stated confidence | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: answer probability | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: at random | 98.9 | 6.6 | 6.6 | 286 | 2.44 | 234 | 93.6 | 74.2 |

**BFCL V4 multi-turn**

| Configuration | Tasks that read notes (%) | Tasks learned from (%) | Tasks that left notes (%) | Notes stored a stream | Notes per task that left some | Verdicts a stream | Verdicts of success (%) | Verdicts that agree with the grade (%) |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Student + own memory | 99.9 | 100.0 | 100.0 | 2,248 | 2.81 | 800 | 75.8 | 58.7 |
| **MaC&TTD (ours)** | 99.9 | 13.9 | 13.9 | 290 | 2.61 | 222 | 72.2 | 72.7 |
| Student + own memory on demand | 99.9 | 13.9 | 13.9 | 306 | 2.75 | 111 | 72.6 | 54.8 |
| Own notes, our trigger | 99.9 | 13.9 | 13.9 | 306 | 2.75 | 111 | 72.6 | 54.8 |
| Trigger: stated confidence | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: answer probability | -- | -- | -- | -- | -- | -- | -- | -- |
| Trigger: at random | 99.7 | 13.9 | 13.9 | 298 | 2.68 | 222 | 76.1 | 72.5 |

## 10. Which tasks a trigger picks

Picked: sent to the teacher (for the student on demand, the tasks it learns from). Unseen: the first task of its type in the stream; seen: every later one.

**DDXPlus**

| Configuration | Reads | Tasks picked (%) | Unseen tasks picked (%) | Seen tasks picked (%) | First tenth (%) | Last tenth (%) |
| --- | --- | :-: | :-: | :-: | :-: | :-: |
| **MaC&TTD (ours)** | the task, the memory (reranker) | 6.6 | 57.1 | 5.2 | 25.2 | 4.7 |
| Student + own memory on demand | the task, the memory (reranker) | 6.6 | 57.1 | 5.2 | 25.2 | 4.7 |
| Cascade | the student's answer tokens | 6.6 | 8.8 | 6.6 | 8.3 | 7.2 |
| Trigger: stated confidence | the student's answer, then its stated confidence | -- | -- | -- | -- | -- |
| Trigger: answer probability | the student's answer tokens | -- | -- | -- | -- | -- |
| Trigger: at random | nothing (a draw with the seed) | 6.6 | 5.4 | 6.7 | 7.0 | 6.8 |

**BFCL V4 multi-turn**

| Configuration | Reads | Tasks picked (%) | Unseen tasks picked (%) | Seen tasks picked (%) | First tenth (%) | Last tenth (%) |
| --- | --- | :-: | :-: | :-: | :-: | :-: |
| **MaC&TTD (ours)** | the task, the memory (reranker) | 13.9 | 47.7 | 2.6 | 52.1 | 0.8 |
| Student + own memory on demand | the task, the memory (reranker) | 13.9 | 47.7 | 2.6 | 52.1 | 0.8 |
| Cascade | the student's answer tokens | 13.9 | 16.5 | 13.0 | 16.7 | 15.0 |
| Trigger: stated confidence | the student's answer, then its stated confidence | -- | -- | -- | -- | -- |
| Trigger: answer probability | the student's answer tokens | -- | -- | -- | -- | -- |
| Trigger: at random | nothing (a draw with the seed) | 13.9 | 13.2 | 14.1 | 15.4 | 14.6 |
