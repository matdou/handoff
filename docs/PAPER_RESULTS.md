# Paper results

The data tables of the paper (`paper_v3/main.tex`), in its order. Student `student_gemma_think` (Gemma 4 E4B), teacher
`teacher_proxy` (Gemma 4 31B, 4-bit), both with thinking on. DDXPlus (1,764 tasks a stream) and BFCL V4 multi-turn
(800 tasks a stream), three streams (seeds 0, 1, 2). How to make the runs: [README](../README.md#reproduce-the-paper).
The worked example of the paper's appendix is in [PAPER_APPENDIX.md](PAPER_APPENDIX.md).

- **Accuracy**: % of tasks whose served answer is correct, mean of the three streams. **±**: one standard error,
  with the tasks of one type in one stream as a cluster (147 clusters on DDXPlus, 600 on BFCL).
- **Teacher calls**: % of the tasks the teacher answers.
- **--**: the runs are not finished yet. **n/a**: does not apply.
- Numbers as of 2026-12-07, when MaC&TTD on BFCL had 197 / 331 / 339 of its 800 tasks done in the three streams.

## The rows

| Row | Condition (configs/conditions/) | What it is |
|---|---|---|
| Student | `no_memory_student` | the student answers every task, without memory |
| Student + own memory | `full_stream_student` | ReasoningBank: on every task the student answers with the retrieved notes, judges its answer and writes notes |
| Cascade | `no_memory_student_confidence` + `no_memory_teacher` | the student answers every task; on the tasks where its answer tokens are least probable (as many as MaC&TTD sends) the Teacher row's answer is served |
| **MaC&TTD (ours)** | `q3a_on_demand_teacher_no_memory` | the reranker sends the new tasks to the teacher, whose answer is served; the student also attempts them and writes notes by contrasting its attempt with the teacher's answer; it answers every other task with the notes |
| Teacher | `no_memory_teacher` | the teacher answers every task, without memory |

## Table I. Main results, whole stream

Tokens: millions over a stream, input / output, mean of three streams, thinking counted as output. Teacher tokens:
the teacher's tokens as % of the Teacher row's.

**DDXPlus (1,764 tasks a stream)**

| System | Accuracy (%) | Teacher calls (%) | Student tokens in / out (M) | Teacher tokens in / out (M) | Teacher tokens (%) |
|---|:-:|:-:|:-:|:-:|:-:|
| Student | 65.0 ± 2.9 | n/a | 0.88 / 1.59 | n/a | n/a |
| Student + own memory | 69.3 ± 3.1 | n/a | 4.07 / 4.80 | n/a | n/a |
| Cascade | -- | -- | -- | -- | -- |
| **MaC&TTD (ours)** | 72.5 ± 3.0 | 6.6 | 1.47 / 1.69 | 0.19 / 0.35 | 21% |
| Teacher | 73.2 ± 2.9 | 100 | n/a | 0.88 / 1.74 | 100% |

**BFCL V4 multi-turn (800 tasks a stream)**

| System | Accuracy (%) | Teacher calls (%) | Student tokens in / out (M) | Teacher tokens in / out (M) | Teacher tokens (%) |
|---|:-:|:-:|:-:|:-:|:-:|
| Student | 45.5 ± 1.4 | n/a | 50.56 / 2.35 | n/a | n/a |
| Student + own memory | 45.6 ± 1.4 | n/a | 59.49 / 4.36 | n/a | n/a |
| Cascade | -- | -- | -- | -- | -- |
| **MaC&TTD (ours)** | -- | 13.9 | -- | -- | -- |
| Teacher | 63.6 ± 1.4 | 100 | n/a | 50.21 / 2.76 | 100% |

## Table II. BFCL by variant of a scenario

Accuracy (%) on the 200 tasks of each variant, and the % of them the trigger sends to the teacher (means of
three streams).

| Variant | Student | Student + own memory | MaC&TTD | Teacher | Teacher calls (%) |
|---|:-:|:-:|:-:|:-:|:-:|
| Base task | 55.3 | 60.3 | -- | 76.0 | 13.8 |
| Function withheld | 46.5 | 44.7 | -- | 70.2 | 12.7 |
| Parameter missing | 46.7 | 42.8 | -- | 57.3 | 14.2 |
| Long results | 33.7 | 34.5 | -- | 50.8 | 14.8 |

## Table III. The last 10% of the stream

Accuracy as in Table I, and the teacher's share of the tasks and of the Teacher row's tokens on that part.

**DDXPlus (the last 176 tasks of a stream)**

| System | Accuracy (%) | Teacher calls (%) | Teacher tokens (%) |
|---|:-:|:-:|:-:|
| Student | 63.1 ± 3.4 | n/a | n/a |
| Student + own memory | 69.5 ± 3.7 | n/a | n/a |
| Cascade | -- | -- | -- |
| **MaC&TTD (ours)** | 73.9 ± 3.3 | 4.7 | 16% |
| Teacher | 71.8 ± 3.4 | 100 | 100% |

**BFCL V4 multi-turn (the last 80 tasks of a stream)**

| System | Accuracy (%) | Teacher calls (%) | Teacher tokens (%) |
|---|:-:|:-:|:-:|
| Student | 45.4 ± 3.4 | n/a | n/a |
| Student + own memory | 47.1 ± 3.4 | n/a | n/a |
| Cascade | -- | -- | -- |
| **MaC&TTD (ours)** | -- | 0.8 | -- |
| Teacher | 67.5 ± 3.1 | 100 | 100% |

## Table IV. Is the student learning?

Accuracy (%) on the tasks the student answers alone under MaC&TTD (93.4% of DDXPlus, 86.1% of BFCL): the
same tasks in every row, the Teacher included. Gain: over the Student on those tasks, in points.

| Who answers | DDXPlus accuracy | DDXPlus gain | BFCL accuracy | BFCL gain |
|---|:-:|:-:|:-:|:-:|
| Student | 65.4 ± 2.9 | n/a | 45.3 ± 1.5 | n/a |
| Student + own memory | 69.5 ± 3.1 | +4.1 ± 1.7 | 45.4 ± 1.4 | +0.1 ± 1.2 |
| **Student in MaC&TTD** | 72.6 ± 3.0 | +7.2 ± 2.1 | -- | -- |
| Teacher | 73.2 ± 2.9 | +7.8 ± 1.6 | 63.7 ± 1.4 | +18.4 ± 1.5 |

## Table V. Ablation of the distillation: what the student reads

Every row uses the same trigger, so the teacher answers the same new tasks. Accuracy (%) on all tasks. Own notes and
no notes are assembled from two runs: the Teacher row's answers on the new tasks, and on the others the answers of
`on_demand_student` (own notes) or of the Student row (no notes).

| System | Notes the student reads | DDXPlus | BFCL |
|---|:-:|:-:|:-:|
| **MaC&TTD (ours)** | from the teacher's answers | 72.5 ± 3.0 | -- |
| Own notes | written by the student alone | -- | -- |
| No notes | none: cascading only | 65.9 ± 2.8 | 47.8 ± 1.4 |

## Table VI. Ablation of the trigger

Each row decides differently which tasks go to the teacher, and distils them as MaC&TTD does. Calls: % of tasks the
teacher answers. Wait: seconds to the answer of a task sent to the teacher. Conditions: stated confidence
`q3a_unsure_stated`, answer probability `q3a_unsure_probability` (both set their threshold on the
`no_memory_student_confidence` pass), at random `q3a_at_random_teacher_no_memory`.

| Trigger | Reads | To set | Teacher starts | DDXPlus calls | DDXPlus accuracy | DDXPlus wait (s) | BFCL calls | BFCL accuracy |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| **Novelty in memory (ours)** | the task, the memory | nothing | at once | 6.6 | 72.5 ± 3.0 | 57 | 13.9 | -- |
| Stated confidence | the student's answer | a threshold | after the student | -- | -- | -- | -- | -- |
| Answer probability | its token probabilities | a threshold | after the student | -- | -- | -- | -- | -- |
| At random | nothing | the share | at once | 6.6 | -- | -- | 13.9 | -- |

## Table VII. What the retrieved notes do to the student

DDXPlus tasks the student answers alone under MaC&TTD. Tasks: % of those tasks. No memory: the Student row's accuracy
(%) on them; with the notes: the student's under MaC&TTD; change: the difference in points.

| The notes come from a task with | Tasks (%) | No memory | With the notes | Change |
|---|:-:|:-:|:-:|:-:|
| the same diagnosis | 85.1 | 66.2 | 76.3 | +10.1 ± 2.3 |
| another diagnosis | 14.9 | 61.1 | 51.3 | -9.8 ± 4.7 |

| The answer served on that task is | Tasks (%) | No memory | With the notes | Change |
|---|:-:|:-:|:-:|:-:|
| right for this task | 64.8 | 80.1 | 95.4 | +15.3 ± 2.6 |
| wrong for this task | 35.2 | 38.6 | 30.7 | -7.9 ± 3.0 |
