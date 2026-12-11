# Paper results

The data tables of the paper (`paper_v3/main.tex`), in its order. Student `student_gemma_think` (Gemma 4 E4B), teacher
`teacher_proxy` (Gemma 4 31B, 4-bit), both with thinking on. DDXPlus (1,764 tasks a stream) and BFCL V4 multi-turn
(800 tasks a stream), three streams (seeds 0, 1, 2). How to make the runs: [README](../README.md#reproduce-the-paper).
The worked example of the paper's appendix is in [PAPER_APPENDIX.md](PAPER_APPENDIX.md), and every run's measures,
beyond what the paper shows, in [PAPER_RESULTS_FULL.md](PAPER_RESULTS_FULL.md).

- **Accuracy**: % of tasks whose served answer is correct, mean of the three streams. **±**: the standard
  deviation over the three streams; for a difference between two rows, of the three streams' differences.
- **Teacher calls**: % of the tasks the teacher answers.
- **--**: the runs are not finished yet. **n/a**: does not apply.
- Numbers as of 2026-12-11. Still running: the two confidence triggers of Table V (`q3a_unsure_stated`,
  `q3a_unsure_probability`).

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
| Student | 65.0 ± 0.5 | n/a | 0.88 / 1.59 | n/a | n/a |
| Student + own memory | 69.3 ± 0.2 | n/a | 4.07 / 4.80 | n/a | n/a |
| Cascade | 65.0 ± 0.2 | 6.6 | 0.88 / 1.58 | 0.06 / 0.13 | 7% |
| **MaC&TTD (ours)** | 72.5 ± 2.5 | 6.6 | 1.47 / 1.69 | 0.19 / 0.35 | 21% |
| Teacher | 73.2 ± 0.2 | 100 | n/a | 0.88 / 1.74 | 100% |

**BFCL V4 multi-turn (800 tasks a stream)**

| System | Accuracy (%) | Teacher calls (%) | Student tokens in / out (M) | Teacher tokens in / out (M) | Teacher tokens (%) |
|---|:-:|:-:|:-:|:-:|:-:|
| Student | 45.5 ± 1.3 | n/a | 50.56 / 2.35 | n/a | n/a |
| Student + own memory | 45.6 ± 1.3 | n/a | 59.49 / 4.36 | n/a | n/a |
| Cascade | 48.0 ± 2.2 | 13.9 | 50.71 / 2.35 | 6.65 / 0.49 | 13% |
| **MaC&TTD (ours)** | 49.8 ± 1.3 | 13.9 | 56.05 / 2.83 | 7.01 / 0.62 | 14% |
| Teacher | 63.6 ± 0.5 | 100 | n/a | 50.21 / 2.76 | 100% |

## Table II. The last 10% of the stream

Accuracy as in Table I, and the teacher's share of the tasks and of the Teacher row's tokens on that part.

**DDXPlus (the last 176 tasks of a stream)**

| System | Accuracy (%) | Teacher calls (%) | Teacher tokens (%) |
|---|:-:|:-:|:-:|
| Student | 63.1 ± 1.7 | n/a | n/a |
| Student + own memory | 69.5 ± 1.8 | n/a | n/a |
| Cascade | 62.5 ± 0.6 | 7.2 | 7% |
| **MaC&TTD (ours)** | 73.9 ± 2.0 | 4.7 | 16% |
| Teacher | 71.8 ± 2.7 | 100 | 100% |

**BFCL V4 multi-turn (the last 80 tasks of a stream)**

| System | Accuracy (%) | Teacher calls (%) | Teacher tokens (%) |
|---|:-:|:-:|:-:|
| Student | 45.4 ± 5.1 | n/a | n/a |
| Student + own memory | 47.1 ± 2.9 | n/a | n/a |
| Cascade | 52.1 ± 1.9 | 15.0 | 15% |
| **MaC&TTD (ours)** | 51.7 ± 0.7 | 0.8 | 1% |
| Teacher | 67.5 ± 4.3 | 100 | 100% |

## Table III. Is the student learning?

Accuracy (%) on the tasks the student answers alone under MaC&TTD (93.4% of DDXPlus, 86.1% of BFCL): the
same tasks in every row, the Teacher included. Gain: over the Student on those tasks, in points.

| Who answers | DDXPlus accuracy | DDXPlus gain | BFCL accuracy | BFCL gain |
|---|:-:|:-:|:-:|:-:|
| Student | 65.4 ± 0.5 | n/a | 45.3 ± 2.2 | n/a |
| Student + own memory | 69.5 ± 0.4 | +4.1 ± 0.5 | 45.4 ± 1.1 | +0.1 ± 3.2 |
| **Student in MaC&TTD** | 72.6 ± 2.5 | +7.2 ± 2.8 | 47.6 ± 1.5 | +2.3 ± 2.5 |
| Teacher | 73.2 ± 0.3 | +7.8 ± 0.5 | 63.7 ± 0.9 | +18.4 ± 2.7 |

## Table IV. Ablation of the distillation: what the student reads

Every row uses the same trigger, so the teacher answers the same new tasks. Accuracy (%) on all tasks. Own notes and
no notes are assembled from two runs: the Teacher row's answers on the new tasks, and on the others the answers of
`on_demand_student` (own notes) or of the Student row (no notes).

| System | Notes the student reads | DDXPlus | BFCL |
|---|:-:|:-:|:-:|
| **MaC&TTD (ours)** | from the teacher's answers | 72.5 ± 2.5 | 49.8 ± 1.3 |
| Own notes | written by the student alone | 63.9 ± 3.8 | 46.6 ± 3.0 |
| No notes | none: cascading only | 65.9 ± 0.5 | 47.8 ± 1.8 |

## Table V. Ablation of the trigger

Each row decides differently which tasks go to the teacher, and distils them as MaC&TTD does. Calls: % of tasks the
teacher answers. Wait: seconds to the answer of a task sent to the teacher. Conditions: stated confidence
`q3a_unsure_stated`, answer probability `q3a_unsure_probability` (both set their threshold on the
`no_memory_student_confidence` pass), at random `q3a_at_random_teacher_no_memory`.

| Trigger | Reads | To set | Teacher starts | DDXPlus calls | DDXPlus accuracy | DDXPlus wait (s) | BFCL calls | BFCL accuracy |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| **Novelty in memory (ours)** | the task, the memory | nothing | at once | 6.6 | 72.5 ± 2.5 | 57 | 13.9 | 49.8 ± 1.3 |
| Stated confidence | the student's answer | a threshold | after the student | -- | -- | -- | -- | -- |
| Answer probability | its token probabilities | a threshold | after the student | -- | -- | -- | -- | -- |
| At random | nothing | the share | at once | 6.6 | 67.0 ± 1.0 | 40 | 13.9 | 50.5 ± 1.0 |

## Table VI. What the retrieved notes do to the student

DDXPlus tasks the student answers alone under MaC&TTD. Tasks: % of those tasks. No memory: the Student row's accuracy
(%) on them; with the notes: the student's under MaC&TTD; change: the difference in points.

| The notes come from a task with | Tasks (%) | No memory | With the notes | Change |
|---|:-:|:-:|:-:|:-:|
| the same diagnosis | 85.1 | 66.2 | 76.3 | +10.1 ± 4.5 |
| another diagnosis | 14.9 | 61.1 | 51.3 | -9.8 ± 8.3 |

| The answer served on that task is | Tasks (%) | No memory | With the notes | Change |
|---|:-:|:-:|:-:|:-:|
| right for this task | 64.8 | 80.1 | 95.4 | +15.3 ± 2.1 |
| wrong for this task | 35.2 | 38.6 | 30.7 | -7.9 ± 1.2 |
