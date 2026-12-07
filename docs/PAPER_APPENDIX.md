# Paper appendix: the handoff sweep, and the cut-off set by hand

> **These numbers are being redone.** Everything on this page comes from commit `9550536`, which ran tasks in batches of 16: a batch only read what earlier batches had stored. The code no longer has batches: the stream runs as if one task at a time, and a task reads what every task before it left (see the [README](../README.md#reasoningbank)). The 72 runs are being made again that way; until this note goes, the numbers and the description of the runs below are the earlier ones.

The numbers behind the paper's appendix. Same models, benchmarks and seeds as [PAPER_RESULTS.md](PAPER_RESULTS.md) (teacher `teacher_proxy`, student `student_gemma_think`, DDXPlus and BFCL, seeds 0, 1 and 2), and the same definitions:

- **A gain** is the difference between two runs of the same seed, task by task, in points.
- **±** is the standard error of that mean difference, with the tasks of one type in a seed counted as one group.
- **Teacher tokens** are the teacher's input and output tokens, as a share of what its own ReasoningBank run spends on the whole stream.

These runs used options of `handoff.run` that the code no longer has, so there is no command here: the paper's main results don't need them. The rows are kept (see [Where the rows are](#where-the-rows-are)).

## A1: the handoff sweep

How long must the teacher stay? The handoff is moved from 50% of the stream to 5, 10, 15 or 25%. The teacher's roles work on the tasks before it, and the student answers every task after it alone, with the memory frozen.

Accuracy (%) of the student alone on the last 50% of the stream, the same tasks for every handoff. There the student's own ReasoningBank, frozen at 50%, scores 66.9 on DDXPlus and 46.2 on BFCL.

| Handoff at | 5% | 10% | 15% | 25% | 50% |
|---|---|---|---|---|---|
| DDXPlus, Q1 | 69.3 | 71.4 | 72.8 | 73.1 | 73.0 |
| DDXPlus, Q3a | 72.9 | 73.2 | 73.8 | 74.6 | 74.8 |
| DDXPlus, Q3b | 71.0 | 71.9 | 73.6 | 74.8 | 74.3 |
| BFCL, Q1 | 49.4 | 49.7 | 50.5 | 48.5 | 48.3 |
| BFCL, Q3a | 48.4 | 49.4 | 48.8 | 49.5 | 50.1 |
| BFCL, Q3b | 46.6 | 48.0 | 48.3 | 48.1 | 48.9 |

The same cells as gains over the student's own ReasoningBank:

| Handoff at | 5% | 10% | 15% | 25% | 50% |
|---|---|---|---|---|---|
| DDXPlus, Q1 | +2.4 ± 1.9 | +4.5 ± 2.1 | +5.8 ± 2.3 | +6.2 ± 2.2 | +6.0 ± 2.1 |
| DDXPlus, Q3a | +6.0 ± 2.0 | +6.3 ± 1.9 | +6.9 ± 2.1 | +7.6 ± 1.9 | +7.8 ± 1.9 |
| DDXPlus, Q3b | +4.1 ± 2.0 | +5.0 ± 2.0 | +6.7 ± 2.0 | +7.8 ± 1.8 | +7.4 ± 1.8 |
| BFCL, Q1 | +3.2 ± 1.5 | +3.4 ± 1.5 | +4.2 ± 1.4 | +2.2 ± 1.4 | +2.1 ± 1.5 |
| BFCL, Q3a | +2.2 ± 1.5 | +3.2 ± 1.4 | +2.6 ± 1.5 | +3.2 ± 1.6 | +3.8 ± 1.6 |
| BFCL, Q3b | +0.3 ± 1.4 | +1.8 ± 1.5 | +2.1 ± 1.4 | +1.8 ± 1.5 | +2.7 ± 1.4 |

Teacher tokens (%):

| Handoff at | 5% | 10% | 15% | 25% | 50% |
|---|---|---|---|---|---|
| DDXPlus, Q1 | 5.1 | 10.1 | 15.2 | 25.2 | 50.0 |
| DDXPlus, Q3a | 5.2 | 10.3 | 15.5 | 25.7 | 51.1 |
| DDXPlus, Q3b | 3.5 | 7.2 | 10.8 | 17.9 | 35.4 |
| BFCL, Q1 | 4.9 | 10.0 | 14.8 | 24.8 | 50.3 |
| BFCL, Q3a | 4.9 | 10.0 | 15.0 | 25.2 | 50.9 |
| BFCL, Q3b | 0.5 | 0.9 | 1.4 | 2.3 | 4.5 |

- **How the runs were made.** A run with an earlier handoff started from the 50% run's rows before that handoff, so its memory is the 50% run's own, cut short. Only the student's answers after the handoff were run.
- **The 50% column** is Table 1 of [PAPER_RESULTS.md](PAPER_RESULTS.md).

## A2: the cut-off set by hand

The teacher on demand, with a fixed similarity of 0.85 under which a task counts as new, instead of the cut-off the stream sets itself. 0.85 was chosen on seed 0 from the task embeddings and the tasks' types, without running a model. Whole stream.

| | DDXPlus, Q3a | DDXPlus, Q3b | BFCL, Q3a | BFCL, Q3b |
|---|---|---|---|---|
| Teacher on (tasks / tokens), cut-off 0.85 | 19.2% / 20.6% | 19.2% / 13.8% | 25.6% / 25.5% | 25.6% / 2.3% |
| Teacher on (tasks / tokens), cut-off set by the stream | 12.5% / 13.7% | 12.5% / 9.2% | 21.8% / 21.0% | 21.8% / 2.0% |
| Accuracy (%), cut-off 0.85 | 72.4 | 72.1 | 51.2 | 47.3 |
| Its gain over the student's own ReasoningBank | +5.7 ± 1.8 | +5.5 ± 2.1 | +5.3 ± 1.2 | +1.4 ± 1.0 |
| Minus the cut-off set by the stream | −1.9 ± 1.5 | +1.8 ± 2.0 | +0.1 ± 1.1 | −1.9 ± 1.0 |

By seed:

| Benchmark | Seed | Cut-off 0.85, Q3a | Cut-off 0.85, Q3b | Tasks the teacher works on |
|---|---|---|---|---|
| DDXPlus | 0 | 72.6 | 72.4 | 352 of 1,764 |
| DDXPlus | 1 | 74.3 | 72.2 | 337 |
| DDXPlus | 2 | 70.3 | 71.8 | 327 |
| **DDXPlus** | **mean** | **72.4** | **72.1** | |
| BFCL | 0 | 50.4 | 48.1 | 207 of 800 |
| BFCL | 1 | 50.5 | 47.1 | 207 |
| BFCL | 2 | 52.9 | 46.8 | 200 |
| **BFCL** | **mean** | **51.2** | **47.3** | |

Letting the stream set the cut-off loses nothing clear against 0.85 set by hand, and the teacher works on fewer tasks.

## Where the rows are

On Insomnia, under `/insomnia001/depts/edu/COMSE6998_008_2026_3/mm5166/`, readable by `somedu`.

| Runs | Folder | Commit of the rows |
|---|---|---|
| A1, handoffs at 5 to 25% | `results_dynamic/`, folders `..._handoff0.05`, `0.1`, `0.15`, `0.25` | the 50% run's before the handoff; `92749c2` and `8c4b636` after it |
| A1, handoff at 50% | see [PAPER_RESULTS.md](PAPER_RESULTS.md#where-the-rows-are) | |
| A2, cut-off 0.85 | `results_full_stream/`, folders `..._handoff1_ondemand0.85` | `36ff6be`, `0f52361`, `731af5f` |

The options were `--handoff-at <fraction>` (where the handoff is), `--from <run folder>` (start from another run's rows before the handoff) and `--on-demand 0.85`.
