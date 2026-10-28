# Student baseline

Gemma 4 E4B without memory (`no_memory_student`) on all four benchmarks, thinking off (`student_gemma`) and on (`student_gemma_think`). 3 seeds, one A6000, 16 tasks in flight, code at commit `064f3b2` (`6ff7016` for BFCL); these are the no-memory runs of [STUDENT_REASONING_BANK_BASELINE.md](STUDENT_REASONING_BANK_BASELINE.md). Each stream is split at its midpoint, where every two-phase condition hands off (`handoff_at: 0.5`; `half_stream_student` freezes its memory there). Every run prints its accuracy on both halves, and runs with the same seed answer the same tasks in the same order, so any run's second half can be compared with the Second half column here. Halves: MATH-500 250 + 250 tasks, DDXPlus 882 + 882, BFCL 400 + 400, Spider 1,073 + 1,074.

Thinking helps most on BFCL (19.7% → 44.1%) and DDXPlus (55.7% → 64.8%), and little on MATH-500 (91.7% → 93.7%) and Spider (76.4% → 77.3%). Each seed shuffles the stream, so the halves are random splits: their seed-averaged accuracies differ by at most 1.8 points (BFCL, thinking off), and a single seed's by up to 4.0 (MATH-500, thinking on).

## Accuracy (%, mean ± sample std over 3 seeds)

| Benchmark | Thinking | All | First half | Second half |
|---|---|---|---|---|
| MATH-500 | off | 91.7 ± 0.7 | 91.5 ± 1.8 | 91.9 ± 0.5 |
| MATH-500 | on | 93.7 ± 0.2 | 94.0 ± 1.6 | 93.5 ± 1.7 |
| DDXPlus | off | 55.7 ± 0.4 | 55.4 ± 0.7 | 56.1 ± 1.4 |
| DDXPlus | on | 64.8 ± 0.4 | 64.7 ± 0.3 | 65.0 ± 1.1 |
| BFCL | off | 19.7 ± 0.9 | 18.8 ± 0.5 | 20.6 ± 1.4 |
| BFCL | on | 44.1 ± 0.4 | 43.5 ± 1.4 | 44.8 ± 0.7 |
| Spider | off | 76.4 ± 0.3 | 76.4 ± 0.9 | 76.3 ± 1.1 |
| Spider | on | 77.3 ± 0.3 | 77.6 ± 1.1 | 76.9 ± 0.6 |

## Cost and failures (3 seeds)

| Benchmark | Thinking | Output tokens per task (thinking included) | Run time (min) | No answer |
|---|---|---|---|---|
| MATH-500 | off | 1,189 | 13–15 | 4 / 1,500 |
| MATH-500 | on | 2,206 | 25–27 | 1 / 1,500 |
| DDXPlus | off | 5 | 1–2 | 7 / 5,292 |
| DDXPlus | on | 901 | 32–33 | 7 / 5,292 |
| BFCL | off | 455 | 12–19 | 136 / 2,400 |
| BFCL | on | 2,976 | 60–64 | 180 / 2,400 |
| Spider | off | 53 | 2 | 0 / 6,441 |
| Spider | on | 325 | 14 | 0 / 6,441 |

- No answer: MATH-500 without a `\boxed{}` answer, DDXPlus not one of the 49 labels, Spider with an empty reply, BFCL stopped early (see below). No MATH-500, DDXPlus or Spider answer was cut off at `max_tokens`.
- Run time: minutes from a run's start to its last row, min–max over seeds; vLLM startup comes on top.
- BFCL stops a task early when a request overflows the 32k context (89 tasks with thinking off, 118 with it on) or a turn exceeds 20 steps (47 and 62). Nearly every overflow comes right after a `get_stock_info` call in a long-context task, where its result carries 4,000 extra numbers.
- BFCL makes about 10 model calls per task (9.7 with thinking off, 10.1 with it on) and re-sends the growing conversation with each: 61k and 63k input tokens per task.
