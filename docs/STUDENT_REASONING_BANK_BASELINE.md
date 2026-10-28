# Student ReasoningBank baseline

Gemma 4 E4B in every role (actor, judge and extractor; thinking on or off applies to all of them). ReasoningBank is `half_stream_student`: it learns on the first half of the stream (in batches of 16, each using the memories of earlier batches), then answers the second half with its memory frozen. The baseline is `no_memory_student`. 3 seeds, one A6000, 16 tasks in flight. This reruns [WEEK2.md](WEEK2.md) on the merged code (commit `064f3b2`) and adds BFCL and Spider; on BFCL, the judge and extractor read the last 12,000 characters of the conversation instead of a single answer. MATH-500 and DDXPlus accuracies match WEEK2 within seed noise.

ReasoningBank helps most on DDXPlus with thinking off (+9.0 points on the frozen second half, paired by seed) and adds about 3 points on BFCL (+3.0 off, +2.8 on, higher in every seed). Elsewhere it changes little: +1.9 on DDXPlus with thinking on (+1.0, +4.3 and +0.5 by seed), -0.2 and -0.6 on Spider (off, on), and -1.1 and -1.6 on MATH-500, lower in every seed. The self-judge (first half) approves 94–99% of answers, including 70–96% of the wrong ones, except on BFCL, where it approves 74% while only 22% (thinking off) or 43% (on) are right.

## Accuracy (%, mean ± sample std over 3 seeds)

| Benchmark | Thinking | Method | All | First half | Second half |
|---|---|---|---|---|---|
| MATH-500 | off | No memory | 91.7 ± 0.7 | 91.5 ± 1.8 | 91.9 ± 0.5 |
| MATH-500 | off | ReasoningBank | 91.3 ± 1.2 | 91.9 ± 2.2 | 90.8 ± 0.7 |
| MATH-500 | on | No memory | 93.7 ± 0.2 | 94.0 ± 1.6 | 93.5 ± 1.7 |
| MATH-500 | on | ReasoningBank | 92.4 ± 0.5 | 92.9 ± 1.3 | 91.9 ± 1.2 |
| DDXPlus | off | No memory | 55.7 ± 0.4 | 55.4 ± 0.7 | 56.1 ± 1.4 |
| DDXPlus | off | ReasoningBank | 64.0 ± 1.2 | 63.0 ± 1.4 | 65.1 ± 2.1 |
| DDXPlus | on | No memory | 64.8 ± 0.4 | 64.7 ± 0.3 | 65.0 ± 1.1 |
| DDXPlus | on | ReasoningBank | 66.7 ± 1.8 | 66.5 ± 0.6 | 66.9 ± 3.2 |
| BFCL | off | No memory | 19.2 ± 0.6 | 18.3 ± 0.4 | 20.1 ± 0.8 |
| BFCL | off | ReasoningBank | 22.7 ± 0.6 | 22.3 ± 0.7 | 23.1 ± 0.8 |
| BFCL | on | No memory | 41.9 ± 0.8 | 41.3 ± 2.8 | 42.5 ± 1.5 |
| BFCL | on | ReasoningBank | 44.0 ± 0.9 | 42.6 ± 0.9 | 45.3 ± 1.3 |
| Spider | off | No memory | 76.4 ± 0.3 | 76.4 ± 0.9 | 76.3 ± 1.1 |
| Spider | off | ReasoningBank | 76.5 ± 0.5 | 76.9 ± 0.7 | 76.1 ± 0.8 |
| Spider | on | No memory | 77.3 ± 0.3 | 77.6 ± 1.1 | 76.9 ± 0.6 |
| Spider | on | ReasoningBank | 76.7 ± 0.1 | 77.2 ± 0.9 | 76.3 ± 1.1 |

## Self-judge verdicts (first half, 3 seeds pooled)

| Benchmark | Thinking | Judged success | Wrong answers judged failure | Right answers judged failure |
|---|---|---|---|---|
| MATH-500 | off | 99.2% | 6 / 61 | 0 / 689 |
| MATH-500 | on | 97.6% | 16 / 53 | 2 / 697 |
| DDXPlus | off | 98.2% | 41 / 980 | 6 / 1,666 |
| DDXPlus | on | 97.5% | 56 / 886 | 10 / 1,760 |
| BFCL | off | 73.7% | 302 / 933 | 14 / 267 |
| BFCL | on | 74.3% | 238 / 689 | 70 / 511 |
| Spider | off | 94.3% | 117 / 745 | 66 / 2,474 |
| Spider | on | 96.6% | 59 / 735 | 50 / 2,484 |

5 of the 15,630 verdicts, all on BFCL, gave no readable status; they count as failures, as in the run.

## Run time (minutes from a run's start to its last row, min–max over seeds; vLLM startup comes on top)

| Benchmark | Thinking | No memory | ReasoningBank |
|---|---|---|---|
| MATH-500 | off | 13–15 | 35–40 |
| MATH-500 | on | 25–27 | 66–71 |
| DDXPlus | off | 1–2 | 20–21 |
| DDXPlus | on | 32–33 | 76–85 |
| BFCL | off | 13–18 | 46–52 |
| BFCL | on | 55–63 | 140–164 |
| Spider | off | 2 | 33 |
| Spider | on | 14 | 77–80 |

Before its first task, a ReasoningBank run loads the embedder and embeds the stream. That took at most 30 s in 17 of the 24 runs but 2–11 min in the other 7, which explains most of the spread for MATH-500 with thinking off (35–40) and DDXPlus with thinking on (76–85).

## BFCL: what the memory changes (whole stream, 3 seeds pooled)

- Fewer tasks with calls written as JSON (e.g. `[{"name": ..., "params": ...}]`) instead of BFCL's `[func(arg=value)]`; such a reply ends the turn without running any call: 10 tasks instead of 93 with thinking off, 24 instead of 119 with it on.
- More actor calls per task (11.1 instead of 9.6 with thinking off, 10.2 instead of 9.6 with it on) and more tasks stopped early. With thinking off, 98 tasks instead of 30 exceed the 20-step limit in a turn and 116 instead of 90 overflow the 32k context; with thinking on, 24 instead of 17 and 132 instead of 119.
