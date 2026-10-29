# Student ReasoningBank baseline

Gemma 4 E4B in every role (actor, judge and extractor; thinking on or off applies to all of them). ReasoningBank is `half_stream_student`: it learns on the first half of the stream (in batches of 16, each using the memories of earlier batches), then answers the second half with its memory frozen. The baseline is `no_memory_student`. 3 seeds, one A6000, 16 tasks in flight. This reruns [WEEK2.md](WEEK2.md) on the merged code (commit `064f3b2`) and adds BFCL and Spider. The BFCL runs come from commit `6ff7016`, which has two BFCL fixes from `407fec4`: a bare name in a call (`true` in `ls(a=true)`) is read as a string, as BFCL's own decoder does, instead of ending the turn, and each tweet gets its own mention list (bfcl_eval's `post_tweet` shared one across tasks). On BFCL, the judge and extractor read the last 12,000 characters of the conversation instead of a single answer. MATH-500 and DDXPlus accuracies match WEEK2 within seed noise.

ReasoningBank helps most on DDXPlus with thinking off (+9.0 points on the frozen second half, paired by seed). Elsewhere it changes little: +2.3 and +1.5 on BFCL (off, on; +0.0 to +4.8 by seed), +1.9 on DDXPlus with thinking on (+1.0, +4.3 and +0.5 by seed), -0.2 and -0.6 on Spider (off, on), and -1.1 and -1.6 on MATH-500, lower in every seed. The self-judge (first half) approves 94–99% of answers, including 70–96% of the wrong ones, except on BFCL, where it approves 74–75% while only 21.4% (thinking off) or 41.5% (on) are right.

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
| BFCL | off | No memory | 19.7 ± 0.9 | 18.8 ± 0.5 | 20.6 ± 1.4 |
| BFCL | off | ReasoningBank | 22.2 ± 1.4 | 21.4 ± 0.4 | 22.9 ± 2.7 |
| BFCL | on | No memory | 44.1 ± 0.4 | 43.5 ± 1.4 | 44.8 ± 0.7 |
| BFCL | on | ReasoningBank | 43.9 ± 1.6 | 41.5 ± 1.3 | 46.3 ± 2.2 |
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
| BFCL | off | 75.4% | 281 / 943 | 14 / 257 |
| BFCL | on | 73.7% | 247 / 702 | 69 / 498 |
| Spider | off | 94.3% | 117 / 745 | 66 / 2,474 |
| Spider | on | 96.6% | 59 / 735 | 50 / 2,484 |

- Wrong answers judged failure: of the answers the grader marked wrong (it checks the gold answer, which the judge never sees), how many the judge also called a failure, i.e. the mistakes it caught. On DDXPlus with thinking off, 980 answers were wrong and the judge caught 41; it called the other 939 a success, so their memory items describe them as what worked.
- Right answers judged failure: of the answers the grader marked right, how many the judge wrongly called a failure.
- 5 of the 15,630 verdicts, all on BFCL, gave no readable status; they count as failures, as in the run.

## Run time (minutes from a run's start to its last row, min–max over seeds; vLLM startup comes on top)

| Benchmark | Thinking | No memory | ReasoningBank |
|---|---|---|---|
| MATH-500 | off | 13–15 | 35–40 |
| MATH-500 | on | 25–27 | 66–71 |
| DDXPlus | off | 1–2 | 20–21 |
| DDXPlus | on | 32–33 | 76–85 |
| BFCL | off | 12–19 | 45–53 |
| BFCL | on | 60–64 | 148–170 |
| Spider | off | 2 | 33 |
| Spider | on | 14 | 77–80 |

Before its first task, a ReasoningBank run loads the embedder and embeds the stream. That took under 35 s in 14 of the 24 runs but 1–11 min in the other 10, which explains most of the spread for MATH-500 with thinking off (35–40) and DDXPlus with thinking on (76–85).

## BFCL: what the memory changes (whole stream, 3 seeds pooled)

- Fewer tasks with calls written as JSON (e.g. `[{"name": ..., "params": ...}]`) instead of BFCL's `[func(arg=value)]`; such a reply ends the turn without running any call: 17 tasks instead of 92 with thinking off, 23 instead of 123 with it on.
- More actor calls per task (11.3 instead of 9.7 with thinking off, 10.7 instead of 10.1 with it on) and more tasks stopped early. With thinking off, 105 tasks instead of 47 exceed the 20-step limit in a turn and 118 instead of 89 overflow the 32k context; with thinking on, 67 instead of 62 and 134 instead of 118.
