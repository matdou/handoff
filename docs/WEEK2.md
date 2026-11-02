# Week 2: ReasoningBank on the student

Gemma 4 E4B in every role (actor, judge and extractor; thinking on or off applies to all of them). ReasoningBank is `half_stream_student`: it learns on the first half of the stream, then answers the second half with its memory frozen. The baseline is `no_memory_student`. 3 seeds, one A6000, 16 tasks in flight.

ReasoningBank only helps on DDXPlus with thinking off (+7.7 points on the frozen second half, paired by seed); with thinking on, or on MATH-500, it doesn't beat no memory. The self-judge approves 97–99% of answers, wrong ones included.

## Accuracy (%, mean ± sample std over 3 seeds)

| Benchmark | Thinking | Method | All | First half | Second half |
|---|---|---|---|---|---|
| MATH-500 | off | No memory | 92.0 ± 0.8 | 92.8 ± 1.2 | 91.2 ± 2.4 |
| MATH-500 | off | ReasoningBank | 91.3 ± 0.4 | 91.5 ± 0.5 | 91.2 ± 1.1 |
| MATH-500 | on | No memory | 93.9 ± 1.5 | 94.0 ± 0.7 | 93.9 ± 2.3 |
| MATH-500 | on | ReasoningBank | 92.9 ± 0.8 | 93.1 ± 2.7 | 92.8 ± 1.1 |
| DDXPlus | off | No memory | 55.8 ± 0.4 | 55.4 ± 0.8 | 56.1 ± 1.6 |
| DDXPlus | off | ReasoningBank | 63.1 ± 2.7 | 62.4 ± 3.9 | 63.8 ± 1.5 |
| DDXPlus | on | No memory | 65.2 ± 0.9 | 65.4 ± 0.7 | 65.1 ± 1.8 |
| DDXPlus | on | ReasoningBank | 65.3 ± 1.7 | 64.3 ± 3.3 | 66.2 ± 1.0 |

## Self-judge verdicts (first half, 3 seeds pooled)

| Benchmark | Thinking | Judged success | Wrong answers judged failure | Right answers judged failure |
|---|---|---|---|---|
| MATH-500 | off | 98.9% | 7 / 64 | 1 / 686 |
| MATH-500 | on | 97.6% | 18 / 52 | 0 / 698 |
| DDXPlus | off | 99.0% | 21 / 996 | 6 / 1,650 |
| DDXPlus | on | 97.2% | 66 / 944 | 9 / 1,702 |

## Run time (minutes from a run's start to its last row, plus vLLM startup)

| Benchmark | Thinking | No memory | ReasoningBank |
|---|---|---|---|
| MATH-500 | off | 12–13 | 34–37 |
| MATH-500 | on | 25–28 | 63–74 |
| DDXPlus | off | 2–4 | 20–24 |
| DDXPlus | on | 32–34 | 83–87 |
