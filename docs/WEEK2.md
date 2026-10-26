# Week 2: ReasoningBank on the student

ReasoningBank with Gemma 4 E4B in every role (actor, judge and extractor), against the no-memory baseline. The ReasoningBank runs are `half_stream_student`: they learn on the first half of the stream, then answer the second half with the memory frozen (no more judging or extraction), the way a student would use a memory handed to it.

All runs: one A6000, 16 tasks in flight, model-card sampling, 3 seeds (each seed is its own stream order and sampling seed). Thinking on or off applies to all three roles. Memory (`configs/memory/reasoningbank.yaml`): Qwen3-Embedding-0.6B retrieves the most similar earlier task (`top_k: 1`), whose memory items (up to 3) go in the prompt. The learning half runs in batches of 16 (`batch_size: 16`) that only see memories from earlier batches, so the first 16 tasks get none; ReasoningBank itself updates after every task.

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

## ReasoningBank minus no memory (points, paired by seed)

Each seed shuffles the stream, so pairing a ReasoningBank run with the no-memory run of the same seed compares the same tasks.

| Benchmark | Thinking | All | First half | Second half (frozen) | Second half, seeds 0 / 1 / 2 | Only ReasoningBank / only baseline right |
|---|---|---|---|---|---|---|
| MATH-500 | off | −0.7 ± 1.1 | −1.3 ± 1.6 | +0.0 ± 3.3 | −3.6 / +2.8 / +0.8 | 28 / 28 |
| MATH-500 | on | −1.0 ± 2.3 | −0.9 ± 3.4 | −1.1 ± 1.2 | −2.4 / +0.0 / −0.8 | 20 / 28 |
| DDXPlus | off | +7.3 ± 2.9 | +6.9 ± 3.9 | +7.7 ± 2.3 | +6.2 / +6.6 / +10.4 | 359 / 154 |
| DDXPlus | on | +0.0 ± 2.6 | −1.1 ± 3.1 | +1.1 ± 2.3 | +3.7 / +0.3 / −0.7 | 238 / 208 |

Last column: second-half tasks that only one of the two runs got right, summed over the 3 seeds. Resampling alone flips some: two no-memory runs with different seeds split 24 / 28 on MATH-500 without thinking, 25 / 26 with it, 69 / 65 on DDXPlus without thinking and 176 / 174 with it.

- Memory helps only DDXPlus with thinking off: +7.7 points on the frozen second half, positive on every seed and far above resampling noise.
- Thinking alone does better (65.2% with no memory, vs 63.1% for ReasoningBank without thinking), and memory adds no clear gain on top of it (+1.1 ± 2.3 on the second half).
- MATH-500 gains nothing, with thinking off or on.

## The self-judge

The judge sees the task and the final answer only: not the gold answer (as in ReasoningBank), and not the thinking, so on DDXPlus it sees just a diagnosis. Its verdicts on the first half, 3 seeds pooled (750 answers on MATH-500, 2,646 on DDXPlus):

| Benchmark | Thinking | Judged success | Wrong answers judged failure | Right answers judged failure |
|---|---|---|---|---|
| MATH-500 | off | 98.9% | 7 / 64 | 1 / 686 |
| MATH-500 | on | 97.6% | 18 / 52 | 0 / 698 |
| DDXPlus | off | 99.0% | 21 / 996 | 6 / 1,650 |
| DDXPlus | on | 97.2% | 66 / 944 | 9 / 1,702 |

- The judge approves almost everything, so most wrong answers (65% on MATH-500 with thinking, 89–98% elsewhere) still become "success" memories. A stronger judge, such as the teacher, could catch more of them.

## Why DDXPlus gains, and only without thinking

Second-half tasks, 3 seeds pooled. The retrieved task is the first-half task whose memory items are in the prompt, and the stored answer is the model's first-half answer to it.

- On DDXPlus, the retrieved task has the same correct diagnosis as the current one 97% of the time. On MATH-500, it has the same answer 2% of the time.
- With memory, the model gives the stored answer 88% of the time without thinking (69% with no memory) and 89% with thinking (68% with no memory).
- That helps when the stored answer is right and hurts when it is wrong. When it is right (63–65% of tasks), accuracy goes from 78% with no memory to 93% with memory without thinking, and from 86% to 95% with thinking. When it is wrong, accuracy drops from 18% to 14% without thinking, and from 26% to 13% with thinking. Without thinking, the gain outweighs the loss (+7.7 points). With thinking, the no-memory baseline is higher on both, so there is less to gain and more to lose (+1.1).

## Cost

Minutes from a run's start to its last row (the two runs resumed after a timeout are left out). vLLM startup comes on top: ~6 min on a warm node, 30–40+ min on a node with cold caches or when many jobs start at once. Week 1's times included it.

| Benchmark | Thinking | No memory | ReasoningBank |
|---|---|---|---|
| MATH-500 | off | 12–13 | 34–37 |
| MATH-500 | on | 25–28 | 63–74 |
| DDXPlus | off | 2–4 | 20–24 |
| DDXPlus | on | 32–34 | 83–87 |

- The extra time is the learning half. Each task there also gets a judge and an extractor call, each averaging 290–470 output tokens with thinking off (a DDXPlus answer is ~5) and 890–1,120 with thinking on. Each batch of 16 also waits for its slowest task, which halves throughput on MATH-500 (about 20k output tokens/min, vs 42–48k without memory).
- Memory items add about 300 prompt tokens per task.

## Checks

- No-memory accuracy matches week 1 (this week vs week 1): thinking off, MATH-500 92.0 vs 91.7 and DDXPlus 55.8 vs 55.8; thinking on (week 1 ran seed 0 only), 93.9 vs 95.0 and 65.2 vs 65.4.
- In every `half_stream_student` run, no second-half task was judged or extracted, and every retrieved memory came from the first half.
- No answer, judge call or extractor call hit `max_tokens`, and every verdict was readable. 20 of 27,168 answers (0.07%) had no valid final answer (no `\boxed{}`, or not one of the 49 diagnoses).
- All runs are from the code in the commit that adds this file (their rows record `9cf329d…-dirty`, from before it was committed), except no-memory MATH-500 with thinking off, seed 0. That one is from Oct 20 (`5409ec1`), with the same prompts, model config and stream.

## Reproduce

```bash
source infra/env.sh
sbatch -t 3:00:00 --exclude=ins082,ins091 infra/slurm/serve_and_run.sbatch student_gemma_think \
  uv run --no-sync python -m handoff.run --condition half_stream_student --model student_gemma_think --benchmark ddxplus --seed 0
```

This is the longest run, so `-t 3:00:00` fits any single run, vLLM startup included. For the others, change `--condition` to `no_memory_student`, `--model` to `student_gemma` (thinking off), `--benchmark` to `math500` or `--seed` to 1 or 2. Both model configs start the same vLLM server, so the sbatch argument can stay `student_gemma_think`, and one job can run several runs in a row (chain them with `bash -c '...; ...'` and raise `-t`). This week's rows are in `/insomnia001/depts/edu/COMSE6998_008_2026_3/mm5166/results/<condition>_<model>_<benchmark>_seed<N>/`.
