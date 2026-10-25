# Week 1 checks

All runs: no memory, one A6000, 16 tasks in flight, model-card sampling. Times are one full pass, including ~8 min of vLLM startup.

## Student baselines, default thinking (3 seeds, mean ± std)

| Student | MATH-500 | DDXPlus |
|---|---|---|
| Gemma 4 E4B (thinking off) | 91.7 ± 0.3%, ~15 min | 55.8 ± 0.3%, ~5 min |
| Qwen3.5-9B (thinking on) | 95.8 ± 0.0%, ~2h55 | 75.4 ± 0.5%, ~3h40 |

## Thinking on vs off (seed 0)

| Student | Thinking | MATH-500 | DDXPlus | Out tokens/task (MATH / DDX) | Time (MATH / DDX) |
|---|---|---|---|---|---|
| Gemma 4 E4B | off | 91.8% | 56.0% | 1.2k / 5 | 15 min / 17 min |
| Gemma 4 E4B | on | 95.0% | 65.4% | 2.1k / 0.9k | 26 min / 35 min |
| Qwen3.5-9B | off | 97.8% | 62.4% | 1.8k / 6 | 33 min / 5 min |
| Qwen3.5-9B | on | 95.8% | 75.6% | 9.3k / 3.8k | 2h55 / 3h40 |

- Qwen with thinking scores *lower* on MATH-500 than without: ~20/500 answers hit `max_tokens: 30000` while still thinking and count as wrong.
- Thinking helps both students a lot on DDXPlus (+9 and +13 points).
- Invalid DDXPlus answers (not one of the 49 labels) stay under 1% everywhere.
- Gemma ignored a plain "put your answer in \boxed{}" (463/500 unboxed); the explicit last-line instruction in `bench/math500.py` fixed it.

## Spider pilot (first 50 tasks of the seed-0 stream, execution accuracy)

| Student | Thinking | Accuracy | Out tokens/task |
|---|---|---|---|
| Gemma 4 E4B | off | 82% | 64 |
| Gemma 4 E4B | on | 82% | 421 |
| Qwen3.5-9B | off | 64% | 46 |
| Qwen3.5-9B | on | 80% | 2.0k |

- Less headroom than BFCL or DDXPlus. Many "wrong" answers are near-misses that standard execution accuracy counts as wrong (e.g. missing `DISTINCT`, an extra column).
- Spider (2018) is now fairly easy for small models; BIRD (also in StreamBench, 1,534 test tasks) is the harder text-to-SQL option.

## BFCL multi-turn, full 800 tasks (seed 0, thinking on)

| Student | Overall | base | miss_func | miss_param | long_context | Time |
|---|---|---|---|---|---|---|
| Gemma 4 E4B | **42.5%** | 55.5% | 41.0% | 41.0% | 32.5% | 59 min |
| Qwen3.5-9B | 32.0% | 43.0% | 33.5% | 28.0% | 23.5% | 1h35 |

- ~4% of tasks (36 Gemma, 32 Qwen) outgrow the 32k context and count as failures, mostly long_context.
- Qwen's most common failure is a turn with no valid calls (298 tasks vs 154 for Gemma).

## BFCL multi-turn pilot (first 50 tasks of the seed-0 stream, all 4 categories mixed)

| Student | Thinking | Accuracy | Model calls/task | Input / output tokens per task | Time (50 tasks) |
|---|---|---|---|---|---|
| Gemma 4 E4B | off | 24% | 8.9 | 54k / 0.5k | 3 min |
| Gemma 4 E4B | on | **46%** | 9.0 | 54k / 2.5k | 9 min |
| Qwen3.5-9B | off | 18% | 9.9 | 62k / 0.5k | 4 min |
| Qwen3.5-9B | on | 36% | 9.3 | 58k / 2.7k | 10 min |

- Lots of headroom for every student. Thinking roughly doubles accuracy.
- Frequent failure: the model writes calls as JSON (`[{"tool_name": ...}]`) instead of the requested `[func(arg=value)]`, which BFCL rejects. A memory note could plausibly fix this.
- 1–3 tasks per run outgrow the 32k context (long-context category) and count as failures.
- Input tokens dominate (the function docs and growing conversation are re-sent at every step): ~55k per task, so ~45M per 800-task teacher pass, roughly $35–45 with `gemini-3.8-flash` before caching discounts.

## Other checks

- Compute-node egress to the Gemini API: yes.
- Teacher cost, embedding model: not done (Gemini deferred).
