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

## Other checks

- Compute-node egress to the Gemini API: yes.
- Teacher cost, embedding model: not done (Gemini deferred).
