# Week 1 checks

## No-memory student baselines (seed 0, Oct 15 2026)

One A6000 per run, 16 tasks in flight, model-card sampling (temperature 1.0). Wall-clock includes ~8 min of vLLM startup.

| Student | MATH-500 | DDXPlus |
|---|---|---|
| Gemma 4 E4B (thinking off, default) | 91.8%, 15 min, ~1.2k out tokens/task | 56.0%, 17 min, ~5 out tokens/task |
| Qwen3.5-9B (thinking on, default) | 95.8%, 3h00, ~9.3k out tokens/task | 75.6%, 3h40, ~3.8k out tokens/task |

- Qwen MATH-500: 20/500 answers still cut at `max_tokens: 30000` (counted wrong).
- Invalid DDXPlus answers (not one of the 49 labels): Gemma 2, Qwen 3.
- Gemma ignored a plain "put your answer in \boxed{}" (463/500 unboxed); the explicit last-line instruction in `bench/math500.py` fixed it.
- Thinking differs between the two students (each model's default). Decide before the real experiments.

## Other checks

- Compute-node egress to the Gemini API: yes.
- Teacher cost, embedding model: not done (Gemini deferred).
