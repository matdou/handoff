# Teacher baselines: Gemini 3.6 Flash vs 3.8 Flash (no memory, 10 problems)

Condition `no_memory_teacher`, seed 0, first 10 problems of each stream (`--limit 10`), `--concurrency 1`, `max_tokens: 30000`. Both models answered the same 10 problems per dataset.

## Accuracy

| Model | MATH-500 | DDXPlus |
|---|---|---|
| Gemini 3.6 Flash (`teacher_flash_36`) | 10/10 (100%) | 9/10 (90%) |
| Gemini 3.8 Flash (`teacher_flash_38`) | 10/10 (100%) | 8/10 (80%) |

## DDXPlus misses (same 10 patients)

| idx | Task | Gold | 3.6 Flash | 3.8 Flash |
|---|---|---|---|---|
| 1 | ddxplus-1244 | Pneumonia | Pneumonia ✓ | Ebola ✗ |
| 4 | ddxplus-1418 | Sarcoidosis | Anaphylaxis ✗ | SLE ✗ |

All other problems are correct for both models.

## Input tokens per problem

| Run | Mean | Median | Max |
|---|---|---|---|
| Gemini 3.6 Flash - MATH-500 | 87 | 57 | 213 |
| Gemini 3.6 Flash - DDXPlus | 485 | 468 | 721 |
| Gemini 3.8 Flash - MATH-500 | 87 | 57 | 213 |
| Gemini 3.8 Flash - DDXPlus | 485 | 468 | 721 |

## Output tokens per problem (thinking included)

| Run | Mean | Median | Max |
|---|---|---|---|
| Gemini 3.6 Flash - MATH-500 | 1,037 | 744 | 2,851 |
| Gemini 3.6 Flash - DDXPlus | 708 | 444 | 1,607 |
| Gemini 3.8 Flash - MATH-500 | 677 | 472 | 1,956 |
| Gemini 3.8 Flash - DDXPlus | 656 | 307 | 2,223 |

## Thinking tokens per problem

| Run | Mean | Median | Max |
|---|---|---|---|
| Gemini 3.6 Flash - MATH-500 | 738 | 516 | 2,189 |
| Gemini 3.6 Flash - DDXPlus | 705 | 440 | 1,604 |
| Gemini 3.8 Flash - MATH-500 | 426 | 282 | 1,404 |
| Gemini 3.8 Flash - DDXPlus | 652 | 302 | 2,221 |

## Token totals

| Run | Input total | Output total (incl. thinking) |
|---|---|---|
| Gemini 3.6 Flash - MATH-500 | 869 | 10,370 |
| Gemini 3.6 Flash - DDXPlus | 4,849 | 7,083 |
| Gemini 3.8 Flash - MATH-500 | 869 | 6,769 |
| Gemini 3.8 Flash - DDXPlus | 4,849 | 6,556 |
| **All 4 runs** | **11,436** | **30,778** |

Cost = input total × input price + output total × output price (price is USD per 1M tokens)

## Latency per problem (seconds)

| Run | Mean | Median | Min | Max | Wall time (10 problems) |
|---|---|---|---|---|---|
| Gemini 3.6 Flash - MATH-500 | 9.4 | 4.1 | 3.2 | 28.3 | 1.6 min |
| Gemini 3.6 Flash - DDXPlus | 11.3 | 6.6 | 3.6 | 43.6 | 1.9 min |
| Gemini 3.8 Flash - MATH-500 | 207.3 | 207.8 | 119.5 | 341.6 | 34.6 min |
| Gemini 3.8 Flash - DDXPlus | 17.5 | 17.7 | 4.7 | 34.7 | 2.9 min |
