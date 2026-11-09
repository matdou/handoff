# Plan (Nov 7, 2026)

What's left to answer the proposal's questions, in what order, and what it costs. Results so far: the `*_FULL_RUNS.md` docs. Raw rows: each person's class folder (Mathis: `mgd2163/results_nov`, Rohith: `rk3443/results`).

## Scope (from the proposal)

- Teacher: Gemini 3.8 Flash (Vertex). `teacher_proxy` (Gemma 4 31B, free) is the stand-in to debug and to run every question first.
- Student: Gemma 4 E4B, thinking on (`student_gemma_think`). Qwen is dropped: no time for a second student.
- Benchmarks: DDXPlus (main) and BFCL. MATH-500 and Spider are dropped (ceiling, no teacher gap).
- Questions, all scored on the second half of the stream:
  - Q1: the teacher's memory, frozen.
  - Q2: the teacher's memory, and the student keeps learning.
  - Q3a (shadow): both answer; the teacher judges; the student writes memory by contrasting the two answers.
  - Q3b (reverse shadow): the student answers; the teacher judges and writes memory.
- Baselines: teacher and student, no memory and full-stream ReasoningBank.
- Metrics: accuracy before and after the handoff, accuracy over the stream, tokens and cost.

## Where we are

Seeds per cell, DDXPlus / BFCL: done, then (q) queued; — none yet.

| | 31B teacher | Gemini teacher |
|---|---|---|
| Student, no memory (no teacher) | 0,1,2 / 0,1,2 | |
| Student, full stream (no teacher) | q 0,1,2 / q 0,1,2 | |
| Teacher, no memory | 0,1, q 2 / 0, q 1,2 | — / — |
| Teacher, full stream | 0, q 1,2 / 0 | 0 / — |
| Q1 | 0,1,2 / 0,1,2 | 0 / — |
| Q2 | 0,1,2 / 0,1,2 | 0 / — |
| Q3b | 0,1,2 / 0,1,2 | — / — |
| Q3a | needs code | needs code |

## Order of work

1. **Q3a code** (Mathis). Two actors per first-half task, a contrastive extractor prompt, tests on fake models. Decide first: do both actors retrieve memory (suggested yes), what is written when both are right (suggested: still a contrastive item), whose first-half accuracy is reported (suggested: both, teacher's as the headline). Check with Macardle that no one else is writing it.
2. **Handoff sweep** (Mathis). A `--handoff-at` option; Q1 at 10%, 25% and 50%, all scored on the last 50%. It reuses the full-stream teacher rows, so it costs student GPU time only. Gives the cost curve: teacher tasks (or dollars) against student accuracy.
3. **Gemini on DDXPlus, 3 seeds** (Rohith, Gemini owner). Full-stream teacher on seeds 1 and 2, then Q1 and Q2 from its first-half rows (as for seed 0), then Q3b and Q3a.
4. **Gemini on BFCL, seed 0**, only if DDXPlus holds up and credits allow.
5. **Plots and tables** (Mathis), from `handoff.analysis` over everyone's results folders.
6. **Writing** (Macardle).

## Compute

- Free GPUs (`short`, A6000) are the bottleneck. Keep the queue full: whenever it runs low, submit the next free runs (31B seeds, the sweep, Q3a on the 31B).
- Reuse rows instead of rerunning: Q1, Q2 and the sweep start from a full-stream teacher run's first-half rows (copy them into the new run folder without `run.json`).
- Each person's `HANDOFF_RESULTS` should be readable by `somedu`, so the analysis can read every run.

## Gemini budget

Estimates from token counts at $0.75 / $3.75 per 1M tokens (in / out), price until Dec 31. Spent so far: about $10.

| Run (rough) | DDXPlus, per seed | BFCL, per seed |
|---|---|---|
| Full-stream teacher (gives Q1, Q2 and the sweep for free) | ~$10 | ~$59 |
| Q3b (teacher judges and writes, first half) | ~$5 | ~$10 |
| Q3a (teacher answers and judges, first half) | ~$7 | ~$35 |
| No-memory teacher | ~$5 | ~$40 |

All of DDXPlus on 3 seeds is about $80. BFCL on seed 0 adds about $140. Decide once the remaining credits are known.

## Dates

- **Nov 9**: midpoint check-in (check-in page).
- **Nov 23**: first Q2 and Q3 results. Needs Q3a code by about Nov 15 and Gemini DDXPlus seeds by Nov 20.
- **Dec 7**: everything complete: all cells above on DDXPlus with 3 seeds, BFCL as far as credits go, sweep plot, report.

## Risks

- The free queue slows down near deadlines, when other groups submit too. Submit early, keep jobs under 12h, and chain BFCL parts with `--dependency=afterany`.
- Gemini sign-in on the cluster expires: failed tasks are now retried on resume, so resubmit.
- Single-seed results move by up to 3 points at the same seed: no claim from one seed.
