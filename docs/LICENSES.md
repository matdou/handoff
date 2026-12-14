# Licenses

The code in this repository is under the [Apache License 2.0](../LICENSE). It downloads the datasets and checkpoints below from their publishers and redistributes none of them. Licenses checked on 2026-12-14, for the checkpoints at the revisions pinned in `configs/models/`.

## Datasets

| Dataset | Loaded from | License |
|---|---|---|
| [DDXPlus](https://github.com/mila-iqia/ddxplus) (Fansi Tchango et al., NeurIPS 2022) | [`appier-ai-research/StreamBench`](https://huggingface.co/datasets/appier-ai-research/StreamBench), subset `ddxplus` (Wu et al., 2024) | CC BY (version not stated), from the authors' repository. StreamBench's dataset card states no license for its version; [its code](https://github.com/stream-bench/stream-bench) is Apache-2.0. |
| [BFCL v4 multi-turn](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard) (Berkeley Function-Calling Leaderboard) | The pip package `bfcl-eval==2026.3.23`, which also has the simulated APIs and the checker | Apache-2.0 |

DDXPlus patients are synthetic: the dataset has no real patient records.

## Checkpoints

| Role | Checkpoint | License |
|---|---|---|
| Student | [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) | [Apache-2.0](https://ai.google.dev/gemma/docs/gemma_4_license) |
| Teacher | [`google/gemma-4-31B-it-qat-w4a16-ct`](https://huggingface.co/google/gemma-4-31B-it-qat-w4a16-ct) | [Apache-2.0](https://ai.google.dev/gemma/docs/gemma_4_license) |
| Embedder | [`Qwen/Qwen3-Embedding-0.6B`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | Apache-2.0 |
| Reranker | [`Qwen/Qwen3-Reranker-0.6B`](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | Apache-2.0 |

We trained no model, so there are no weights of ours to release. The optional Gemini teacher ([GEMINI.md](GEMINI.md)), which the paper's runs don't use, is a hosted API under Google Cloud's terms, not a checkpoint.

## Adapted code

The judge and extractor prompts in `src/handoff/reasoningbank.py`, and the memory introduction in `src/handoff/bench/base.py`, are adapted from [ReasoningBank](https://github.com/google-research/reasoning-bank) (Google Research, Apache-2.0). We changed them from web-agent trajectories to these benchmarks' answers.

## What this repository contains

- `streams/`: the order of the tasks, as task ids only, without their text or gold answers.
- `docs/`: our results and, in [PAPER_APPENDIX.md](PAPER_APPENDIX.md), the diagnoses of two DDXPlus tasks and the titles of notes the student wrote.
- Not included: dataset files, model weights, and the runs' rows (`results/`, ignored by git), which hold model answers and text derived from the tasks.
