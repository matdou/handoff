# handoff

Experiment harness for teacher-to-student memory handoff (Scaling LLMs, Columbia, Fall 2026). The students (Gemma 4 E4B, Qwen3.5-9B) run with vLLM on Columbia's Insomnia cluster, the teachers through the Gemini API, and memory follows [ReasoningBank](https://github.com/google-research/reasoning-bank). Benchmarks: MATH-500, DDXPlus, BFCL multi-turn, Spider and Mind2Web.

## Getting started

1. **VPN.** Connect to the Columbia VPN: see [docs/VPN.md](docs/VPN.md).
2. **SSH.** Add this to `~/.ssh/config`, then check that `ssh insomnia` logs you in:
   ```
   Host insomnia
       HostName insomnia.rcs.columbia.edu
       User <uni>
   ```
3. **Get the code onto the cluster** (in your home, which is fine for code):
   ```bash
   ssh insomnia
   git clone https://github.com/matdou/handoff.git ~/handoff
   ```
   The repo is private: when git asks for a password, use a GitHub [personal access token](https://github.com/settings/tokens) (or add an SSH key from Insomnia to your GitHub account and clone with `git@github.com:matdou/handoff.git`).
4. **Setup** (~1h the first time): installs uv, the Python environment, both students and the ReasoningBank embedder into your class folder (`/insomnia001/depts/edu/COMSE6998_008_2026_3/<uni>`, ~45GB). Your home has a ~50GB quota, so nothing big goes there. Run it again after pulling a change to `pyproject.toml`.
   ```bash
   cd ~/handoff && source infra/env.sh
   sbatch infra/slurm/setup.sbatch
   ```
   To download only some models, name them: `sbatch infra/slurm/setup.sbatch student_gemma` gets Gemma and the embedder.
5. **Run the no-memory baseline**, e.g. Gemma on MATH-500:
   ```bash
   source infra/env.sh
   sbatch -t 1:00:00 --exclude=ins082,ins091 infra/slurm/serve_and_run.sbatch student_gemma \
     uv run --no-sync python -m handoff.run --condition no_memory_student --student student_gemma --benchmark math500
   ```
   Check on it with `squeue -u $USER`. Results land in `$HANDOFF_RESULTS/<run>/items.jsonl` (one row per task). If a job stops, submitting the same command again resumes it.

Jobs run entirely on the cluster, so you can close your laptop once they're submitted.

## ReasoningBank

`full_stream_student` runs ReasoningBank with the student in every role. For each task, it retrieves the memory items learned from the most similar earlier task, answers, judges its own answer (without the gold answer), and extracts new memory items from it. It runs on all four benchmarks; on BFCL, the judge and extractor read the conversation instead of a single answer. If your environment was set up before ReasoningBank was added, rerun the setup job first: it installs sentence-transformers and downloads the embedder. Then, e.g. on DDXPlus:
```bash
sbatch -t 2:00:00 --exclude=ins082,ins091 infra/slurm/serve_and_run.sbatch student_gemma \
  uv run --no-sync python -m handoff.run --condition full_stream_student --student student_gemma --benchmark ddxplus
```
- `half_stream_student` learns on the first half of the stream only (`handoff_at: 0.5`), then answers the second half with the frozen memory.
- Every run ends by printing accuracy on all tasks, the first half and the second half of the stream.
- `--student student_gemma_think` runs every role with thinking on. It's much slower: with `full_stream_student`, a DDXPlus stream needs about 2 h once vLLM is up, so use `-t 3:30:00`, and a BFCL stream about 4 h, so use `-t 5:30:00`. Run times for `half_stream_student` on all four benchmarks are in [docs/STUDENT_REASONING_BANK_BASELINE.md](docs/STUDENT_REASONING_BANK_BASELINE.md).
- Try it first with `--limit 32` (and `-t 1:30:00`: vLLM alone can take 30–40+ min to start on a node with cold caches or when many jobs start at once). A limited run writes to its own `..._limit32` directory.
- Settings are in `configs/memory/reasoningbank.yaml`. Tasks run in batches of `batch_size`, and a batch only sees memories from earlier batches (`batch_size: 1` is ReasoningBank's strictly sequential loop).
- Each row adds `memory_from` (the stream positions whose items were in the prompt), `judge` (the verdict and raw output) and `extractor` (the memory items the task added). The memory bank is the `extractor.items` of all rows.
- A results directory holds a single setup. If you edit the condition, a role's model or `reasoningbank.yaml` and rerun the same command, it stops instead of mixing the two runs. Delete the directory to start over. Each row also records the git commit of the code that produced it.
- Everything fits Gemma's 32k context: the judge and extractor's `max_tokens` (16k, thinking included) leaves room for their prompts, which keep at most the last 12k characters of the answer (15k with the judge's reasoning, for the extractor). Memory items are capped at 3 per task and 1,000 characters each, so even `student_gemma_think`'s prompt (about 2k tokens at most, within the 2,768 that its 30k-token answers leave) has room for them. A BFCL conversation can still outgrow the context; that task then fails, as it does without memory.

## Mind2Web

Three benchmarks, one per Mind2Web test split, as in ReasoningBank: `mind2web_task` (cross-task, 252 tasks), `mind2web_website` (cross-website, 177) and `mind2web_domain` (cross-domain, 912). Every condition, model and seed works with them as with the other benchmarks, e.g. `--benchmark mind2web_website`.
- Each task is a web task with a recorded human demonstration. Each step shows the page from the demonstration, pruned to the 5 elements ranked highest by MindAct's candidate ranker (`top_k` in `configs/benchmarks/mind2web_*.yaml`), along with the task and the demonstration's last 5 actions. The model answers `CLICK [id]`, `TYPE [id] [value]` or `SELECT [id] [value]`, one call per step, like BFCL's multi-turn loop. This follows AWM's setup, which ReasoningBank compares against.
- A task is `correct` only if every step is right (Mind2Web's success rate, SR), so accuracies are low: ReasoningBank reports 2–5% with Gemini 2.5. Each row's `extracted_answer` holds every step's parsed action and MindAct's step metrics. The run prints their macro averages after the `done:` line: element accuracy, action F1, step success rate (SSR) and SR. A step whose target isn't among the 5 candidates (about half of them) always fails, as in MindAct. It is still asked, so the judge and extractor can't tell which steps those are.
- Data: the official test set and the ranker's scores, from `osunlp/Mind2Web` on HF (~800 MB). The first load preprocesses a split into a small cache next to the download, which takes a few minutes and up to ~5 GB of memory. Build the caches once in a job before submitting runs: `source infra/env.sh && sbatch -t 0:30:00 -c 2 --mem=16G --wrap "uv run --no-sync python -m handoff.bench.mind2web"`. It needs `lxml`, so rerun the setup job first if your environment predates Mind2Web.
- The test set must not be redistributed online (Mind2Web's terms), so keep the cache in your class folder.
- If you run from a teammate's models (see [docs/SHARING_MODELS.md](docs/SHARING_MODELS.md)), their HF cache is read-only: set `HANDOFF_MIND2WEB_CACHE` to a folder in your home, and the data is downloaded there and read from there.

## Models and roles

- `configs/models/`: one file per model. `backend: vllm` (the default) is served in the job by `serve_and_run.sbatch`; `backend: gemini` calls the Gemini API with `$GEMINI_API_KEY`, and `backend: vertex` calls Gemini on Agent Platform (Vertex AI) with your Google Cloud credentials instead of a key (see [docs/GEMINI.md](docs/GEMINI.md)). A new model is a new file.
- `configs/conditions/`: which role (`student` or `teacher`) acts, judges and extracts in each phase. Phase 2 starts at `handoff_at`, a fraction of the stream (0.5 in every two-phase condition, so phase 2 is the second half that every run reports). `--student` and `--teacher` pick each role's model, so any ReasoningBank component (actor, judge, extractor) can run on any model, served by vLLM or behind an API; a run uses at most these two. The retrieval embedder is set in `configs/memory/reasoningbank.yaml` and runs inside the run process with sentence-transformers, which only the cluster setup installs: run memory conditions there (with `run_api.sbatch` if every role is an API model).
- `teacher_proxy` is a free stand-in teacher (Gemma 4 31B, 4-bit, 23 GB) served by vLLM, until the Gemini key is set up. Download it with `sbatch infra/slurm/setup.sbatch teacher_proxy`.
- A run whose roles use two vLLM models needs a server for each: list them comma-separated and ask for one GPU per model. E.g. the student answers and the stand-in teacher judges and extracts, here on the first 32 tasks (a full stream takes much longer: the 31B teacher judges and extracts the whole first half):
  ```bash
  sbatch -t 2:00:00 --gres=gpu:A6000:2 --exclude=ins082,ins091 infra/slurm/serve_and_run.sbatch student_gemma,teacher_proxy \
    uv run --no-sync python -m handoff.run --condition q3b_reverse_shadow --student student_gemma --teacher teacher_proxy --benchmark ddxplus --limit 32
  ```
  Configs of the same weights (e.g. `student_gemma` and `student_gemma_think`) share one server, so `--teacher student_gemma` dry-runs a handoff condition on one GPU.
- `q3a_shadow` is shadow mode: in phase 1 the teacher and the student both attempt each task with the same memory items, the teacher judges both answers, and the student writes the memory items by contrasting them. A row's fields are the teacher's, so `correct` counts the teacher's answer; the student's attempt and the verdict on it are in the row's `shadow`. The run needs both servers, like any two-model run, and prints the shadow's accuracy after the `done:` line.

## Code map

- `src/handoff/llm.py`: model clients. `make_llm` turns a model config into a client for its backend; `Embedder` loads the retrieval embedder.
- `src/handoff/reasoningbank.py`: the actor, judge and extractor, with ReasoningBank's prompts.
- `src/handoff/memory.py`: the memory bank and its retrieval.
- `src/handoff/run.py`: runs a condition over a benchmark stream.
- `src/handoff/bench/`: loaders, prompts and graders for MATH-500, DDXPlus, BFCL multi-turn, Spider and Mind2Web. BFCL and Mind2Web run their own loop (`solve`); `dom.py` is Mind2Web's page pruning.
- `src/handoff/analysis.py`: summary table and plots. `src/handoff/regrade.py`: re-scores finished runs.

## More

- [docs/INSOMNIA.md](docs/INSOMNIA.md): cluster rules and gotchas (account, GPUs, storage, bad nodes).
- [docs/GEMINI.md](docs/GEMINI.md): Gemini API key or Agent Platform setup, and running the teacher models.
- [docs/WEEK1.md](docs/WEEK1.md): no-memory baselines.
- [docs/TEACHER_BASELINES.md](docs/TEACHER_BASELINES.md): Gemini 3.6 Flash vs 3.8 Flash, no memory, 10 problems.
- [docs/WEEK2.md](docs/WEEK2.md): ReasoningBank on the student vs no memory (MATH-500, DDXPlus).
- [docs/STUDENT_REASONING_BANK_BASELINE.md](docs/STUDENT_REASONING_BANK_BASELINE.md): ReasoningBank on Gemma vs no memory on all four benchmarks (reruns WEEK2 and adds BFCL and Spider).
- [docs/STUDENT_BASELINE.md](docs/STUDENT_BASELINE.md): Gemma without memory on all four benchmarks, with first- and second-half accuracy.
- [docs/Q1_FULL_RUNS.md](docs/Q1_FULL_RUNS.md): Q1, the student answers with the stand-in teacher's frozen memory (DDXPlus, BFCL, 3 seeds).
- [docs/Q2_FULL_RUNS.md](docs/Q2_FULL_RUNS.md): Q2, the student keeps adding to the teacher's memory (DDXPlus, BFCL, 3 seeds).
- [docs/Q3_A_FULL_RUNS.md](docs/Q3_A_FULL_RUNS.md): Q3a, shadow mode: the student builds memory by contrasting its answers with the teacher's (DDXPlus, BFCL, 3 seeds).
- [docs/SHARING_MODELS.md](docs/SHARING_MODELS.md): run from a teammate's downloaded models when the class volume is full.
- Summary table and plots from runs: `uv run python -m handoff.analysis <results_dir> --out plots` (copy `$HANDOFF_RESULTS` locally first).
- Tests (no GPU needed): `uv run pytest`.
