# handoff

Experiment harness for teacher-to-student memory handoff (Scaling LLMs, Columbia, Fall 2026). The student (Gemma 4 E4B) runs with vLLM on Columbia's Insomnia cluster, and its memory follows [ReasoningBank](https://github.com/google-research/reasoning-bank).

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
4. **Setup** (~1h the first time): installs uv, the Python environment, the Gemma student and the ReasoningBank embedder into your class folder (`/insomnia001/depts/edu/COMSE6998_008_2026_3/<uni>`). Your home has a ~50GB quota, so nothing big goes there. Run it again after pulling a change to `pyproject.toml`.
   ```bash
   cd ~/handoff && source infra/env.sh
   sbatch infra/slurm/setup.sbatch
   ```
5. **Run the no-memory baseline**, e.g. Gemma on MATH-500:
   ```bash
   source infra/env.sh
   sbatch -t 1:00:00 --exclude=ins082,ins091 infra/slurm/serve_and_run.sbatch student_gemma \
     uv run --no-sync python -m handoff.run --condition no_memory_student --model student_gemma --benchmark math500
   ```
   Check on it with `squeue -u $USER`. Results land in `$HANDOFF_RESULTS/<run>/items.jsonl` (one row per task). If a job stops, submitting the same command again resumes it.

Jobs run entirely on the cluster, so you can close your laptop once they're submitted.

## ReasoningBank

`full_stream_student` runs ReasoningBank with the student in every role. For each task, it retrieves the memory items learned from the most similar earlier task, answers, judges its own answer (without the gold answer), and extracts new memory items from it. If your environment was set up before ReasoningBank was added, rerun the setup job first: it installs sentence-transformers and downloads the embedder. Then, on MATH-500 or DDXPlus:
```bash
sbatch -t 2:00:00 --exclude=ins082,ins091 infra/slurm/serve_and_run.sbatch student_gemma \
  uv run --no-sync python -m handoff.run --condition full_stream_student --model student_gemma --benchmark ddxplus
```
- `half_stream_student` learns on the first half of the stream only (`handoff_at: 0.5`), then answers the second half with the frozen memory.
- Every run ends by printing accuracy on all tasks, the first half and the second half of the stream.
- `--model student_gemma_think` runs every role with thinking on. It's much slower: a full DDXPlus stream needs about 2 h once vLLM is up, so use `-t 3:30:00` (run times are in [docs/WEEK2.md](docs/WEEK2.md)).
- Try it first with `--limit 32` (and `-t 1:30:00`: vLLM alone can take 30–40+ min to start on a node with cold caches or when many jobs start at once). A limited run writes to its own `..._limit32` directory.
- Settings are in `configs/memory/reasoningbank.yaml`. Tasks run in batches of `batch_size`, and a batch only sees memories from earlier batches (`batch_size: 1` is ReasoningBank's strictly sequential loop).
- Each row adds `memory_from` (the stream positions whose items were in the prompt), `judge` (the verdict and raw output) and `extractor` (the memory items the task added). The memory bank is the `extractor.items` of all rows.
- A results directory holds a single setup. If you edit a config and rerun the same command, it stops instead of mixing the two runs. Delete the directory to start over. Each row also records the git commit that produced it.
- Everything fits Gemma's 32k context: the judge and extractor's `max_tokens` (16k, thinking included) leaves room for their prompts, which keep at most the last 12k characters of the answer (15k with the judge's reasoning, for the extractor). Memory items are capped at 3 per task and 1,000 characters each, so even `student_gemma_think`'s prompt (about 2k tokens at most, within the 2,768 that its 30k-token answers leave) has room for them.

## Code map

- `configs/conditions/`: who acts, judges and extracts in each phase, by role (`student` or `teacher`). `--model` and `--teacher` choose a `configs/models/` config for each role, so any component can run on any model. `--teacher teacher_flash_38` uses Gemini (see [docs/GEMINI.md](docs/GEMINI.md)); `--teacher student_gemma` (any config of the served weights) dry-runs the handoff conditions for free. The run id names the models used. Phases with two actors (`q3a_shadow`) aren't supported yet.
- `src/handoff/llm.py`: model clients. `make_llm` and `make_embedder` turn a config into a client; an API backend (e.g. Gemini, with its key in an env var) plugs in there.
- `src/handoff/reasoningbank.py`: the actor, judge and extractor, with ReasoningBank's prompts.
- `src/handoff/memory.py`: the memory bank and its retrieval.
- `src/handoff/run.py`: runs a condition over a benchmark stream.
- `src/handoff/bench/`: MATH-500 and DDXPlus loaders, prompts and graders.

## More

- [docs/INSOMNIA.md](docs/INSOMNIA.md): cluster rules and gotchas (account, GPUs, storage, bad nodes).
- [docs/GEMINI.md](docs/GEMINI.md): Gemini API key setup and running the teacher models.
- [docs/WEEK1.md](docs/WEEK1.md): no-memory baselines.
- [docs/WEEK2.md](docs/WEEK2.md): ReasoningBank on the student vs no memory.
- Summary table and plots from runs: `uv run python -m handoff.analysis <results_dir> --out plots` (copy `$HANDOFF_RESULTS` locally first).
- Tests (no GPU needed): `uv run pytest`.
