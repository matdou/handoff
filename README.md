# handoff

Code of "MaC&TTD: Memory-Aware Cascading and Test-Time Distillation" (Scaling LLMs, Columbia, Fall 2026). A small model, the student (Gemma 4 E4B), serves a stream of tasks with a memory of notes that follows [ReasoningBank](https://github.com/google-research/reasoning-bank). A large model, the teacher (Gemma 4 31B), is called only on the tasks the memory does not cover, and each of those tasks leaves notes for the student. Both run with vLLM on Columbia's Insomnia cluster. Benchmarks: DDXPlus and BFCL multi-turn, three seeded streams each.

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
4. **Setup** (~1h the first time): installs uv, the Python environment, the student, the teacher, the embedder and the reranker into your class folder (`/insomnia001/depts/edu/COMSE6998_008_2026_3/<uni>`). Your home has a ~50GB quota, so nothing big goes there. Run it again after pulling a change to `pyproject.toml`.
   ```bash
   cd ~/handoff && source infra/env.sh
   sbatch infra/slurm/setup.sbatch
   ```
5. **Try the method** on the first 48 tasks of a stream (two GPUs, one per model; vLLM alone can take 30–40+ min to start on a node with cold caches):
   ```bash
   source infra/env.sh
   sbatch -t 2:00:00 --gres=gpu:A6000:2 --exclude=ins082,ins091 infra/slurm/serve_and_run.sbatch student_gemma_think,teacher_proxy \
     uv run --no-sync python -m handoff.run --condition q3a_on_demand_teacher_no_memory --student student_gemma_think --teacher teacher_proxy --benchmark ddxplus --limit 48
   ```
   Check on it with `squeue -u $USER`. Results land in `$HANDOFF_RESULTS/<run>/items.jsonl` (one row per task; a limited run writes to its own `..._limit48` directory). If a job stops, submitting the same command again resumes it.

Jobs run entirely on the cluster, so you can close your laptop once they're submitted.

## The paper's runs

Every run is one condition on one benchmark (`ddxplus`, `bfcl`) and one seed (0, 1, 2): the command above without `--limit`, with `--seed`. A run only uses the models of its roles, so a run of the student alone or the teacher alone needs one server and one GPU.

| Condition (`configs/conditions/`) | In the paper |
|---|---|
| `no_memory_student` | Student |
| `full_stream_student` | Student + own memory: ReasoningBank with the student in every role |
| `no_memory_teacher` | Teacher |
| `q3a_on_demand_teacher_no_memory` | MaC&TTD (ours) |
| `on_demand_student` | Ablation of the teacher: the same trigger, the student writes its own notes |
| `no_memory_student_confidence` | The student's pass that records its confidence; the Cascade row is read from it and `no_memory_teacher` |
| `q3a_unsure_probability`, `q3a_unsure_stated` | Ablation of the trigger: the student's confidence instead (run `no_memory_student_confidence` first, they read their cut from it) |
| `q3a_at_random_teacher_no_memory` | Ablation of the trigger: as many tasks, drawn at random |

The paper's runs read the embeddings from files made once per benchmark, so every run of a benchmark gets the same vectors: `python -m handoff.embed --benchmark <name> --embedder embedder_qwen` (in a GPU job) writes them under `$HANDOFF_EMBEDDINGS`, and a run with `$HANDOFF_EMBEDDINGS` set reads them instead of loading the embedder.

## How a run works

- **Memory.** For each task, the run retrieves the memory items (the notes) of the most similar earlier task that left some. Settings are in `configs/memory/reasoningbank.yaml`. The stream runs as if one task at a time: to save time, up to `--concurrency` tasks (default 16) run at once, and a task first waits for the earlier tasks it would retrieve from, so the results don't depend on it.
- **Who answers.** A task is new unless a reranker (Qwen3-Reranker-0.6B) says the learnings from its closest stored task apply to it: the trigger in the memory config names the reranker and its instruction. The reranker reads the task (Query) and the stored task retrieval picks for it (Document), and the task is new unless its probability of yes is over 0.5, or when nothing is stored yet. The student answers a task that is not new alone, with the notes, and nothing is learned from it.
- **What a new task leaves.** The teacher answers it, without the notes, and that answer is the one counted. The student also attempts it, with the notes; the teacher judges both answers (without the gold answer) and the student writes at most three notes by contrasting the two, stored under the task.
- **Rows.** Each row has the answer and its grade, `memory_from` (the stream positions whose notes were read), `new` and `trigger` (the stored task the reranker read, its similarity and the probability of yes), and on a new task `judge`, `extractor` (the notes written) and `shadow` (the student's own attempt). The at-random and unsure conditions write `drawn` or `unsure` instead of `new`, and `confidence` holds what the student's confidence was.
- **One setup per directory.** If you edit the condition, a role's model or the memory config and rerun the same command, it stops instead of mixing the two runs. Each row also records the git commit of the code that produced it.
- **Context.** Everything fits the models' 32k context: the judge and extractor's `max_tokens` (16k, thinking included) leaves room for their prompts, which keep at most the last 12k characters of an answer. Notes are capped at 3 per task and 1,000 characters each. A BFCL conversation can still outgrow the context; that task then fails, as it does without memory.

## Code map

- `src/handoff/run.py`: runs a condition over a benchmark stream.
- `src/handoff/reasoningbank.py`: the actor, judge and extractors, with their prompts.
- `src/handoff/memory.py`: the memory bank and its retrieval.
- `src/handoff/llm.py`: the model clients (vLLM, or Agent Platform for `backend: vertex`), the embedder (`handoff/embed.py` saves its vectors) and the reranker.
- `src/handoff/bench/`: loaders, prompts and graders for DDXPlus and BFCL multi-turn (which runs its own conversation loop), and the seeded streams in `streams/`.
- `configs/`: conditions, models, benchmarks and the memory, one YAML file each.
- Tests (no GPU needed): `uv run pytest`.

## More

- [docs/INSOMNIA.md](docs/INSOMNIA.md): cluster rules and gotchas (account, GPUs, storage, bad nodes).
- [docs/SHARING_MODELS.md](docs/SHARING_MODELS.md): run from a teammate's downloaded models when the class volume is full.
- [docs/GEMINI.md](docs/GEMINI.md): a teacher on Gemini through Agent Platform (`backend: vertex`, e.g. `teacher_flash_38_vertex`), not used by the paper's runs.
- [docs/PAPER_RESULTS.md](docs/PAPER_RESULTS.md), [docs/PAPER_APPENDIX.md](docs/PAPER_APPENDIX.md): the numbers of an earlier version of the paper (the teacher on the first part of the stream, or on demand by a cut-off on similarity). Its conditions are no longer in the code: they are in the history, up to commit `9550536`, with the write-ups of the experiments before it.
