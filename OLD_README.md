# handoff

Code of "MaRTTD: Memory-Aware Routing and Test-Time Distillation" (Scaling LLMs, Columbia, Fall 2026). A small model, the student (Gemma 4 E4B), serves a stream of tasks with a memory of notes that follows [ReasoningBank](https://github.com/google-research/reasoning-bank). A large model, the teacher (Gemma 4 31B), is called only on the tasks the memory does not cover, and each of those tasks leaves notes for the student. Both run with vLLM on Columbia's Insomnia cluster. Benchmarks: DDXPlus and BFCL multi-turn, three seeded streams each. The paper's tables are in [docs/PAPER_RESULTS.md](docs/PAPER_RESULTS.md), and every run's measures in [docs/PAPER_RESULTS_FULL.md](docs/PAPER_RESULTS_FULL.md).

## Setup

Once per person. Everything runs on the cluster; the laptop only submits jobs.

1. **VPN.** Connect to the Columbia VPN ([docs/VPN.md](docs/VPN.md)).
2. **SSH.** Add this to `~/.ssh/config`, then check that `ssh insomnia` logs you in:
   ```
   Host insomnia
       HostName insomnia.rcs.columbia.edu
       User <uni>
   ```
3. **Clone** into your home on the cluster (fine for code, not for models: the home quota is ~50GB):
   ```bash
   ssh insomnia
   git clone git@github.com:matdou/handoff.git ~/handoff
   ```
   The repo is private: add an SSH key from Insomnia to your GitHub account, or clone over HTTPS with a [personal access token](https://github.com/settings/tokens) as the password.
4. **Environment.** Every session on the cluster starts with:
   ```bash
   cd ~/handoff && source infra/env.sh
   ```
   It puts the venv, the models and the results in your class folder (`/insomnia001/depts/edu/COMSE6998_008_2026_3/<uni>`, `$HANDOFF_ROOT`), and sets the Slurm defaults (`-A edu -p short --qos=free`).
5. **Install** (one job, ~1h): uv, the Python environment, and the four models at their pinned revisions (student, teacher, embedder, reranker).
   ```bash
   sbatch infra/slurm/setup.sbatch
   ```
   Wait for it with `squeue -u $USER`; its log is `slurm-<job id>.out`, and its last line prints the torch and vLLM versions. Run it again after a change to `pyproject.toml`.
6. **Smoke test**: the method on the first 48 tasks of a stream (two GPUs, one server per model; vLLM can take 30–40+ min to start on a node with cold caches):
   ```bash
   sbatch -t 2:00:00 --gres=gpu:A6000:2 --exclude=ins082,ins091 infra/slurm/serve_and_run.sbatch student_gemma_think,teacher_proxy \
     uv run --no-sync python -m handoff.run --condition q3a_on_demand_teacher_no_memory --student student_gemma_think --teacher teacher_proxy --benchmark ddxplus --limit 48
   ```
   The rows land in `$HANDOFF_RESULTS/q3a_on_demand_teacher_no_memory_teacher_proxy_student_gemma_think_ddxplus_seed0_limit48/items.jsonl`, one per task, and the end of the log prints the accuracy.

[docs/INSOMNIA.md](docs/INSOMNIA.md) has the cluster's rules and pitfalls (GPUs, full class volume, bad nodes).

## Reproduce the paper

42 runs: 7 conditions × 2 benchmarks (`ddxplus`, `bfcl`) × 3 seeds (0, 1, 2). Each run is one job.

| Condition (`configs/conditions/`) | Models (one GPU each) | In the paper |
|---|---|---|
| `no_memory_student` | student | Student |
| `full_stream_student` | student | Student + own memory (ReasoningBank, the student in every role) |
| `no_memory_teacher` | teacher | Teacher |
| `q3a_on_demand_teacher_no_memory` | student, teacher | MaRTTD (ours) |
| `no_memory_student_confidence` | student | Cascade (with `no_memory_teacher`) |
| `on_demand_student` | student | Table IV: own notes |
| `q3a_at_random_teacher_no_memory` | student, teacher | Table V: at random |

`configs/conditions/` also has two triggers on the student's confidence, `q3a_unsure_stated` and `q3a_unsure_probability`, which read their threshold from the `no_memory_student_confidence` run of the same benchmark and seed. They are not in the paper.

**1. Embeddings** (one job, under an hour): every task of each benchmark embedded once, so every run reads the same vectors.
```bash
cd ~/handoff && source infra/env.sh
export HANDOFF_EMBEDDINGS=$HANDOFF_ROOT/embeddings
sbatch -t 1:00:00 --gres=gpu:A6000:1 --mem=32G --exclude=ins082,ins091 --wrap \
  '. infra/env.sh && for B in ddxplus bfcl; do uv run --no-sync python -m handoff.embed --benchmark $B --embedder embedder_qwen; done'
```
It writes `$HANDOFF_EMBEDDINGS/ddxplus_embedder_qwen.npz` and `bfcl_embedder_qwen.npz`.

**2. A helper** that submits one run (paste it into the shell; it needs `HANDOFF_EMBEDDINGS` exported as above):
```bash
run() {  # run <condition> <benchmark> <seed> <servers: student_gemma_think, teacher_proxy, or both comma-separated>
  local gpus=$(tr , '\n' <<< "$4" | wc -l)
  sbatch -J "$1_$2_$3" -t 12:00:00 --gres=gpu:A6000:$gpus --mem=$((16 + 16 * gpus))G --exclude=ins082,ins091 \
    infra/slurm/serve_and_run.sbatch "$4" uv run --no-sync python -m handoff.run \
    --condition "$1" --student student_gemma_think --teacher teacher_proxy --benchmark "$2" --seed "$3"
}
```

**3. The runs.**
```bash
for B in ddxplus bfcl; do for S in 0 1 2; do
  run no_memory_student $B $S student_gemma_think
  run full_stream_student $B $S student_gemma_think
  run no_memory_teacher $B $S teacher_proxy
  run q3a_on_demand_teacher_no_memory $B $S student_gemma_think,teacher_proxy
  run no_memory_student_confidence $B $S student_gemma_think
  run on_demand_student $B $S student_gemma_think
  run q3a_at_random_teacher_no_memory $B $S student_gemma_think,teacher_proxy
done; done
```

**4. Until every run is complete.** A run is complete when its `items.jsonl` has a row for every task (DDXPlus 1,764, BFCL 800) and none has an `"error"` key. When a job ends first (the 12-hour limit, a stopped job) or a request failed, submit the same `run ...` line again: the run resumes where it stopped, retries the failed tasks, and reads the same memory as a run made in one go. To count rows and errors per run:
```bash
for D in $HANDOFF_RESULTS/*_seed[012]; do echo "$(wc -l < $D/items.jsonl) $(grep -c '"error": ' $D/items.jsonl) ${D##*/}"; done
```
Tip: free jobs wait long for 12 hours of GPU. With `--time-min=1:30:00 --dependency=singleton` added to `sbatch`, Slurm starts a job in any free gap of 1.5 hours or more, and the same `run` line submitted several times queues slices that run one after another under the same job name.

**5. From the rows to the tables.** A run's directory is `$HANDOFF_RESULTS/<condition>_<models>_<benchmark>_seed<seed>`, and each row of its `items.jsonl` is one task:
- **Accuracy**: the mean of `correct` over a stream, then over the three streams. **±**: the standard deviation of the three streams' accuracies (sample standard deviation, n − 1); for a difference between two rows, of the three streams' differences.
- **Teacher calls**: the share of rows with `new` true (`drawn` at random).
- **Tokens**: the sum of every `tokens` field of the rows (the answer, and `judge`, `extractor`, `shadow`, `confidence` when present), by the model that made them.
- **Cascade**: on each stream, the `no_memory_student_confidence` rows with the lowest `confidence.probability`, as many as MaRTTD sends to the teacher on that stream, take the `no_memory_teacher` row's `correct`; the others keep their own.
- **Own notes** and **No notes** (Table IV): MaRTTD's `new` tasks take the `no_memory_teacher` row's `correct`, the others the `on_demand_student` row's (own notes) or the `no_memory_student` row's (no notes).

The rows of the paper's 42 runs are in [results/paper/](results/paper/README.md), each with a record of its method, configuration, hardware, software versions and metrics. To recompute the tables from them and compare with the docs (no GPU, no setup):
```bash
python results/paper/recompute.py --check
```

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
- [docs/PAPER_RESULTS.md](docs/PAPER_RESULTS.md), [docs/PAPER_APPENDIX.md](docs/PAPER_APPENDIX.md): the paper's tables and its worked example.
- [docs/GPU_HOURS.md](docs/GPU_HOURS.md): GPU type, GPU count and GPU-hours of the paper's runs, by method.
- [deliverables/](deliverables/): the final paper and slides.
- [docs/PAPER_RESULTS_FULL.md](docs/PAPER_RESULTS_FULL.md): every run of the paper, with every measure the rows hold (accuracy by seed and part of the stream, tokens, requests, the memory, which tasks a trigger picks). The conditions of earlier versions of the paper are in the history, up to commit `9550536`, with the write-ups of those experiments.

## License

Copyright 2026 the handoff authors. The code is under the [Apache License 2.0](LICENSE). The datasets and checkpoints keep their own licenses, listed in [docs/LICENSES.md](docs/LICENSES.md); this repository has no dataset files or model weights, only the logs of our runs, which quote BFCL's tasks.
