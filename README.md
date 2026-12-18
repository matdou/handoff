# MaRTTD: Memory-Aware Routing and Test-Time Distillation

Final project of team **T07**, COMS E6998-008 Scaling LLMs: Systems, Optimization, and Emerging Paradigms (Columbia, Fall 2026, Dr. Kaoutar El Maghraoui).

| Member | UNI |
|---|---|
| Macardle Meng | mm5166 |
| Mathis Doutre | mgd2163 |
| Rohith Kanathur | rk3443 |

- **Paper**: [deliverables/T07_SLLM_Final_Paper.pdf](deliverables/T07_SLLM_Final_Paper.pdf)
- **Slides**: [deliverables/T07_SLLM_Final_Presentation.pptx](deliverables/T07_SLLM_Final_Presentation.pptx)
- **Experiment records**: the logs of every run of the paper are in [results/paper/](results/paper/README.md) (no dashboard).
- **Earlier README**, with more on how a run works: [OLD_README.md](OLD_README.md).

## Theme

Course topic: test-time scaling. A deployed model often faces a *stream* of related tasks: the patients of a clinic, the tickets of a help desk, an agent's calls to the same tools. A small model (the *student*) is cheap enough to answer every task; a large one (the *teacher*) is more accurate and costs many times more. Nobody says whether an answer was right, and the tasks are not known in advance.

**Question: can the student learn from the teacher while it serves, with no labels, no weight updates and nothing tuned beforehand?**

MaRTTD answers with one memory of text notes, which follows [ReasoningBank](https://github.com/google-research/reasoning-bank). For each arriving task, it looks up the closest stored task and a reranker says whether what was learned there applies:

- **Covered** (it applies): the student answers alone, reading that task's notes.
- **Novel** (it does not, or nothing is stored yet): the teacher's answer is served. The student also attempts the task, the teacher judges both answers without the gold answer, and the student writes up to three notes from the contrast. The notes are stored under the task.

So the same look-up routes the task, decides when to learn, and holds what was learned. As the memory fills, fewer tasks are novel and the teacher is called less and less.

## Changes since the proposal

| | Proposal (Oct 9) | Midpoint (Nov 9) | Final |
|---|---|---|---|
| Title | Teacher-to-Student Handoff in Memory Aware Test-Time Scaling | Teacher Assisted Memory Accumulation for Test-Time Scaling | MaRTTD: Memory-Aware Routing and Test-Time Distillation |
| When the teacher works | On the first M tasks, then one handoff to the student | On the first half of the stream (handoff at 50%) | On any task the memory does not cover, decided task by task |
| Who writes the memory | Four variants: the teacher (Q1, memory frozen; Q2, the student keeps learning), the student from the contrast with the teacher (Q3a, shadow), the teacher from the student's answers (Q3b, reverse shadow) | The same four, all run | The student, from the contrast with the teacher (the shadow variant), on novel tasks only |
| Teacher | Gemini 3.6 Flash through the API | Gemma 4 31B, 4-bit, on the cluster (Gemini on one seed) | Gemma 4 31B, 4-bit, on the cluster |
| Student | Gemma 4 E4B and/or Qwen3.5-9B | Gemma 4 E4B | Gemma 4 E4B |
| Benchmarks | MATH-500, DDXPlus if memory adds little | DDXPlus and BFCL multi-turn, picked from four | DDXPlus and BFCL V4 multi-turn |
| Compared with | The models alone, ReasoningBank | The student alone, ReasoningBank | The models alone, ReasoningBank, a confidence cascade |

What changed, and why:

- **Benchmarks.** The risk named in the proposal came true. The student alone already solves 93.5% of MATH-500 and its own memory does not help there (−1.6 points), nor on Spider (−0.6). It helps on DDXPlus (+1.9) and BFCL multi-turn (+1.5), where the same kinds of problems come back, so we kept those two.
- **Teacher.** The teacher became an open checkpoint served next to the student, which keeps every run on one cluster and one GPU type, with pinned weights. The Gemini teacher still runs ([docs/GEMINI.md](docs/GEMINI.md)) but the paper's runs do not use it.
- **From one handoff to a decision per task.** At the midpoint, the teacher's memory helped the student (DDXPlus: 65.0 → 73.0 on the second half of the stream), keeping on learning after the handoff did not help, and the shadow variants scored highest (74.8 and 74.3, against 73.0 for a plain transfer). But the teacher answered half the stream, and the cut was fixed beforehand. In the final method the handoff is per task and the memory decides: on DDXPlus the teacher answers 25.2% of the first tenth of a stream and 4.7% of the last, 6.6% overall.
- **What we compare.** The comparison moved from our own handoff variants to one published baseline for each line of prior work that MaRTTD joins (below).

## Map of the field

Three lines of work help a small model on a stream; each solves one part (paper, Section II and Table I).

| Line of work | Main idea | Core papers | Limit |
|---|---|---|---|
| Memory-based test-time learning | Notes on past tasks, read on later ones | ReasoningBank, Dynamic Cheatsheet, Agent Workflow Memory, Reflexion, ExpeL | The model is its own teacher |
| Cascades and routers | The large model only when needed | FrugalGPT, AutoMix, Gupta et al. (token-level uncertainty), Yue et al. (mixture of thought), RouteLLM, Hybrid LLM | The small model never improves; a router must be trained on labelled tasks |
| Test-time distillation | Teach the small model in deployment | Cache & Distil, Online cascade learning, Stogiannidis et al., Wu et al. (2026) | Weight updates, or thresholds and budgets fixed beforehand |

| | Student improves while serving | Learns from the teacher | No weight updates | No labels or fitting before serving | No wait for the student |
|---|:-:|:-:|:-:|:-:|:-:|
| Memory-based test-time learning | yes | no | yes | yes | n/a |
| Cascades | no | no | yes | yes | no |
| Routers | no | no | yes | no | yes |
| Test-time distillation | yes | yes | some | no | no |
| **MaRTTD (ours)** | yes | yes | yes | yes | yes |

## Methods compared

One baseline for each line that needs neither weight updates nor labels or fitting before serving, the two models alone, and ours. A router is not among them: it would have to be trained on labelled tasks of each benchmark.

| Method | Line of work | What it does | Condition (`configs/conditions/`) |
|---|---|---|---|
| Student only | Baseline | The student answers every task, without memory | `no_memory_student` |
| Student + own memory | Memory-based test-time learning | ReasoningBank: the student answers with the retrieved notes, judges its own answer and writes notes | `full_stream_student` |
| Confidence cascade | Cascades | The student answers every task; the teacher then answers the tasks where the student's answer tokens are least probable, as many as MaRTTD sends | `no_memory_student_confidence` + `no_memory_teacher` |
| **MaRTTD (ours)** | All three | The memory routes; the teacher is distilled into notes | `q3a_on_demand_teacher_no_memory` |
| Teacher only | Level to reach | The teacher answers every task, without memory | `no_memory_teacher` |

Ablations: the same pipeline with the teacher's tasks drawn at random (`q3a_at_random_teacher_no_memory`), and with notes the student writes alone on the novel tasks (`on_demand_student`).

## Setup

The same for every method and the baseline.

| | |
|---|---|
| Student | Gemma 4 E4B (`google/gemma-4-E4B-it`), thinking on |
| Teacher | Gemma 4 31B, Google's 4-bit build (`google/gemma-4-31B-it-qat-w4a16-ct`), thinking on |
| Memory | Embedder `Qwen/Qwen3-Embedding-0.6B`, reranker `Qwen/Qwen3-Reranker-0.6B`, one reranker instruction for both benchmarks |
| Benchmarks | DDXPlus (medical diagnosis, 1,764 tasks: 49 diagnoses × 36 patients) and BFCL V4 multi-turn (function calling, 800 tasks: 200 scenarios × 4 variants) |
| Streams and seeds | A stream is all the tasks of a benchmark in a shuffled order. Every method runs on the same three streams (seeds 0, 1, 2), fixed in `streams/` |
| Serving | vLLM 0.30.0 with prefix caching, 32k-token context, the model card's sampling (temperature 1.0), up to 16 tasks in flight |
| Hardware | NVIDIA RTX A6000 (48 GB) on Columbia's Insomnia cluster, one GPU per model: 1 GPU for a method with one model, 2 for a method with both |
| Software | Python 3.12 or 3.14 (each run's record says which), PyTorch 2.13.0, CUDA 12.9 wheels, transformers 5.19.0, sentence-transformers 6.2.0, `bfcl-eval` 2026.3.23. Versions are pinned in `pyproject.toml` and `uv.lock`, model revisions in `configs/models/` |
| Measures | Accuracy of the served answer, teacher calls (% of tasks), tokens of each model. Mean over the three streams, ± the standard deviation over them |

## Results

Whole stream, 3 streams per row. Teacher tokens: as % of what Teacher only spends. All tables: [docs/PAPER_RESULTS.md](docs/PAPER_RESULTS.md); every measure of every run: [docs/PAPER_RESULTS_FULL.md](docs/PAPER_RESULTS_FULL.md).

| Method | DDXPlus accuracy (%) | Teacher calls (%) | Teacher tokens (%) | BFCL accuracy (%) | Teacher calls (%) | Teacher tokens (%) |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Student only | 65.0 ± 0.5 | n/a | n/a | 45.5 ± 1.3 | n/a | n/a |
| Student + own memory | 69.3 ± 0.2 | n/a | n/a | 45.6 ± 1.3 | n/a | n/a |
| Confidence cascade | 65.0 ± 0.2 | 6.6 | 7 | 48.0 ± 2.2 | 13.9 | 13 |
| **MaRTTD (ours)** | 72.5 ± 2.5 | 6.6 | 21 | 49.8 ± 1.3 | 13.9 | 14 |
| Teacher only | 73.2 ± 0.2 | 100 | 100 | 63.6 ± 0.5 | 100 | 100 |

- **DDXPlus.** MaRTTD is 7.5 points above Student only and level with Teacher only (0.7 points below), with the teacher answering 6.6% of the tasks.
- **BFCL.** MaRTTD is 4.2 points above Student only and 13.8 below Teacher only, with the teacher answering 13.9% of the tasks.
- **Less and less teacher.** Teacher calls fall from 25.2% of the first tenth of a stream to 4.7% of the last on DDXPlus, and from 52.1% to 0.8% on BFCL. On the last tenth of DDXPlus, MaRTTD scores 73.9 ± 2.0 and Teacher only 71.8 ± 2.7.
- **Cost.** Adding up both models' tokens, MaRTTD is cheaper than Teacher only once a teacher token costs more than 1.5 student tokens on DDXPlus, and 1.3 on BFCL.

Ablations:

| Question | What is compared | DDXPlus | BFCL |
|---|---|:-:|:-:|
| Is the student learning? | Student in MaRTTD against Student only, on the tasks the student answers alone | +7.2 ± 2.8 | +2.3 ± 2.5 |
| Is the teacher called at the right time? | Our trigger against as many tasks drawn at random | 72.5 ± 2.5 against 67.0 ± 1.0 | 49.8 ± 1.3 against 50.5 ± 1.0 (level) |
| Is the distillation effective? | Notes from the teacher's answers against notes the student writes alone | 72.5 ± 2.5 against 63.9 ± 3.8 | 49.8 ± 1.3 against 46.6 ± 3.0 |

**Where it wins and where it does not.** On DDXPlus a lesson belongs to its diagnosis, so it matters which tasks the system learns from, and the trigger picks them well. On BFCL, tasks that look alike test different behaviours and the notes hold general practice for calling functions, so drawing the teacher's tasks at random does as well. The paper's Sections VI and VII discuss this and the limits: a covered task is never checked, the stream must recur, and lessons must transfer.

**Compared with the papers.** The papers behind the baselines use other models and benchmarks, so we compare findings, not absolute numbers.

- *Memory-based test-time learning.* Dynamic Cheatsheet's authors report that smaller models, which judge their own answers, gain little from a memory they fill alone. Our numbers agree in part: the student's own memory gains 4.3 points on DDXPlus but nothing on BFCL, and notes the student writes alone on the novel tasks do no better than no notes (63.9 against 65.9 on DDXPlus, 46.6 against 47.8 on BFCL).
- *Cascades.* Work on confidence (Xiong et al., Plaut et al.) finds that the weaker a model, the worse its confidence tells its right answers from its wrong ones, and the cascade papers report such failures of their own signals. Our cascade, given as many teacher calls as MaRTTD, stays at the student's level on DDXPlus (65.0) and reaches 48.0 on BFCL.

## Reproduce the paper

**Check the tables from our logs** (no GPU, no setup, Python's standard library only):
```bash
git clone https://github.com/matdou/handoff.git && cd handoff
python results/paper/recompute.py --check
```
It recomputes the tables of `docs/PAPER_RESULTS.md`, `docs/PAPER_APPENDIX.md` and `docs/GPU_HOURS.md` from the rows of the paper's 42 runs in [results/paper/](results/paper/README.md), and compares them with the docs. Each run there has a record of its method, configuration, hardware, software versions and metrics.

**Rerun everything**: 42 runs = 7 conditions × 2 benchmarks (`ddxplus`, `bfcl`) × 3 seeds (0, 1, 2), one Slurm job each. The scripts are written for Columbia's Insomnia cluster ([docs/VPN.md](docs/VPN.md), [docs/INSOMNIA.md](docs/INSOMNIA.md)); the folders and the Slurm account, partition and QOS are set in `infra/env.sh`.

**1. Install** (one job, ~1h): uv, the pinned Python environment (`uv sync --extra serve`), and the four models at their pinned revisions.
```bash
git clone https://github.com/matdou/handoff.git ~/handoff
cd ~/handoff && source infra/env.sh
sbatch infra/slurm/setup.sbatch
```
Every later session starts with `cd ~/handoff && source infra/env.sh`.

**2. Smoke test**: MaRTTD on the first 48 tasks of a stream (two GPUs, one vLLM server per model).
```bash
sbatch -t 2:00:00 --gres=gpu:A6000:2 --exclude=ins082,ins091 infra/slurm/serve_and_run.sbatch student_gemma_think,teacher_proxy \
  uv run --no-sync python -m handoff.run --condition q3a_on_demand_teacher_no_memory --student student_gemma_think --teacher teacher_proxy --benchmark ddxplus --limit 48
```
The rows land in `$HANDOFF_RESULTS/q3a_on_demand_teacher_no_memory_teacher_proxy_student_gemma_think_ddxplus_seed0_limit48/items.jsonl`, one per task, and the end of the log prints the accuracy.

**3. Embeddings** (one job, under an hour): every task of each benchmark embedded once, so every run reads the same vectors.
```bash
export HANDOFF_EMBEDDINGS=$HANDOFF_ROOT/embeddings
sbatch -t 1:00:00 --gres=gpu:A6000:1 --mem=32G --exclude=ins082,ins091 --wrap \
  '. infra/env.sh && for B in ddxplus bfcl; do uv run --no-sync python -m handoff.embed --benchmark $B --embedder embedder_qwen; done'
```

**4. A helper** that submits one run (paste it into the shell; it needs `HANDOFF_EMBEDDINGS` exported as above):
```bash
run() {  # run <condition> <benchmark> <seed> <servers: student_gemma_think, teacher_proxy, or both comma-separated>
  local gpus=$(tr , '\n' <<< "$4" | wc -l)
  sbatch -J "$1_$2_$3" -t 12:00:00 --gres=gpu:A6000:$gpus --mem=$((16 + 16 * gpus))G --exclude=ins082,ins091 \
    infra/slurm/serve_and_run.sbatch "$4" uv run --no-sync python -m handoff.run \
    --condition "$1" --student student_gemma_think --teacher teacher_proxy --benchmark "$2" --seed "$3"
}
```

**5. The runs**: each method and the baseline, on the three seeded streams.
```bash
for B in ddxplus bfcl; do for S in 0 1 2; do
  run no_memory_student $B $S student_gemma_think                              # Student only
  run full_stream_student $B $S student_gemma_think                            # Student + own memory
  run no_memory_teacher $B $S teacher_proxy                                    # Teacher only
  run q3a_on_demand_teacher_no_memory $B $S student_gemma_think,teacher_proxy  # MaRTTD (ours)
  run no_memory_student_confidence $B $S student_gemma_think                   # Confidence cascade (with Teacher only)
  run on_demand_student $B $S student_gemma_think                              # ablation: own notes
  run q3a_at_random_teacher_no_memory $B $S student_gemma_think,teacher_proxy  # ablation: at random
done; done
```

**6. Until every run is complete.** A run is complete when its `items.jsonl` has a row for every task (DDXPlus 1,764, BFCL 800) and none has an `"error"` key. When a job ends first (the 12-hour limit) or a request failed, submit the same `run ...` line again: the run resumes where it stopped and reads the same memory as a run made in one go.
```bash
for D in $HANDOFF_RESULTS/*_seed[012]; do echo "$(wc -l < $D/items.jsonl) $(grep -c '"error": ' $D/items.jsonl) ${D##*/}"; done
```

**7. From the rows to the tables.** Accuracy is the mean of `correct` over a stream, then over the three streams; teacher calls are the share of rows with `new` true. [OLD_README.md](OLD_README.md#reproduce-the-paper) gives the rule for every column, the cascade and the ablations, and `results/paper/recompute.py` implements them.

## Repository

- `src/handoff/`: `run.py` runs a condition over a stream; `reasoningbank.py` has the actor, judge and note writers with their prompts; `memory.py` the memory and its retrieval; `llm.py` the model clients, embedder and reranker; `bench/` the loaders, prompts and graders of DDXPlus and BFCL.
- `configs/`: conditions, models, benchmarks and the memory, one YAML file each. `streams/`: the three task orders of each benchmark.
- `infra/`: the cluster environment and the Slurm scripts.
- `results/paper/`: the logs of the paper's 42 runs and `recompute.py`. `docs/`: the paper's tables, GPU-hours, licenses, cluster notes.
- `deliverables/`: the final paper and slides.
- Tests (no GPU): `uv run pytest`.

Existing implementations we build on: vLLM 0.30.0 for serving, `bfcl-eval` 2026.3.23 for BFCL's data, simulated APIs and checker, StreamBench's version of DDXPlus, and ReasoningBank's prompts, which we adapted ([docs/LICENSES.md](docs/LICENSES.md)).

## GPU-hours

Every run used NVIDIA RTX A6000 (48 GB) GPUs on one cluster, one GPU per model. The paper's 42 runs took **117.6 GPU-hours** in 62 Slurm jobs. GPU-hours of one stream, mean of the three streams:

| Method | GPUs | DDXPlus | BFCL | Total, 6 streams |
|---|:-:|:-:|:-:|:-:|
| Student only | 1 | 0.7 | 1.1 | 5.3 |
| Student + own memory | 1 | 1.9 | 2.3 | 12.6 |
| **MaRTTD (ours)** | 2 | 1.1 | 4.8 | 17.8 |
| Teacher only | 1 | 2.1 | 14.7 | 50.4 |

The runs behind the cascade and the ablations, and how the hours are counted: [docs/GPU_HOURS.md](docs/GPU_HOURS.md).

## Contribution statement

| Member | Contribution |
|---|---|
| Macardle Meng | Came up with the idea and steered the research direction. Test-time learning experiment setup. Experiments that steered the work towards the final architecture. Paper writing. |
| Mathis Doutre | Cluster setup. Codebase setup. Experiments on when to stop test-time learning. Model exploration experiments. |
| Rohith Kanathur | Gemini API and Vertex setup. Dataset exploration experiments. Model exploration experiments. Ran early teacher-to-student memory experiments on DDXPlus and BFCL. |

Code and reviews went through pull requests on this repository.

## AI tool use

We used AI tools to assist with coding and experimentation.

## License

Copyright 2026 the handoff authors. The code is under the [Apache License 2.0](LICENSE). The datasets and checkpoints keep their own licenses, listed in [docs/LICENSES.md](docs/LICENSES.md); this repository has no dataset files or model weights, only the logs of our runs, which quote BFCL's tasks.
