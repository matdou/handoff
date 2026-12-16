# Logs of the paper's runs

One folder per run: 7 conditions × 2 benchmarks × 3 streams (seeds 0, 1, 2) = 42 runs, the ones behind every number in
[PAPER_RESULTS.md](../../docs/PAPER_RESULTS.md), [PAPER_RESULTS_FULL.md](../../docs/PAPER_RESULTS_FULL.md) and
[PAPER_APPENDIX.md](../../docs/PAPER_APPENDIX.md).

- `record.json`: the method and where the paper uses it, its configuration, the hardware (GPU type and count, Slurm
  jobs, nodes, GPU-hours), the software versions, and the metrics.
- `run.json`: the settings as the run itself wrote them when it started.
- `items.jsonl.gz`: one row per task: the answers, whether each is correct, the verdicts and notes, the trigger's
  decision, the tokens of every call, the time.

```bash
python results/paper/recompute.py --check
```

recomputes the tables of PAPER_RESULTS.md, PAPER_APPENDIX.md and [GPU_HOURS.md](../../docs/GPU_HOURS.md) from these
files and compares them with the docs.

- The DDXPlus rows leave out `prompt` (the patient's text), because the version of the dataset we use states no license
  ([LICENSES.md](../../docs/LICENSES.md)). `task_id` finds the task in the dataset.
- The commits in the logs are those the runs recorded. The history was cleaned up afterwards, so they are not in this
  repository.
- The GPU driver's version was not logged. Versions of the packages are those of the environments the runs used.
