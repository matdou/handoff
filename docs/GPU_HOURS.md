# GPU-hours

Every run of the paper used **NVIDIA RTX A6000 (48 GB)** GPUs on one cluster (Insomnia, Columbia), with one GPU per
model: **1 GPU** for a method with one model, **2 GPUs** for a method with the student and the teacher. The paper's 42
runs (7 conditions, 2 benchmarks, 3 streams) took **117.6 GPU-hours** in 62 Slurm jobs.

## By method

GPU-hours of one stream, mean of the three streams (seeds), and as % of Teacher only. Total: the three streams of both
benchmarks. A stream is 1,764 tasks on DDXPlus and 800 on BFCL V4 multi-turn, 16 tasks in flight.

| Method | GPUs | DDXPlus | % of Teacher only | BFCL | % of Teacher only | Total |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Student only | 1 | 0.7 | 32% | 1.1 | 7% | 5.3 |
| Student + own memory | 1 | 1.9 | 91% | 2.3 | 16% | 12.6 |
| **MaRTTD (ours)** | 2 | 1.1 | 54% | 4.8 | 33% | 17.8 |
| Teacher only | 1 | 2.1 | 100% | 14.7 | 100% | 50.4 |

The runs behind the cascade baseline and the ablations:

| Run | GPUs | DDXPlus | % of Teacher only | BFCL | % of Teacher only | Total |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| MaRTTD, teacher's tasks at random | 2 | 1.8 | 86% | 3.8 | 26% | 16.9 |
| Student with its own notes on novel tasks | 1 | 0.7 | 35% | 1.5 | 10% | 6.8 |
| Student only, answer probability recorded | 1 | 1.1 | 53% | 1.5 | 10% | 7.9 |
| **All 42 runs** |  |  |  |  |  | **117.6** |

The confidence cascade, Own notes and No notes are put together from these runs' answers (see the
[README](../README.md#reproduce-the-paper)), so they have no GPU-hours of their own.

## MaRTTD shared its GPUs with another run

MaRTTD's DDXPlus runs, and the first job of each of its BFCL runs, ran at the same time as another run on the same two
servers. The tables above charge each of the two half of that time. The whole jobs are the upper bound. The run with
the teacher's tasks drawn at random is the same pipeline with as many teacher calls, and had its GPUs to itself, so it
is the cleanest comparison with Teacher only. GPU-hours of one stream:

| Method | DDXPlus: charged | without model loading | whole jobs | BFCL: charged | without model loading | whole jobs |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| **MaRTTD (ours)** | 1.1 | 1.0 | 2.2 | 4.8 | 4.4 | 6.3 |
| MaRTTD, teacher's tasks at random | 1.8 | 1.6 | 1.8 | 3.8 | 3.5 | 3.8 |
| Teacher only | 2.1 | 1.8 | 2.1 | 14.7 | 14.3 | 14.7 |

- **BFCL**: MaRTTD takes 26–43% of Teacher only's GPU-hours, whichever way they are counted.
- **DDXPlus**: between 54% and 106%. A stream takes the teacher 1.8 GPU-hours, against 14.3 on BFCL, so there is less to
  save, and MaRTTD holds a second GPU for the whole stream.

## How the hours are counted

- A job's GPU-hours are its elapsed time in Slurm's accounting × its GPUs, so loading the models and waiting for the
  servers count. A run that took several jobs adds them up.
- A job that served several runs is divided by the time each was running. Only the paper's runs are in the
  tables: the rest of those jobs' time (about 15 GPU-hours) went to runs that are not in the paper.
- Not counted: two Teacher only jobs that left no row in the final logs (5.3 GPU-hours), embedding the tasks once for
  all the runs (0.2), and development and experiments that are not in the paper.
- The jobs, nodes and hours of each run are in its `record.json` under [`results/paper/`](../results/paper/README.md).
  `python results/paper/recompute.py --check` recomputes these tables from them.
