# Insomnia cluster

Columbia's Slurm GPU cluster. Connect to the VPN first (see `vpn_access.md`).

## SSH
```
Host insomnia
    HostName insomnia.rcs.columbia.edu
    User <uni>
    IdentityFile ~/.ssh/id_ed25519
```
Test it: `ssh insomnia true`

## Rules
- The login node is for quick commands only (`sbatch`, `squeue`, `sacct`, `ls`, `tail`). All compute, `pip` installs and downloads go in a Slurm job.
- Non-interactive ssh doesn't load the profile, so wrap Slurm commands: `ssh insomnia 'bash -lc "squeue -u $USER"'`

## Account, partitions, limits (as of Oct 2026)
- Account: `-A edu`.
- Partition `edu1` is **CPU only** (2 nodes, usually full). GPU jobs go to partition **`short`**.
- QOS available to `edu`, with max wall time and per-user cap:

  | QOS | Max time | Cap |
  |---|---|---|
  | `free` | 12h | 320 CPUs |
  | `free_short` | 12h | 2 GPUs |
  | `free_interactive` | 12h | 2 GPUs |
  | `h012` | 12h | |
  | `interactive` | 2 days | |
  | `burst` / `burst_interactive` | 14 days | |

  In practice: `-p short --qos=free`, at most 2 GPUs, at most 12h. Slurm silently rewrites `free_short` to `free`; that's expected.

## GPUs on `short`
| Type | Per node | Nodes | Notes |
|---|---|---|---|
| A6000 (48GB) | 8 (some 4) | 13 + 2 | Most capacity, shortest wait. Default choice. |
| L40 / L40S | 2 | ~6 | |
| R6000 | 8 | 2 | |
| H100 (80GB) | 2 | 2 | Shared with lab partitions, often busy for hours. Driver only supports CUDA ≤12.4, so recent vLLM/torch won't run. |

Request a type with `--gres=gpu:a6000:1` (or `l40s`, `h100`, …).

## Useful commands
```bash
sinfo -p short -o "%P %G %l %D %N"          # GPU types and node counts
scontrol show node <node>                     # AllocTRES vs CfgTRES = GPUs actually free
sacctmgr show assoc where account=edu user=$USER format=QOS -p   # your QOS list
sacctmgr show qos format=Name,MaxWall,MaxTRESPU -p               # limits per QOS
squeue -u $USER
sacct -j <id> --format=JobID,State,Elapsed,ExitCode,NodeList -p
srun --jobid=<id> --overlap nvidia-smi        # look inside a running job (ssh to nodes is blocked)
```

## Storage
- There's no separate scratch: one GPFS volume `/insomnia001`, with home at `/insomnia001/home/<uni>`. No `edu` dept allocation was found.
- The home quota is about **50GB**. `df` shows the shared pool rather than your limit, and there's no quota command; you find out when you hit `Disk quota exceeded`.
- Put venvs, HF cache (`HF_HOME`) and outputs in a home subfolder. When full, check `du -sh ~/*`. The `uv`/`pip` caches are safe to delete first.

## Job skeleton
```bash
#!/bin/bash
#SBATCH -A edu
#SBATCH -p short
#SBATCH --qos=free
#SBATCH --gres=gpu:a6000:1
#SBATCH -t 01:00:00
#SBATCH -o results/%j.out
python train.py
```
Sync your code and submit:
```bash
rsync -av --exclude .git ./ insomnia:~/proj/
ssh insomnia 'bash -lc "cd ~/proj && sbatch job.sbatch"'
```

## Gotchas
- GPU driver versions differ between nodes. Check `nvidia-smi` and install the matching CUDA build of torch.
- Some idle nodes kill `free` jobs within seconds (e.g. `ins091`). Resubmit with `--exclude=<node>`.
- Jobs that start a server shouldn't hardcode a port. Derive it from `$SLURM_JOB_ID`, because your own jobs can land on the same node.
- Logs redirected to a file are buffered. Use `PYTHONUNBUFFERED=1` / `stdbuf -oL`.
