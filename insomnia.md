# Insomnia cluster

Columbia's Slurm GPU cluster. Connect to the VPN first (`vpn_access.md`).

## SSH
`~/.ssh/config`:
```
Host insomnia
    HostName insomnia.rcs.columbia.edu
    User <uni>
```
Test it: `ssh insomnia true`

## Rules
- The login node is for quick commands only (`sbatch`, `squeue`, `sacct`, `sinfo`, `ls`, `tail`). Python, `pip` and downloads go in a Slurm job.
- Non-interactive ssh doesn't load the Slurm environment, so always wrap: `ssh insomnia 'bash -lc "squeue -u \$USER"'`. Bare commands fail with a DNS-SRV error.

## Where to run GPU jobs
- `-A edu -p short --qos=free`. The `edu1` partition has no GPUs.
- Max **12h** per job (partition limit).
- No GPU cap is configured on `free`. The limits are 320 CPUs and 500 running jobs per user. (`free_short` caps at 2 GPUs, but Slurm rewrites it to `free`.)
- GPU type names are **case-sensitive** and must match `sinfo` exactly: `--gres=gpu:A6000:1` works, `gpu:a6000:1` is rejected.
- Pick A6000 first: it has the most nodes and the shortest waits. As of Oct 2026 the H100s were usually busy and their driver only supported CUDA ≤12.4, which current torch/vLLM wheels don't run on.

To see GPU types, nodes and limits yourself:
```bash
sinfo -p short -o "%G %D %N"                                     # GPU types per node group
scontrol show node <node> | grep TRES                            # AllocTRES vs CfgTRES = free GPUs
sacctmgr show assoc where account=edu user=$USER format=QOS -p   # your QOS
sacctmgr show qos format=Name,MaxWall,MaxTRESPU -p               # QOS limits
```

## Storage
- Home is `/insomnia001/home/<uni>` on shared GPFS. There's no separate scratch filesystem.
- Home is capped at about 50GB. `df` shows the shared pool and `quota` shows nothing, so you only find out on `Disk quota exceeded`. Check usage with `du -sh ~/*`. The `uv`/`pip` caches are safe to delete.
- **SLLM (COMS E6998-008, Fall 2026):** each student has a folder at `/insomnia001/depts/edu/COMSE6998_008_2026_3/<uni>`. Put models and datasets there to keep home free. It sits on a 5TB volume shared by every `edu` course, which was 96% full in Oct 2026 (`df -h` on the folder shows what's left). Other courses have their own folders under `/insomnia001/depts/edu/`.

## Job
```bash
#!/bin/bash
#SBATCH -A edu
#SBATCH -p short
#SBATCH --qos=free
#SBATCH --gres=gpu:A6000:1
#SBATCH -t 01:00:00
#SBATCH -o results/%j.out
python train.py
```
```bash
rsync -av --exclude .git ./ insomnia:~/proj/
ssh insomnia 'bash -lc "cd ~/proj && sbatch job.sbatch"'
ssh insomnia 'bash -lc "sacct -j <id> --format=JobID,State,Elapsed,NodeList -p"'
ssh insomnia 'bash -lc "srun --jobid=<id> --overlap nvidia-smi"'   # inspect a running job (ssh to compute nodes is blocked)
```

## Gotchas
- Driver versions differ between nodes. Run `nvidia-smi` inside a job and install the matching CUDA build of torch. If you change CUDA versions, rebuild the venv from scratch.
- Some idle nodes kill `free` jobs within seconds (seen on `ins091`). Resubmit with `--exclude=<node>`.
- Your jobs can share a node. Derive server ports from `$SLURM_JOB_ID` and never hardcode them.
- Logs written to a file are buffered. Set `PYTHONUNBUFFERED=1`.
