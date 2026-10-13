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
- No GPU cap on `free`: a 4×A6000 job ran fine (Oct 2026). The per-user limits are 320 CPUs and 500 running jobs.
- GPU type names are **case-sensitive** and must match `sinfo` exactly: `--gres=gpu:A6000:1` works, `gpu:a6000:1` is rejected.
- A6000 has the shortest waits. Avoid H100: often busy, and its driver is too old for current torch.

To see GPU types and free GPUs:
```bash
sinfo -p short -o "%G %D %N"                                     # GPU types per node group
scontrol show node <node> | grep TRES                            # AllocTRES vs CfgTRES = free GPUs
```

## Storage
- Home is `/insomnia001/home/<uni>` on shared GPFS. There's no separate scratch filesystem.
- Home is capped at about 50GB. `df` shows the shared pool and `quota` shows nothing, so you only find out on `Disk quota exceeded`. Check usage with `du -sh ~/*`. The `uv`/`pip` caches are safe to delete.
- **SLLM (COMS E6998-008, Fall 2026):** each student has a folder at `/insomnia001/depts/edu/COMSE6998_008_2026_3/<uni>`. It doesn't count against the home quota, so put models and datasets there. It sits on a 5TB volume shared by every `edu` course, which was 96% full in Oct 2026 (`df -h` on the folder shows what's left).

## Job
```bash
#!/bin/bash
#SBATCH -A edu
#SBATCH -p short
#SBATCH --qos=free
#SBATCH --gres=gpu:A6000:1
#SBATCH -t 01:00:00
python train.py
```
```bash
rsync -av --exclude .git ./ insomnia:~/proj/
ssh insomnia 'bash -lc "cd ~/proj && sbatch job.sbatch"'
ssh insomnia 'bash -lc "sacct -j <id> --format=JobID,State,Elapsed,NodeList -p"'
ssh insomnia 'bash -lc "srun --jobid=<id> --overlap nvidia-smi"'   # inspect a running job (ssh to compute nodes is blocked)
```

## Gotchas
- Driver versions differ between nodes. Run `nvidia-smi` inside a job and install the matching CUDA build of torch.
- Some idle nodes kill `free` jobs within seconds (seen on `ins091`). Resubmit with `--exclude=<node>`.
- Your jobs can share a node. Derive server ports from `$SLURM_JOB_ID` and never hardcode them.
