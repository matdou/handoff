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
- Account `-A edu`. GPUs are usually on partition `short` with QOS `free`. Check what's available: `sinfo -p short -o "%G %l %N"`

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
- If a job dies within seconds on one node, add `--exclude=<node>` and resubmit.
- Watch your home quota. Clear the `uv`/`pip` caches first.
- Jobs that start a server shouldn't hardcode a port. Derive it from `$SLURM_JOB_ID`.
