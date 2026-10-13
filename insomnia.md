# Insomnia cluster (Columbia Slurm)

- Needs the VPN (`vpn_access.md`). ssh alias `insomnia` → `insomnia.rcs.columbia.edu`, user `<uni>`.
- Login node: Slurm commands and `ls`/`tail` only. Python, pip and downloads go in jobs.
- Non-interactive ssh must wrap: `ssh insomnia 'bash -lc "squeue -u \$USER"'`. Without it you get a DNS-SRV error.
- Use `-A edu -p short --qos=free`. Max 12h, no GPU cap (4 GPUs tested). `edu1` has no GPUs.
- GPU names are case-sensitive: `--gres=gpu:A6000:1`, not `a6000`. List them with `sinfo -p short -o "%G %N"`, and see free GPUs with `scontrol show node <node> | grep TRES`. A6000 has the shortest waits. Avoid H100: busy, and its driver supports only CUDA ≤12.4.
- Home `/insomnia001/home/<uni>` is capped at ~50GB and you only find out on `Disk quota exceeded`. `quota` and `df` don't show it. Clear the `uv`/`pip` caches first.
- SLLM (COMS E6998-008) class folder: `/insomnia001/depts/edu/COMSE6998_008_2026_3/<uni>`. It's outside the home quota, so put models and data there. The volume is shared across courses and nearly full.
- ssh to compute nodes is blocked. Inspect a job with `srun --jobid=<id> --overlap nvidia-smi`.
- Driver versions vary by node, so check `nvidia-smi` in the job. `ins091` kills free jobs, so `--exclude` it. Your jobs can share a node, so derive ports from `$SLURM_JOB_ID`.
