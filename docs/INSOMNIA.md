# Insomnia cluster (Columbia Slurm)

- Needs the VPN (`docs/VPN.md`). ssh alias `insomnia` → `insomnia.rcs.columbia.edu`, user `<uni>`.
- Login node: Slurm commands and `ls`/`tail` only. Python, pip and downloads go in jobs.
- Non-interactive ssh must wrap: `ssh insomnia 'bash -lc "squeue -u \$USER"'`. Without it you get a DNS-SRV error.
- Use `-A edu -p short --qos=free`. Max 12h, no GPU cap (4 GPUs tested). `edu1` has no GPUs.
- Jobs over 12h: `-p burst --qos=burst` (same GPUs, max 14 days; often starts sooner than `short`, so it's worth trying for shorter jobs too). There are no A100s on Insomnia (Oct 2026).
- GPU names are case-sensitive: `--gres=gpu:A6000:1`, not `a6000`. List them with `sinfo -p short -o "%G %N"`, and see free GPUs with `scontrol show node <node> | grep TRES`. A6000 has the shortest waits. Avoid H100: busy, and its driver supports only CUDA ≤12.4.
- Home `/insomnia001/home/<uni>` is capped at ~50GB and you only find out on `Disk quota exceeded`. `quota` and `df` don't show it. Clear the `uv`/`pip` caches first.
- SLLM (COMS E6998-008) class folder: `/insomnia001/depts/edu/COMSE6998_008_2026_3/<uni>`. It's outside the home quota, so put models and data there. The volume is shared across courses and often full: check with `df -h <class folder>` (`df /insomnia001` shows a different, much larger filesystem); when it fills up, jobs fail with "Disk quota exceeded" when vLLM writes its log or compile cache. Then submit with `HANDOFF_RESULTS=~/results VLLM_CACHE_ROOT=~/vllm_cache HF_HUB_OFFLINE=1 sbatch ...` so the job writes to your home instead. Files there are readable by the `somedu` group, so teammates can use your downloaded models without a copy: `HF_HUB_CACHE=/insomnia001/depts/edu/COMSE6998_008_2026_3/<owner_uni>/hf/hub HF_HUB_OFFLINE=1 sbatch ...` (offline, so nothing is written to the owner's cache).
- ssh to compute nodes is blocked. Inspect a job with `srun --jobid=<id> --overlap nvidia-smi`.
- Driver versions vary by node, so check `nvidia-smi` in the job. `ins091` kills free jobs and `ins082` gave "CUDA unknown error" (Oct 2026): `--exclude` them. Your jobs can share a node, so derive ports from `$SLURM_JOB_ID`.
- Compute nodes reach the internet (HF, PyPI, Gemini API all OK), so the teacher can be called from inside jobs.
- `free` jobs have the lowest priority. Ask for the shortest `-t` that fits: a 1h job starts hours sooner than a 12h one.
- Setup: `source infra/env.sh && sbatch infra/slurm/setup.sbatch` (~1h the first time). Serve and run: `sbatch -t <time> infra/slurm/serve_and_run.sbatch <model_config>[,<model_config>] [cmd]`: one server, on its own GPU, per model (ask for 2 GPUs with `--gres=gpu:A6000:2`); configs of the same weights (`student_gemma`, `student_gemma_think`) share a server. vLLM starts in ~6 min on a warm node, but can take 30–40+ min on a node with cold caches or when many jobs start at once (they all read the model from the shared storage). The script waits up to 60 min for vLLM, so leave room for that in `-t`.
- The venv in the class folder is shared by all your checkouts: jobs run the code and configs of the checkout that last ran setup, so submit from that one or rerun setup from the new one first.
- Jobs run fully on the cluster: the laptop is only for syncing code and submitting. Submit, then check back later; no tight polling.
