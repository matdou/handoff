# handoff

Experiment harness for teacher-to-student memory handoff (Scaling LLMs, Columbia, Fall 2026). The students (Gemma 4 E4B, Qwen3.5-9B) run with vLLM on Columbia's Insomnia cluster.

## Getting started

1. **VPN.** Connect to the Columbia VPN: see [docs/VPN.md](docs/VPN.md).
2. **SSH.** Add this to `~/.ssh/config`, then check that `ssh insomnia` logs you in:
   ```
   Host insomnia
       HostName insomnia.rcs.columbia.edu
       User <uni>
   ```
3. **Get the code onto the cluster** (in your home, which is fine for code):
   ```bash
   ssh insomnia
   git clone https://github.com/matdou/handoff.git ~/handoff
   ```
   The repo is private: when git asks for a password, use a GitHub [personal access token](https://github.com/settings/tokens) (or add an SSH key from Insomnia to your GitHub account and clone with `git@github.com:matdou/handoff.git`).
4. **One-time setup** (~1h): installs uv, the Python environment and both models into your class folder (`/insomnia001/depts/edu/COMSE6998_008_2026_3/<uni>`, ~45GB). Your home has a ~50GB quota, so nothing big goes there.
   ```bash
   cd ~/handoff && source infra/env.sh
   sbatch infra/slurm/setup.sbatch
   ```
5. **Run a baseline**, e.g. Qwen on MATH-500:
   ```bash
   source infra/env.sh
   sbatch -t 4:00:00 infra/slurm/serve_and_run.sbatch student_qwen \
     uv run --no-sync python -m handoff.run --condition no_memory_student --model student_qwen --benchmark math500
   ```
   Check on it with `squeue -u $USER`. Results land in `$HANDOFF_RESULTS/<run>/items.jsonl` (one row per task). If a job stops, submitting the same command again resumes it.

Jobs run entirely on the cluster, so you can close your laptop once they're submitted.

## More

- [docs/INSOMNIA.md](docs/INSOMNIA.md): cluster rules and gotchas (account, GPUs, storage, bad nodes).
- [docs/GEMINI.md](docs/GEMINI.md): Gemini API key setup and running the teacher models.
- [docs/WEEK1.md](docs/WEEK1.md): baseline results so far.
- Summary table and plots from runs: `uv run python -m handoff.analysis <results_dir> --out plots` (copy `$HANDOFF_RESULTS` locally first).
- Tests (no GPU needed): `uv run pytest`.
