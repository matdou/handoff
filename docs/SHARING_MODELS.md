# The problem and the fix

The problem:
- The shared class volume (`/insomnia001/depts/edu/COMSE6998_008_2026_3`) fills up: on Nov 1, 2026, `df -h` showed 2.5 GB free out of 5 TB (it had space again by Nov 6). Then you can't download the models (~40 GB) into your own class folder. Check first with `df -h <your class folder>`: if there's room, the normal setup in [INSOMNIA.md](INSOMNIA.md) is simpler.

The fix:
- **Models:** read them from a teammate who already downloaded them, through a link. Nothing is copied.
- **Everything else** (Python environment, results, caches, ~15 GB): put it in your home folder. It has its own ~50 GB quota, separate from the class volume.
- **Code:** you keep your own code checkout and your own environment. Only the model files are shared.

## Steps

Run everything on Insomnia, after connecting to the Columbia VPN and running `ssh insomnia`. Replace `<tm>` with the UNI of the teammate who has the models.

### 0. Get the latest code
```bash
cd ~/handoff
git fetch && git checkout master && git pull
```

### 1. Check that you can read the teammate's models
```bash
TM=/insomnia001/depts/edu/COMSE6998_008_2026_3/<tm>/hf
ls $TM/hub/models--google--gemma-4-E4B-it/snapshots                 # ee0ef6023621cff504d758262d4e04895a5af4a2
ls $TM/hub/models--google--gemma-4-31B-it-qat-w4a16-ct/snapshots    # 52f3f65bc7a02d555763bc923bd1d9094898219d
ls $TM/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots             # 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3
head -c 100 $TM/hub/models--google--gemma-4-31B-it-qat-w4a16-ct/snapshots/*/config.json; echo
```
This confirms your teammate has all three models at the exact revisions the configs pin, and that you can open the files.
- **If you get `Permission denied`:** ask them to run `chmod -R g+rX` on their `hf` folder. That gives read access to the class group (`somedu`) only, which is usually already the case.

### 2. Link the models into your home
```bash
mkdir -p ~/handoff_root
ln -s $TM ~/handoff_root/hf
ls ~/handoff_root/hf/hub | grep -i gemma     # should list both Gemma models
```
This makes `~/handoff_root/hf` a shortcut to your teammate's models, so your jobs find them there without copying anything. `~/handoff_root` becomes the folder for all your project data.

Then copy the teammate's DDXPlus dataset cache (a few MB) into your home:
```bash
ls $TM/datasets | grep -i stream_bench          # should show appier-ai-research___stream_bench
mkdir -p ~/handoff_root/hf_datasets
cp -r $TM/datasets/appier-ai-research___stream_bench ~/handoff_root/hf_datasets/
du -sh ~/handoff_root/hf_datasets
```
DDXPlus loads with Hugging Face `datasets`, which creates a lock file in its cache even when only reading. Through the link, that cache would be the teammate's folder, where you can't write, so the run fails with `PermissionError: ... hf/datasets/...lock`. A copy in your home avoids this. BFCL doesn't need it: its data ships with the `bfcl-eval` package.
- **If `ls` shows nothing:** the teammate never loaded DDXPlus, so there's no cache to copy.

### 3. Build your Python environment (one job, ~30–60 min)
```bash
cd ~/handoff
export HANDOFF_ROOT=$HOME/handoff_root
source infra/env.sh
sbatch -J handoff_setup -c 4 --mem=16G -t 1:30:00 --wrap '
set -e; source infra/env.sh
if ! command -v uv >/dev/null; then mkdir -p $HANDOFF_ROOT/bin; curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=$HANDOFF_ROOT/bin UV_NO_MODIFY_PATH=1 sh; fi
uv sync --extra serve
uv cache clean
HF_HUB_OFFLINE=1 uv run python -c "import torch, vllm, sentence_transformers; print(\"torch\", torch.__version__, \"vllm\", vllm.__version__)"'
```
A cluster job installs Python, vLLM and the project's libraries into `~/handoff_root`. We use this instead of `infra/slurm/setup.sbatch`, because that script would try to download models, and there's no room for them.

### 4. Check that setup worked
```bash
squeue -u $USER                    # the job disappears from the list when it's done
cd ~/handoff
tail -5 slurm-<jobid>.out          # should end with: torch ... vllm ...
du -sh ~                           # expect ~10–15 GB
```
This confirms the environment installed correctly and shows how much of your home quota it used. If the log shows an error, look at `tail -20 slurm-<jobid>.out`.

### 5. Start every session like this (before any `sbatch`)
```bash
cd ~/handoff
unset HANDOFF_RESULTS VLLM_CACHE_ROOT
export HANDOFF_ROOT=$HOME/handoff_root HF_HUB_OFFLINE=1
export HF_DATASETS_CACHE=$HOME/handoff_root/hf_datasets
export HANDOFF_MIND2WEB_CACHE=$HOME/handoff_root/mind2web
source infra/env.sh
echo $HANDOFF_RESULTS $VLLM_CACHE_ROOT $HF_DATASETS_CACHE   # all three must start with /insomnia001/home/<uni>/handoff_root
```
- `HANDOFF_ROOT` points every path (environment, models, results, caches) at your home instead of the full class folder.
- `HF_HUB_OFFLINE=1` makes jobs only read models, never download or write them.
- `HF_DATASETS_CACHE` points the dataset cache at your copy from step 2 instead of the teammate's folder.
- `HANDOFF_MIND2WEB_CACHE` keeps the Mind2Web data (~800 MB, downloaded once, see the README) in your home.
- `unset` clears old values: `infra/env.sh` keeps a `HANDOFF_RESULTS` or `VLLM_CACHE_ROOT` that's already set. If you sourced it earlier in the same shell, before the `export` line, results and the vLLM cache would still go to the full class folder.
- Do this in every new shell, or jobs will look in the wrong place. If the `echo` line prints a class-folder path, don't submit.

### 6. Smoke test (6 tasks per benchmark, up to ~1 h)
```bash
for B in ddxplus bfcl; do
sbatch -t 2:00:00 --gres=gpu:A6000:2 --exclude=ins082,ins091 infra/slurm/serve_and_run.sbatch student_gemma_think,teacher_proxy \
  uv run --no-sync python -m handoff.run --condition q1_frozen --student student_gemma_think --teacher teacher_proxy --benchmark $B --limit 6
done
```
This is a short Q1 run: the teacher learns on 3 tasks, then the student answers the next 3 using the teacher's memory. It needs two GPUs, one for each model. It checks that everything works and shows how long the full runs will take. Each `slurm-<jobid>.out` should end with `done: accuracy ..., first half ..., second half ...`.

## Is this safe?

Yes. None of these steps deletes or changes your teammate's files, or anything you care about.
- **The link (`ln -s`)** is only a pointer: it doesn't copy, move or change the teammate's models.
- **Jobs only read models.** With `HF_HUB_OFFLINE=1`, nothing is ever downloaded into or written to the teammate's folder. `chmod g+rX` gives read access only, so you couldn't write there anyway.
- **Everything you create stays in your own home:**
  - `~/handoff_root/venv`: the Python environment
  - `~/handoff_root/results`: the run results
  - `~/handoff_root/vllm_cache`: vLLM's compile cache
  - `~/handoff_root/hf_datasets`: your copy of the DDXPlus dataset cache (`cp` only reads the teammate's files)
  - `~/handoff/slurm-*.out`: job logs
- **The only deletions:**
  - `uv cache clean` removes temporary install downloads in `~/handoff_root/uv_cache`.
  - `uv sync` removes unused packages, but only from your own environment.
- **Resuming a run** keeps every finished row. It only drops a half-written last line from a job that was killed.
- **If you forget step 5**, jobs fall back to the full class folder and fail with "Disk quota exceeded". They still delete nothing.

**Two cautions:**
- **To remove the link, run exactly `rm ~/handoff_root/hf`.** Never `rm -rf ~/handoff_root/hf/` with a trailing slash: that follows the link and could delete the teammate's models.
- **Watch your home quota** (~50 GB) with `du -sh ~`. Results and the vLLM cache grow over time.