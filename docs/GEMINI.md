# Gemini on Agent Platform (a teacher on Vertex AI)

`backend: vertex` (e.g. `teacher_flash_38_vertex`) calls Gemini through Agent Platform (Vertex AI, `aiplatform.googleapis.com`) and signs in with Application Default Credentials (ADC), not an API key. The paper's runs don't use it: their models all run with vLLM on the cluster. Usage is paid from the class GCP credits, by your own project's billing account. You pay per request; having credentials or an enabled API costs nothing.

## 1. Credits and project

1. Redeem the credits using the GCP coupon code provided by the instructor while signed in to your Google account. This creates a billing account ("Billing Account for Education"). Check it at [console.cloud.google.com](https://console.cloud.google.com) → **Billing**.
2. Create a project, e.g. `handoff` (project picker at the top → **New Project**). Link it to the billing account with the credits.

## 2. Budget alerts

The code has no spending cap, so set alerts. **Billing → Budgets & alerts → Create budget:**
- **Projects:** `handoff`.
- **Time range:** Monthly.
- **Amount:** e.g. $50, with thresholds at 20/40/60/80/100% (**Actual**), so you get an email for every $10.

## 3. Credentials

1. On the laptop, in your own terminal (it asks for the project ID and opens a browser to sign in):
   ```bash
   bash <(curl -sSL https://storage.googleapis.com/cloud-samples-data/adc/setup_adc.sh)
   ```
   It installs gcloud if needed, saves your credentials to `~/.config/gcloud/application_default_credentials.json` with the project as their quota project, enables the Agent Platform API and sends a test request. It should end with "SUCCESS".
2. Copy the credentials to the same path on Insomnia, readable only by you (they sign in as your Google account, so treat them like a password):
   ```bash
   ssh insomnia 'mkdir -p ~/.config/gcloud && chmod 700 ~/.config/gcloud'
   scp ~/.config/gcloud/application_default_credentials.json insomnia:.config/gcloud/
   ssh insomnia 'chmod 600 ~/.config/gcloud/application_default_credentials.json'
   ```
   The cluster has no gcloud; the code reads the file and takes the project from it. To use another project, set `GOOGLE_CLOUD_PROJECT` (in the shell, or in a git-ignored `.env` at the repo root: see `.env.example`).

If your account's sign-in expires (e.g. a reauthentication policy), requests fail until you rerun step 1 and copy the file again; a stopped run resumes when resubmitted.

## 4. Run

On the laptop (no GPU or cluster needed):
```bash
uv sync
export HANDOFF_RESULTS="$PWD/results"
uv run python -m handoff.run --condition no_memory_teacher --teacher teacher_flash_38_vertex --benchmark ddxplus --limit 1
```
Drop `--limit` for the full stream. Results land in `results/<run>/items.jsonl`.

On the cluster, a run with no vLLM model needs no GPU:
```bash
source infra/env.sh
sbatch infra/slurm/run_api.sbatch uv run --no-sync python -m handoff.run --condition no_memory_teacher --teacher teacher_flash_38_vertex --benchmark ddxplus
```
A run with the student on vLLM and this teacher goes through `serve_and_run.sbatch` with the student's config only (one GPU).
