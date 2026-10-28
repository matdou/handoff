# Gemini API key (teacher models)

The teachers (`teacher_flash_38`, `teacher_flash_36`) call the Gemini API with an API key. Usage is paid from the class GCP credits. Each person makes their own key, so usage goes to their own billing.

You pay per request. Having a key, a service account or an enabled API costs nothing.

## 1. Credits and project

1. Redeem the credits using the GCP coupon code provided by the instructor while signed in to your Google account. This creates a billing account ("Billing Account for Education"). Check it at [console.cloud.google.com](https://console.cloud.google.com) → **Billing**.
2. Create a project, e.g. `handoff` (project picker at the top → **New Project**). Link it to the billing account with the credits.

## 2. Enable the Gemini API

**APIs & Services → Library** → search **Gemini API** → **Enable**. Its service name is `generativelanguage.googleapis.com`. Do **NOT** pick these instead:
- **Gemini for Google Cloud API**: the console's coding assistant.
- **Vertex AI API**: a different route to Gemini that the code doesn't use.

If a screen offers to enable a long list of APIs (Agent Platform, Agent Registry, App Hub, ...), click **Cancel**. That list is for the agent products, not the Gemini API.

## 3. Create the key

AI Studio (aistudio.google.com) is turned off for Columbia accounts ("you do not have access to AI Studio"), so create the key in Cloud Console.

1. **APIs & Services → Credentials → + Create credentials → API key.** (If you land on a wizard asking "What data will you be accessing?" User data / Application data, cancel it, because that is a help wizard.)
2. In the **Create API key** form:
   - **Name:** `handoff-gemini-api-key`
   - **API restrictions:** **Gemini API**
   - **Service account:** Google requires Gemini keys to be bound to one. Create one named `handoff-gemini-service-account`, click **Create and continue**, skip **Permissions** (no role needed), skip **Principals with access**, then click **Done**. Select it back in the key form.
   - **Application restrictions:** **None**.
3. **Create** and copy the key.

## 4. Budget alerts

The code has no spending cap, so set alerts. **Billing → Budgets & alerts → Create budget:**
- **Projects:** `handoff`. 
- **Time range:** Monthly.
- **Amount:** e.g. $50, with thresholds at 20/40/60/80/100% (**Actual**), so you get an email for every $10.

## 5. Give the key to the code

```bash
cp .env.example .env    # then fill in GEMINI_API_KEY=...
```
`.env` is git-ignored and never leaves your laptop. A `GEMINI_API_KEY` already set in your shell overrides it. If the key ever leaks, delete it under **Credentials** and make a new one.

## 6. Run

On the laptop (no GPU or cluster needed):
```bash
uv sync
export HANDOFF_RESULTS="$PWD/results"
uv run python -m handoff.run --condition no_memory_teacher --teacher teacher_flash_38 --benchmark math500 --limit 1
```
Swap `--teacher teacher_flash_36` or `--benchmark ddxplus` as needed. Drop `--limit` for the full stream. Results land in `results/<run>/items.jsonl`.

On the cluster, don't copy `.env` there. Set the key in your cluster shell just before submitting (sbatch passes it to the job). `read -s` keeps it off the screen and out of your shell history:
```bash
source infra/env.sh && read -rsp 'Gemini API key: ' GEMINI_API_KEY && export GEMINI_API_KEY
sbatch infra/slurm/run_api.sbatch uv run --no-sync python -m handoff.run --condition no_memory_teacher --teacher teacher_flash_38 --benchmark math500
```
