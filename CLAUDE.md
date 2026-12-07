# handoff

Code of the paper on memory-aware cascading and test-time distillation (Scaling LLMs, Columbia, Fall 2026). Package `handoff` (src layout, uv, Python 3.11+). All settings live in YAML under `configs/`. The paper's models all run on the cluster: no API key is needed. A Gemini teacher on Agent Platform (`backend: vertex`) signs in with Application Default Credentials (docs/GEMINI.md); `GOOGLE_CLOUD_PROJECT` can go in a git-ignored `.env` (template: `.env.example`).

Run tests: `uv run pytest`

@docs/INSOMNIA.md
@docs/VPN.md
