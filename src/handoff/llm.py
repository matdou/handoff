"""Call a model through an OpenAI-compatible chat API. The model config's `backend` picks where:

- vllm:   a student served by infra/slurm/serve_and_run.sbatch at $HANDOFF_BASE_URL
- gemini: the Gemini API (OpenAI-compatible endpoint), key from $GEMINI_API_KEY

API keys can also go in a git-ignored .env file at the repo root (see .env.example).
Variables already set in the environment win over .env.
"""

import os
import time
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

from handoff.config import ModelConfig

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


@dataclass
class Backend:
    base_url: str | None  # None: read from $HANDOFF_BASE_URL (set by the serve job)
    key_env: str | None  # env var holding the API key; None: no key needed
    max_retries: int  # retries on 429/5xx, with the client's exponential backoff
    served_name: bool  # True: call the model by its config name (vLLM --served-model-name), else by model_id
    seed: bool  # whether the API accepts a sampling seed (Gemini's OpenAI endpoint rejects it with a 400)


BACKENDS = {
    "vllm": Backend(base_url=None, key_env=None, max_retries=2, served_name=True, seed=True),
    "gemini": Backend(base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                      key_env="GEMINI_API_KEY", max_retries=8, served_name=False, seed=False),
}


@dataclass
class Response:
    text: str
    in_tokens: int
    out_tokens: int
    reasoning_tokens: int
    finish_reason: str  # "length" means the answer was cut off at max_tokens
    latency_s: float


def make_client(model: ModelConfig) -> AsyncOpenAI:
    load_dotenv(ENV_FILE, override=False)
    backend = BACKENDS[model.backend]
    base_url = backend.base_url or os.environ["HANDOFF_BASE_URL"]
    if backend.key_env and not os.environ.get(backend.key_env):
        raise SystemExit(f"{model.name} uses backend {model.backend}: set ${backend.key_env}")
    api_key = os.environ[backend.key_env] if backend.key_env else "EMPTY"
    return AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=3600, max_retries=backend.max_retries)


async def chat(client: AsyncOpenAI, model: ModelConfig, messages: list[dict], seed: int) -> Response:
    backend = BACKENDS[model.backend]
    start = time.time()
    r = await client.chat.completions.create(
        model=model.name if backend.served_name else model.model_id,
        messages=messages,
        max_tokens=model.max_tokens,
        **({"seed": seed} if backend.seed else {}),
        extra_body=model.sampling,
    )
    message = r.choices[0].message
    details = r.usage.completion_tokens_details
    # Gemini leaves thinking out of completion_tokens and only counts it in total_tokens (0 for vLLM).
    hidden = r.usage.total_tokens - r.usage.prompt_tokens - r.usage.completion_tokens
    reported = (details.reasoning_tokens or 0) if details else 0
    return Response(
        text=message.content or "",
        in_tokens=r.usage.prompt_tokens,
        out_tokens=r.usage.completion_tokens + hidden,
        reasoning_tokens=reported or hidden,  # never both: that would count the same thinking twice
        finish_reason=r.choices[0].finish_reason,
        latency_s=round(time.time() - start, 2),
    )
