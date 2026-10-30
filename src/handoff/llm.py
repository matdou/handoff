"""Clients for the models in configs/models/. Every component (actor, judge, extractor) talks to its model through
`LLM.chat`, so any component can run on any model. The model config's `backend` picks where the model runs:

- vllm:   served by infra/slurm/serve_and_run.sbatch at $HANDOFF_BASE_URL
- gemini: the Gemini API (OpenAI-compatible endpoint), key from $GEMINI_API_KEY

API keys can also go in a git-ignored .env file at the repo root (see .env.example).
Variables already set in the environment win over .env.
"""

import copy
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from dotenv import load_dotenv
from openai import AsyncOpenAI

from handoff.config import ModelConfig

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


@dataclass
class Backend:
    base_url: str | None  # None: read from $HANDOFF_BASE_URL (set by the serve job)
    key_env: str | None  # env var holding the API key; None: no key needed
    max_retries: int  # retries on 429/5xx, with the client's exponential backoff
    seed: bool  # whether the API accepts a sampling seed (Gemini's OpenAI endpoint rejects it with a 400)


BACKENDS = {
    "vllm": Backend(base_url=None, key_env=None, max_retries=2, seed=True),
    "gemini": Backend(base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                      key_env="GEMINI_API_KEY", max_retries=8, seed=False),
}


@dataclass
class Response:
    text: str
    in_tokens: int
    out_tokens: int
    reasoning_tokens: int
    finish_reason: str  # "length" means the answer was cut off at max_tokens
    latency_s: float

    def tokens(self) -> dict:
        return {"in": self.in_tokens, "out": self.out_tokens, "reasoning": self.reasoning_tokens}


class LLM:
    """One model behind an OpenAI-compatible chat API."""

    def __init__(self, model: ModelConfig):
        load_dotenv(ENV_FILE, override=False)
        self.model = model
        self.backend = BACKENDS[model.backend]
        base_url = self.backend.base_url or os.environ["HANDOFF_BASE_URL"]
        if self.backend.key_env and not os.environ.get(self.backend.key_env):
            raise SystemExit(f"{model.name} uses backend {model.backend}: set ${self.backend.key_env}")
        api_key = os.environ[self.backend.key_env] if self.backend.key_env else "EMPTY"
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=3600, max_retries=self.backend.max_retries)

    def uncapped(self) -> "LLM":
        """The same model and connection with no output cap: the server allows whatever the context has left."""
        llm = copy.copy(self)
        llm.model = self.model.model_copy(update={"max_tokens": None})
        return llm

    async def chat(self, messages: list[dict], seed: int, max_tokens: int | None = None) -> Response:
        start = time.time()
        r = await self.client.chat.completions.create(
            model=self.model.model_id,  # vLLM registers the weights under their HF id, so all their configs share a server
            messages=messages,
            max_tokens=max_tokens or self.model.max_tokens,
            **({"seed": seed} if self.backend.seed else {}),
            extra_body=self.model.sampling,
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


def make_llm(model: ModelConfig) -> LLM:
    return LLM(model)


class Embedder(Protocol):
    def embed(self, texts: list[str], instruction: str | None = None) -> np.ndarray:
        """One unit-length row per text. `instruction` marks the texts as search queries for that purpose."""
        ...


class LocalEmbedder:
    """An embedding model run in this process with sentence-transformers (on the job's GPU, next to vLLM)."""

    def __init__(self, model: ModelConfig):
        from sentence_transformers import SentenceTransformer  # cluster-only dependency (the `serve` extra)

        self.encoder = SentenceTransformer(model.model_id, revision=model.revision, model_kwargs={"dtype": "auto"})

    def embed(self, texts: list[str], instruction: str | None = None) -> np.ndarray:
        prompt = f"Instruct: {instruction}\nQuery:" if instruction else None  # Qwen3-Embedding's query format
        return self.encoder.encode(texts, prompt=prompt, normalize_embeddings=True)


def make_embedder(model: ModelConfig) -> Embedder:
    return LocalEmbedder(model)
