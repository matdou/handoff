"""Clients for the models in configs/models/. Every ReasoningBank component (actor, judge, extractor) talks to its
model through `LLM.chat`, so any component can run on any model."""

import os
import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from openai import AsyncOpenAI

from handoff.config import ModelConfig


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


class LLM(Protocol):
    model: ModelConfig

    async def chat(self, messages: list[dict], seed: int, max_tokens: int | None = None) -> Response: ...


class VLLMClient:
    """A model served by vLLM (OpenAI-compatible API at $HANDOFF_BASE_URL)."""

    def __init__(self, model: ModelConfig):
        self.model = model
        self.client = AsyncOpenAI(base_url=os.environ["HANDOFF_BASE_URL"], api_key="EMPTY", timeout=3600)

    async def chat(self, messages: list[dict], seed: int, max_tokens: int | None = None) -> Response:
        start = time.time()
        r = await self.client.chat.completions.create(
            model=self.model.model_id,  # the server registers the weights under their HF id, so all their configs share it
            messages=messages,
            max_tokens=max_tokens or self.model.max_tokens,
            seed=seed,
            extra_body=self.model.sampling,
        )
        message = r.choices[0].message
        details = r.usage.completion_tokens_details
        return Response(
            text=message.content or "",
            in_tokens=r.usage.prompt_tokens,
            out_tokens=r.usage.completion_tokens,
            reasoning_tokens=(details.reasoning_tokens or 0) if details else 0,
            finish_reason=r.choices[0].finish_reason,
            latency_s=round(time.time() - start, 2),
        )


def make_llm(model: ModelConfig) -> LLM:
    """Where a config becomes a client: an API backend (e.g. Gemini, with its key from an env var) plugs in here."""
    return VLLMClient(model)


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
