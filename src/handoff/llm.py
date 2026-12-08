"""Clients for the models in configs/models/. Every ReasoningBank component (actor, judge, extractor) calls its model
through `LLM.chat`, so any component can run on any model. The model config's `backend` picks where it runs:

- vllm:   a server started by infra/slurm/serve_and_run.sbatch in the same job (see vllm_url)
- gemini: the Gemini API (OpenAI-compatible endpoint), key from $GEMINI_API_KEY
- vertex: Gemini on Agent Platform (Vertex AI, OpenAI-compatible endpoint), signed in with Application Default Credentials

API keys (and $GOOGLE_CLOUD_PROJECT) can also go in a git-ignored .env file at the repo root (see .env.example).
Variables already set in the environment win over .env.
"""

import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import AsyncOpenAI

from handoff.config import ModelConfig

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


@dataclass
class Backend:
    base_url: str | None  # None: the job's vLLM server for the model (see vllm_url); {project}: see vertex_auth
    key_env: str | None  # env var holding the API key; None: no key needed
    max_retries: int  # retries on 429/5xx, with the client's exponential backoff
    seed: bool  # whether the API accepts a sampling seed (Gemini's OpenAI endpoint rejects it with a 400)


BACKENDS = {
    "vllm": Backend(base_url=None, key_env=None, max_retries=2, seed=True),
    "gemini": Backend(base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                      key_env="GEMINI_API_KEY", max_retries=8, seed=False),
    # Signs in with Application Default Credentials instead of a key (see vertex_auth).
    "vertex": Backend(base_url="https://aiplatform.googleapis.com/v1/projects/{project}/locations/global/endpoints/openapi",
                      key_env=None, max_retries=8, seed=True),
}
EMPTY_REPLY_TRIES = 3  # requests per call while the reply has no message (see LLM.chat)


@dataclass
class Response:
    text: str
    in_tokens: int
    out_tokens: int
    reasoning_tokens: int
    finish_reason: str  # "length" means the answer was cut off at max_tokens
    latency_s: float


def token_counts(responses: list[Response]) -> dict:
    return {"in": sum(r.in_tokens for r in responses), "out": sum(r.out_tokens for r in responses),
            "reasoning": sum(r.reasoning_tokens for r in responses)}


def vllm_url(model: ModelConfig) -> str:
    """URL of the vLLM server for the model's weights. serve_and_run.sbatch starts one server per model it's given and
    lists them in $HANDOFF_VLLM_URLS as "<model_id>=<url> ...", so every config of the same weights shares a server."""
    urls = dict(entry.split("=", 1) for entry in os.environ.get("HANDOFF_VLLM_URLS", "").split())
    if model.model_id not in urls:
        raise SystemExit(f"{model.name}: no vLLM server for {model.model_id} in this job. "
                         "Give its config to serve_and_run.sbatch (several models: student_gemma,teacher_proxy).")
    return urls[model.model_id]


def vertex_auth():
    """The project, extra headers and an async access-token function from Application Default Credentials (made by
    `gcloud auth application-default login`, or a service-account file in $GOOGLE_APPLICATION_CREDENTIALS).
    Tokens expire after an hour, so the client asks for one before each request and it's refreshed when expired.
    The project is $GOOGLE_CLOUD_PROJECT, else the one gcloud or the key file names, else the credentials' quota project
    (the only one left on the cluster, which has no gcloud)."""
    import google.auth
    from google.auth.exceptions import DefaultCredentialsError
    from google.auth.transport.requests import Request

    try:
        credentials, project = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    except DefaultCredentialsError as e:
        raise SystemExit(f"backend vertex needs Application Default Credentials (see docs/GEMINI.md): {e}")
    quota_project = getattr(credentials, "quota_project_id", None)
    project = project or quota_project
    if not project:
        raise SystemExit("backend vertex: set $GOOGLE_CLOUD_PROJECT to the project that pays for the requests")
    # User credentials bill their quota project, named in this header (google-auth's own transports add it the same way).
    headers = {"x-goog-user-project": quota_project} if quota_project else {}

    async def token() -> str:
        if not credentials.valid:  # synchronous on purpose: concurrent requests then share one refresh (once an hour)
            credentials.refresh(Request())
        return credentials.token

    return project, headers, token


def make_client(model: ModelConfig) -> AsyncOpenAI:
    load_dotenv(ENV_FILE, override=False)
    backend = BACKENDS[model.backend]
    if model.backend == "vertex":
        project, headers, token = vertex_auth()
        return AsyncOpenAI(base_url=backend.base_url.format(project=project), api_key=token, timeout=3600,
                           max_retries=backend.max_retries, default_headers=headers)
    base_url = backend.base_url or vllm_url(model)
    if backend.key_env and not os.environ.get(backend.key_env):
        raise SystemExit(f"{model.name} uses backend {model.backend}: set ${backend.key_env}")
    api_key = os.environ[backend.key_env] if backend.key_env else "EMPTY"
    return AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=3600, max_retries=backend.max_retries)


@dataclass
class LLM:
    """A model config with its client."""

    model: ModelConfig
    client: AsyncOpenAI

    async def chat(self, messages: list[dict], seed: int, max_tokens: int | None = None) -> Response:
        """`max_tokens` replaces the model's own output cap for this call."""
        backend = BACKENDS[self.model.backend]
        start = time.time()
        # Agent Platform sometimes answers with a choice that has no message (an empty candidate). Ask again, with
        # another seed (the same one could give the same empty reply); if it stays empty, the reply is empty text, so
        # that task fails instead of the run.
        for attempt in range(EMPTY_REPLY_TRIES):
            r = await self.client.chat.completions.create(
                model=self.model.model_id,  # vLLM registers the weights under their HF id, so all their configs share a server
                messages=messages,
                max_tokens=max_tokens or self.model.max_tokens,
                **({"seed": seed + attempt} if backend.seed else {}),
                extra_body=self.model.sampling,
            )
            if r.choices and r.choices[0].message is not None:
                break
            print(f"{self.model.name}: reply without a message (finish_reason "
                  f"{r.choices[0].finish_reason if r.choices else None}), asking again")
        if not (r.choices and r.choices[0].message is not None):
            spent = (r.usage.total_tokens - r.usage.prompt_tokens) if r.usage else 0  # thinking, with no answer
            return Response(text="", in_tokens=r.usage.prompt_tokens if r.usage else 0, out_tokens=spent,
                            reasoning_tokens=spent, latency_s=round(time.time() - start, 2),
                            finish_reason=(r.choices[0].finish_reason if r.choices else None) or "empty")
        message = r.choices[0].message
        details = r.usage.completion_tokens_details
        # Gemini leaves thinking out of completion_tokens and only counts it in total_tokens (0 for vLLM).
        completion = r.usage.completion_tokens or 0  # Agent Platform sometimes leaves it out
        hidden = r.usage.total_tokens - r.usage.prompt_tokens - completion
        reported = (details.reasoning_tokens or 0) if details else 0
        return Response(
            text=message.content or "",
            in_tokens=r.usage.prompt_tokens,
            out_tokens=completion + hidden,
            reasoning_tokens=reported or hidden,  # never both: that would count the same thinking twice
            finish_reason=r.choices[0].finish_reason,
            latency_s=round(time.time() - start, 2),
        )


def make_llm(model: ModelConfig) -> LLM:
    """Where a config becomes a client: the backend in the config decides which API it calls."""
    return LLM(model, make_client(model))


class Embedder:
    """An embedding model run in this process with sentence-transformers (on the job's GPU, next to vLLM)."""

    def __init__(self, model: ModelConfig):
        from sentence_transformers import SentenceTransformer  # cluster-only dependency (the `serve` extra)

        self.encoder = SentenceTransformer(model.model_id, revision=model.revision, model_kwargs={"dtype": "auto"})

    def embed(self, texts: list[str], instruction: str | None = None) -> np.ndarray:
        """One unit-length row per text. `instruction` marks the texts as search queries for that purpose."""
        prompt = f"Instruct: {instruction}\nQuery:" if instruction else None  # Qwen3-Embedding's query format
        return self.encoder.encode(texts, prompt=prompt, normalize_embeddings=True)
