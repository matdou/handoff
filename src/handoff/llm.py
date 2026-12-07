"""Clients for the models in configs/models/. Every ReasoningBank component (actor, judge, extractor) calls its model
through `LLM.chat`, so any component can run on any model. The model config's `backend` picks where it runs:

- vllm:   a server started by infra/slurm/serve_and_run.sbatch in the same job (see vllm_url): the paper's models
- vertex: Gemini on Agent Platform (Vertex AI, OpenAI-compatible endpoint), signed in with Application Default Credentials
          (see vertex_auth); $GOOGLE_CLOUD_PROJECT can also go in a git-ignored .env file at the repo root

The embedder and the reranker run in the run's own process.
"""

import os
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import AsyncOpenAI

from handoff.config import ModelConfig

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
VERTEX_URL = "https://aiplatform.googleapis.com/v1/projects/{project}/locations/global/endpoints/openapi"
EMPTY_REPLY_TRIES = 3  # requests per call while the reply has no message (see LLM.chat)


@dataclass
class Response:
    text: str
    in_tokens: int
    out_tokens: int
    reasoning_tokens: int
    finish_reason: str  # "length" means the answer was cut off at max_tokens
    latency_s: float
    # Asked with logprobs (LLM.logprobs): the sum of the tokens' log-probabilities and their number, for the answer's
    # tokens and for every output token, and whether the answer was found among them (see answer_logprobs).
    logprob: dict | None = None


def token_counts(responses: list[Response]) -> dict:
    return {"in": sum(r.in_tokens for r in responses), "out": sum(r.out_tokens for r in responses),
            "reasoning": sum(r.reasoning_tokens for r in responses)}


def answer_logprobs(tokens: list[tuple[str, float]], answer: str) -> tuple[list[float], bool]:
    """Of an output's tokens with their log-probabilities, those of the tokens that spell `answer`, the end of the
    output: with thinking on, a server also returns the thinking's tokens, before them. Found on the text, spaces
    aside; a token after the answer (an end-of-turn marker) is left out. When the answer is not found at the end,
    every token's, and False."""
    squash = lambda text: "".join(text.replace("\u2581", " ").split())  # U+2581: SentencePiece's mark for a space
    want, tail = squash(answer), ""
    for start in range(len(tokens) - 1, -1, -1):
        tail = squash(tokens[start][0]) + tail
        if want and want in tail:
            end = len(tokens)
            while end - 1 > start and want in squash("".join(token for token, _ in tokens[start:end - 1])):
                end -= 1
            return [logprob for _, logprob in tokens[start:end]], True
        if len(tail) > len(want) + 500:  # the answer is not the end of the output
            break
    return [logprob for _, logprob in tokens], False


def vllm_url(model: ModelConfig) -> str:
    """URL of the vLLM server for the model's weights. serve_and_run.sbatch starts one server per model it's given and
    lists them in $HANDOFF_VLLM_URLS as "<model_id>=<url> ...", so every config of the same weights shares a server."""
    urls = dict(entry.split("=", 1) for entry in os.environ.get("HANDOFF_VLLM_URLS", "").split())
    if model.model_id not in urls:
        raise SystemExit(f"{model.name}: no vLLM server for {model.model_id} in this job. "
                         "Give its config to serve_and_run.sbatch (several models: student_gemma_think,teacher_proxy).")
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


@dataclass
class LLM:
    """A model config with its client."""

    model: ModelConfig
    client: AsyncOpenAI
    logprobs: bool = False  # also ask for the output tokens' log-probabilities (Response.logprob)

    async def chat(self, messages: list[dict], seed: int, max_tokens: int | None = None) -> Response:
        """`max_tokens` replaces the model's own output cap for this call."""
        start = time.time()
        # Agent Platform (Google's endpoint for Gemini) sometimes answers with a choice that has no message (an empty
        # candidate). Ask again, with another seed (the same one could give the same empty reply); if it stays empty,
        # the reply is empty text, so that task fails instead of the run. A vLLM reply has a message: one request.
        for attempt in range(EMPTY_REPLY_TRIES):
            r = await self.client.chat.completions.create(
                model=self.model.model_id,  # vLLM registers the weights under their HF id, so all their configs share a server
                messages=messages,
                max_tokens=max_tokens or self.model.max_tokens,
                seed=seed + attempt,
                **({"logprobs": True} if self.logprobs else {}),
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
        logprob = None
        if self.logprobs:
            returned = r.choices[0].logprobs
            if not (returned and returned.content):  # a run that reads them stops, rather than go on without
                raise SystemExit(f"{self.model.name}: the server returned no log-probabilities")
            tokens = [(t.token, t.logprob) for t in returned.content]
            answer, found = answer_logprobs(tokens, message.content or "")
            logprob = {"answer": [sum(answer), len(answer)], "output": [sum(lp for _, lp in tokens), len(tokens)],
                       "found": found}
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
            logprob=logprob,
        )


def make_llm(model: ModelConfig) -> LLM:
    """Where a config becomes a client: the backend in the config decides which API it calls."""
    if model.backend == "vertex":
        load_dotenv(ENV_FILE, override=False)  # variables already set in the environment win over .env
        project, headers, token = vertex_auth()
        return LLM(model, AsyncOpenAI(base_url=VERTEX_URL.format(project=project), api_key=token, timeout=3600,
                                      max_retries=8, default_headers=headers))
    return LLM(model, AsyncOpenAI(base_url=vllm_url(model), api_key="EMPTY", timeout=3600, max_retries=2))


class Embedder:
    """An embedding model run in this process with sentence-transformers (on the job's GPU, next to vLLM)."""

    def __init__(self, model: ModelConfig):
        from sentence_transformers import SentenceTransformer  # cluster-only dependency (the `serve` extra)

        self.encoder = SentenceTransformer(model.model_id, revision=model.revision, model_kwargs={"dtype": "auto"})

    def embed(self, texts: list[str], instruction: str | None = None) -> np.ndarray:
        """One unit-length row per text. `instruction` marks the texts as search queries for that purpose."""
        prompt = f"Instruct: {instruction}\nQuery:" if instruction else None  # Qwen3-Embedding's query format
        return self.encoder.encode(texts, prompt=prompt, normalize_embeddings=True)


class SavedEmbedder:
    """Embeddings made beforehand by `python -m handoff.embed`, one file per benchmark and embedder, read instead of
    loading the model: every run of a benchmark gets the same vectors, and a large embedder never shares a GPU with
    vLLM. The file holds every task's text as it was embedded, plain and with the query instruction."""

    def __init__(self, path: Path, model: ModelConfig):
        saved = np.load(path)
        if (str(saved["model_id"]), str(saved["revision"])) != (model.model_id, str(model.revision)):
            raise SystemExit(f"{path} was made with {saved['model_id']} at {saved['revision']}, not {model.model_id} at {model.revision}")
        self.instruction = str(saved["instruction"])
        self.rows = {text: i for i, text in enumerate(saved["texts"].tolist())}
        self.keys, self.queries = saved["keys"], saved["queries"]

    def embed(self, texts: list[str], instruction: str | None = None) -> np.ndarray:
        if instruction is not None and instruction != self.instruction:
            raise SystemExit(f"the saved queries were embedded with another instruction: {self.instruction!r}")
        vectors = self.keys if instruction is None else self.queries
        return vectors[[self.rows[text] for text in texts]]


class Reranker:
    """Qwen3-Reranker run in this process with transformers, in full float32: the probability that a document meets
    an instruction for a query, read from the scores of "yes" and "no" at the last position, in the model card's frame."""

    PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct '
              'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    MAX_LENGTH = 8192  # tokens, the frame included; a longer pair loses the end of its document

    def __init__(self, model: ModelConfig):
        import torch  # cluster-only dependencies (the `serve` extra)
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.integrations import sdpa_attention

        # The model shares its key and value heads between query heads. So shared, in float32, PyTorch's attention
        # runs its math kernel, whose memory grows with the square of the length: long pairs (thousands of
        # tokens) ran out of the ~4 GB vLLM leaves on the GPU. Repeated for every query head, they go to the
        # memory-efficient kernel, whose memory grows with the length; the probabilities are the same up to rounding.
        sdpa_attention.use_gqa_in_sdpa = lambda *args, **kwargs: False
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model.model_id, revision=model.revision)
        torch.set_float32_matmul_precision("highest")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # On the GPU nothing else: a run that cannot take that kernel stops, rather than run out of memory later.
        self.kernel = (lambda: sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)) if self.device == "cuda" else nullcontext
        loaded = AutoModelForCausalLM.from_pretrained(model.model_id, revision=model.revision)
        self.model = loaded.float().to(self.device).eval()
        self.no, self.yes = self.tokenizer.convert_tokens_to_ids("no"), self.tokenizer.convert_tokens_to_ids("yes")
        self.prefix = self.tokenizer.encode(self.PREFIX, add_special_tokens=False)
        self.suffix = self.tokenizer.encode(self.SUFFIX, add_special_tokens=False)

    def yes_probability(self, instruction: str, query: str, document: str) -> float:
        pair = f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"
        room = self.MAX_LENGTH - len(self.prefix) - len(self.suffix)
        body = self.tokenizer([pair], padding=False, truncation="longest_first", return_attention_mask=False,
                              max_length=room)["input_ids"][0]
        with self.torch.no_grad(), self.kernel():
            ids = self.torch.tensor([self.prefix + body + self.suffix], device=self.device)
            hidden = self.model.model(input_ids=ids, use_cache=False).last_hidden_state[:, -1, :]  # no cache: it shares the GPU with vLLM
            logits = self.model.lm_head(hidden)
        scores = self.torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float()
        return float(self.torch.nn.functional.log_softmax(scores, dim=1)[0, 1].exp())
