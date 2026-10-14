"""Call a student served by vLLM (OpenAI-compatible API at $HANDOFF_BASE_URL)."""

import os
import time
from dataclasses import dataclass

from openai import AsyncOpenAI

from handoff.config import ModelConfig


@dataclass
class Response:
    text: str
    reasoning: str | None
    in_tokens: int
    out_tokens: int
    reasoning_tokens: int
    finish_reason: str  # "length" means the answer was cut off at max_tokens
    latency_s: float


def make_client() -> AsyncOpenAI:
    return AsyncOpenAI(base_url=os.environ["HANDOFF_BASE_URL"], api_key="EMPTY", timeout=3600)


async def chat(client: AsyncOpenAI, model: ModelConfig, messages: list[dict], seed: int) -> Response:
    start = time.time()
    r = await client.chat.completions.create(
        model=model.name,  # the serve job registers the model under its config name
        messages=messages,
        max_tokens=model.max_tokens,
        seed=seed,
        extra_body=model.sampling,
    )
    message = r.choices[0].message
    details = r.usage.completion_tokens_details
    return Response(
        text=message.content or "",
        # vLLM versions name this field differently
        reasoning=getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None),
        in_tokens=r.usage.prompt_tokens,
        out_tokens=r.usage.completion_tokens,
        reasoning_tokens=(details.reasoning_tokens or 0) if details else 0,
        finish_reason=r.choices[0].finish_reason,
        latency_s=round(time.time() - start, 2),
    )
