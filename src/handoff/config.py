"""Load and validate the YAML configs under configs/."""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, StrictInt, model_validator

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"

Role = Literal["teacher", "student"]
Backend = Literal["vllm", "gemini"]  # see handoff.llm.BACKENDS
Fraction = Annotated[float, Field(gt=0, lt=1)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelConfig(Strict):
    name: str
    model_id: str
    backend: Backend = "vllm"
    revision: str | None = None
    max_model_len: int | None = None
    reasoning_parser: str | None = None
    max_tokens: int | None = None
    sampling: dict = {}  # passed as-is to the API (temperature, top_p, top_k, ...)

    @model_validator(mode="after")
    def _check(self):
        served = {"revision": self.revision, "max_model_len": self.max_model_len, "reasoning_parser": self.reasoning_parser}
        if self.backend != "vllm" and any(v is not None for v in served.values()):
            raise ValueError(f"revision, max_model_len and reasoning_parser are vllm-only, not for backend {self.backend}")
        return self


class BenchmarkConfig(Strict):
    name: str
    dataset: str
    subset: str | None = None
    split: str
    n_items: int
    databases: str | None = None  # HF repo with the SQLite files (Spider)
    databases_revision: str | None = None


class MemoryConfig(Strict):
    name: str
    embedder: str
    top_k: PositiveInt
    batch_size: PositiveInt
    max_tokens: PositiveInt


class PhaseConfig(Strict):
    actors: list[Role]
    judge: Role | None = None
    extractor: Role | None = None
    learn: bool

    @model_validator(mode="after")
    def _check(self):
        if not self.actors:
            raise ValueError("a phase needs at least one actor")
        if self.learn and (self.judge is None or self.extractor is None):
            raise ValueError("learn: true needs a judge and an extractor")
        return self


class ConditionConfig(Strict):
    name: str
    benchmark: str
    # Stream position where phase 2 starts, or a fraction of the stream (strict, so 1.0 or true can't pass as position 1).
    handoff_at: Annotated[StrictInt, Field(gt=0)] | Fraction | None = None
    phase1: PhaseConfig
    phase2: PhaseConfig | None = None
    memory: bool = False
    max_cost_usd: float

    @model_validator(mode="after")
    def _check(self):
        if (self.handoff_at is None) != (self.phase2 is None):
            raise ValueError("handoff_at and phase2 must be set together")
        if (self.phase1.learn or (self.phase2 and self.phase2.learn)) and not self.memory:
            raise ValueError("learn: true needs memory: true")
        return self


def load(cls, kind: str, name: str):
    return cls.model_validate(yaml.safe_load((CONFIG_DIR / kind / f"{name}.yaml").read_text()))
