"""Load and validate the YAML configs under configs/."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, PositiveInt, model_validator

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"

Role = Literal["teacher", "student"]
Backend = Literal["vllm", "vertex"]  # see handoff.llm.make_llm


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


class MemoryConfig(Strict):
    name: str
    embedder: str
    top_k: PositiveInt
    max_tokens: PositiveInt


class PhaseConfig(Strict):
    # The first actor's answer is the one counted. Two actors is shadow mode: the teacher answers, and the student also
    # attempts the task.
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
        if len(self.actors) > 1 and (self.actors != ["teacher", "student"] or not self.learn or self.extractor != "student"):
            raise ValueError("several actors means shadow mode: actors [teacher, student], learn: true, extractor: student")
        return self


class ConditionConfig(Strict):
    name: str
    phase1: PhaseConfig
    memory: bool = False

    @model_validator(mode="after")
    def _check(self):
        if self.phase1.learn and not self.memory:
            raise ValueError("learn: true needs memory: true")
        return self


def load(cls, kind: str, name: str):
    return cls.model_validate(yaml.safe_load((CONFIG_DIR / kind / f"{name}.yaml").read_text()))
