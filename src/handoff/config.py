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


class TriggerConfig(Strict):
    """On demand, a task is new unless a reranker, shown the task and its closest stored task, says yes to this."""

    reranker: str  # a configs/models/ entry
    instruction: str


class MemoryConfig(Strict):
    name: str
    embedder: str
    top_k: PositiveInt
    max_tokens: PositiveInt
    trigger: TriggerConfig


class PhaseConfig(Strict):
    # The first actor's answer is the one counted. Two actors is shadow mode: the teacher answers, without the memory
    # items, and the student also attempts the task with them.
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
    # With a phase 2, the two phases share the stream: phase 1's roles work on some tasks, and phase 2's answer the
    # others, which leave no memory. On demand, phase 1 gets the new tasks (the memory's trigger decides which are new).
    on_demand: bool = False
    phase1: PhaseConfig
    phase2: PhaseConfig | None = None
    memory: bool = False

    @model_validator(mode="after")
    def _check(self):
        if self.on_demand != (self.phase2 is not None):
            raise ValueError("phase2 needs on_demand: true, and on_demand: true needs phase2")
        if self.phase2 and self.phase2.learn:
            raise ValueError("phase2 is for the tasks that leave no memory: learn: false")
        if (self.on_demand or self.phase1.learn) and not self.memory:
            raise ValueError("on_demand: true and learn: true need memory: true")
        return self


def load(cls, kind: str, name: str):
    return cls.model_validate(yaml.safe_load((CONFIG_DIR / kind / f"{name}.yaml").read_text()))
