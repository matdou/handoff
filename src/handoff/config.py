"""Load and validate the YAML configs under configs/."""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"

Role = Literal["teacher", "student"]
Backend = Literal["vllm", "gemini", "vertex"]  # see handoff.llm.BACKENDS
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
    max_num_seqs: int = 256  # vLLM's default; hybrid models (Qwen3.5/3.8) need one state block per sequence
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
    actors: list[Role]  # the first one's answer is the one counted; in shadow mode the student also attempts each task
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
    benchmark: str
    handoff_at: Fraction | None = None  # where phase 2 starts, as a fraction of the stream (0.5: the second half)
    # Without a handoff, the two phases share the whole stream: phase 1's roles work on some tasks, phase 2's on the others.
    on_demand: bool = False  # phase 1 gets the new tasks: no stored task is as similar as a cut-off the stream sets itself
    at_random: dict[str, list[Fraction]] | None = None  # phase 1 gets tasks drawn at random: this share, by benchmark and seed
    phase1: PhaseConfig
    phase2: PhaseConfig | None = None
    memory: bool = False

    @model_validator(mode="after")
    def _check(self):
        if (self.handoff_at is not None) + self.on_demand + (self.at_random is not None) != (self.phase2 is not None):
            raise ValueError("phase2 needs one of handoff_at, on_demand and at_random, and each of them needs phase2")
        if self.on_demand and not self.memory:
            raise ValueError("on_demand: true needs memory: true")
        if (self.phase1.learn or (self.phase2 and self.phase2.learn)) and not self.memory:
            raise ValueError("learn: true needs memory: true")
        return self


def load(cls, kind: str, name: str):
    return cls.model_validate(yaml.safe_load((CONFIG_DIR / kind / f"{name}.yaml").read_text()))
