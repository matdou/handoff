"""Load and validate the YAML configs under configs/."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"

Role = Literal["teacher", "student"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelConfig(Strict):
    name: str
    backend: Literal["vllm", "gemini"]
    model_id: str | None  # None until the teacher is configured
    revision: str | None = None
    max_model_len: int | None = None
    reasoning_parser: str | None = None
    thinking_kwarg: str | None = None
    max_concurrency: int = 8


class BenchmarkConfig(Strict):
    name: str
    dataset: str
    subset: str | None = None
    split: str
    n_items: int
    dev_holdout: int = 0


class PhaseConfig(Strict):
    actors: list[Role]
    judge: Role | None = None
    extractor: Role | None = None
    learn: bool

    @model_validator(mode="after")
    def _learning_needs_roles(self):
        if not self.actors:
            raise ValueError("a phase needs at least one actor")
        if self.learn and (self.judge is None or self.extractor is None):
            raise ValueError("learn: true needs a judge and an extractor")
        return self


class MemoryConfig(Strict):
    enabled: bool = False
    top_k: int = 1
    embedding_model: str | None = None


class MattsConfig(Strict):
    k_samples: int = 1
    temperature: float = 0.0


class BudgetConfig(Strict):
    max_cost_usd: float


class ConditionConfig(Strict):
    name: str
    benchmark: str
    stream_seed: int = 0
    seed: int = 0
    handoff_at: int | None = None
    phase1: PhaseConfig
    phase2: PhaseConfig | None = None
    memory: MemoryConfig = MemoryConfig()
    matts: MattsConfig = MattsConfig()
    budget: BudgetConfig

    @model_validator(mode="after")
    def _check(self):
        if (self.handoff_at is None) != (self.phase2 is None):
            raise ValueError("handoff_at and phase2 must be set together")
        if self.handoff_at is not None and self.handoff_at <= 0:
            raise ValueError("handoff_at must be positive")
        phases = [self.phase1] + ([self.phase2] if self.phase2 else [])
        if any(p.learn for p in phases) and not self.memory.enabled:
            raise ValueError("learn: true needs memory.enabled")
        return self


def _load(kind: str, name: str, cls):
    path = CONFIG_DIR / kind / f"{name}.yaml"
    return cls.model_validate(yaml.safe_load(path.read_text()))


def load_model(name: str) -> ModelConfig:
    return _load("models", name, ModelConfig)


def load_benchmark(name: str) -> BenchmarkConfig:
    return _load("benchmarks", name, BenchmarkConfig)


def load_condition(name: str) -> ConditionConfig:
    cond = _load("conditions", name, ConditionConfig)
    load_benchmark(cond.benchmark)  # fail early on an unknown benchmark
    return cond


def resolve_role(role: Role, student: str) -> ModelConfig:
    """Map a condition's "teacher"/"student" to a concrete model config."""
    return load_model("teacher" if role == "teacher" else student)
