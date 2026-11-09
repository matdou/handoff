import pytest
from pydantic import ValidationError

from handoff.config import CONFIG_DIR, BenchmarkConfig, ConditionConfig, MemoryConfig, ModelConfig, load

KINDS = {"models": ModelConfig, "benchmarks": BenchmarkConfig, "conditions": ConditionConfig, "memory": MemoryConfig}


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*/*.yaml")), ids=lambda p: p.stem)
def test_configs_validate(path):
    assert load(KINDS[path.parent.name], path.parent.name, path.stem).name == path.stem


BASE = {"name": "x", "benchmark": "math500"}


@pytest.mark.parametrize("bad", [
    {"phase1": {"actors": [], "learn": False}},
    {"phase1": {"actors": ["student"], "learn": True}, "memory": True},
    {"phase1": {"actors": ["student"], "judge": "student", "extractor": "student", "learn": True}},
    {"phase1": {"actors": ["student"], "learn": False}, "handoff_at": 0.5},
    {"phase1": {"actors": ["student"], "learn": False}, "phase2": {"actors": ["student"], "learn": False}, "handoff_at": 100},
    {"phase1": {"actors": ["student"], "learn": False}, "phase2": {"actors": ["student"], "learn": False}, "handoff_at": 0},
    {"phase1": {"actors": ["student"], "learn": False}, "phase2": {"actors": ["student"], "learn": False}, "handoff_at": 1.0},
    {"phase1": {"actors": ["student"], "learn": False}, "phase2": {"actors": ["student"], "learn": False}, "handoff_at": True},
    {"phase1": {"actors": ["oracle"], "learn": False}},
    {"phase1": {"actors": ["student"], "learn": False}, "typo": 1},
    # Several actors only means shadow mode: the teacher answers and the student learns from the difference.
    {"phase1": {"actors": ["teacher", "student"], "learn": False}},
    {"phase1": {"actors": ["student", "student"], "judge": "teacher", "extractor": "student", "learn": True}, "memory": True},
    {"phase1": {"actors": ["student", "teacher"], "judge": "teacher", "extractor": "student", "learn": True}, "memory": True},
    {"phase1": {"actors": ["teacher", "student"], "judge": "teacher", "extractor": "teacher", "learn": True}, "memory": True},
])
def test_invalid_conditions_rejected(bad):
    with pytest.raises(ValidationError):
        ConditionConfig.model_validate(BASE | bad)


@pytest.mark.parametrize("bad", [
    {"backend": "gemini", "revision": "abc"},  # vLLM-only field on an API model
    {"backend": "openrouter"},
])
def test_invalid_models_rejected(bad):
    with pytest.raises(ValidationError):
        ModelConfig.model_validate({"name": "x", "model_id": "y"} | bad)
