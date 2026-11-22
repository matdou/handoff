import pytest
from pydantic import ValidationError

from handoff.config import CONFIG_DIR, BenchmarkConfig, ConditionConfig, MemoryConfig, ModelConfig, load

KINDS = {"models": ModelConfig, "benchmarks": BenchmarkConfig, "conditions": ConditionConfig, "memory": MemoryConfig}


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*/*.yaml")), ids=lambda p: p.stem)
def test_configs_validate(path):
    assert load(KINDS[path.parent.name], path.parent.name, path.stem).name == path.stem


BASE = {"name": "x", "benchmark": "math500"}
LEARN = {"actors": ["student"], "judge": "teacher", "extractor": "teacher", "learn": True}
ALONE = {"actors": ["student"], "learn": False}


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
    # Without a handoff, on_demand or at_random says which tasks phase 1's roles work on: one of the three, with a phase 2.
    {"phase1": LEARN, "on_demand": True, "memory": True},
    {"phase1": LEARN, "at_random": {"ddxplus": [0.2]}, "memory": True},
    {"phase1": LEARN, "phase2": ALONE, "memory": True},
    {"phase1": LEARN, "phase2": ALONE, "on_demand": True, "handoff_at": 0.5, "memory": True},
    {"phase1": LEARN, "phase2": ALONE, "on_demand": True, "at_random": {"ddxplus": [0.2]}, "memory": True},
    {"phase1": ALONE, "phase2": ALONE, "on_demand": True},  # the new tasks are the ones the memory has nothing like
    {"phase1": LEARN, "phase2": ALONE, "at_random": {"ddxplus": [1.2]}, "memory": True},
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
