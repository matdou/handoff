import pytest
from pydantic import ValidationError

from handoff.config import CONFIG_DIR, BenchmarkConfig, ConditionConfig, MemoryConfig, ModelConfig, load

KINDS = {"models": ModelConfig, "benchmarks": BenchmarkConfig, "conditions": ConditionConfig, "memory": MemoryConfig}


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*/*.yaml")), ids=lambda p: p.stem)
def test_configs_validate(path):
    assert load(KINDS[path.parent.name], path.parent.name, path.stem).name == path.stem


LEARN = {"actors": ["student"], "judge": "teacher", "extractor": "teacher", "learn": True}
ALONE = {"actors": ["student"], "learn": False}


@pytest.mark.parametrize("bad", [
    {"phase1": {"actors": [], "learn": False}},
    {"phase1": {"actors": ["student"], "learn": True}, "memory": True},
    {"phase1": {"actors": ["student"], "judge": "student", "extractor": "student", "learn": True}},
    {"phase1": {"actors": ["oracle"], "learn": False}},
    {"phase1": ALONE, "typo": 1},
    # Several actors only means shadow mode: the teacher answers and the student learns from the difference.
    {"phase1": {"actors": ["teacher", "student"], "learn": False}},
    {"phase1": {"actors": ["student", "student"], "judge": "teacher", "extractor": "student", "learn": True}, "memory": True},
    {"phase1": {"actors": ["student", "teacher"], "judge": "teacher", "extractor": "student", "learn": True}, "memory": True},
    {"phase1": {"actors": ["teacher", "student"], "judge": "teacher", "extractor": "teacher", "learn": True}, "memory": True},
    # On demand, phase 1's roles work on the new tasks and phase 2's, which do not learn, on the others.
    {"phase1": LEARN, "on_demand": True, "memory": True},
    {"phase1": LEARN, "phase2": ALONE, "memory": True},
    {"phase1": LEARN, "phase2": LEARN, "on_demand": True, "memory": True},
    {"phase1": ALONE, "phase2": ALONE, "on_demand": True},  # the new tasks are the ones the memory has nothing like
])
def test_invalid_conditions_rejected(bad):
    with pytest.raises(ValidationError):
        ConditionConfig.model_validate({"name": "x"} | bad)


@pytest.mark.parametrize("bad", [
    {"backend": "vertex", "revision": "abc"},  # vLLM-only field on an API model
    {"backend": "gemini"},
])
def test_invalid_models_rejected(bad):
    with pytest.raises(ValidationError):
        ModelConfig.model_validate({"name": "x", "model_id": "y"} | bad)
