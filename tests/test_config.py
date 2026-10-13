import pytest
from pydantic import ValidationError

from handoff.config import (
    CONFIG_DIR,
    ConditionConfig,
    load_benchmark,
    load_condition,
    load_model,
    resolve_role,
)


def names(kind):
    return sorted(p.stem for p in (CONFIG_DIR / kind).glob("*.yaml"))


@pytest.mark.parametrize("name", names("conditions"))
def test_condition_configs_validate(name):
    assert load_condition(name).name == name


@pytest.mark.parametrize("name", names("models"))
def test_model_configs_validate(name):
    assert load_model(name).name == name


@pytest.mark.parametrize("name", names("benchmarks"))
def test_benchmark_configs_validate(name):
    assert load_benchmark(name).name == name


def test_all_conditions_present():
    assert names("conditions") == sorted([
        "no_memory_teacher", "no_memory_student",
        "full_stream_teacher", "full_stream_student",
        "q1_frozen", "q2_continue", "q3a_shadow", "q3b_reverse_shadow",
    ])


def test_resolve_role():
    assert resolve_role("teacher", "student_qwen").name == "teacher"
    assert resolve_role("student", "student_qwen").model_id == "Qwen/Qwen3.5-9B"


BASE = {"name": "x", "benchmark": "math500", "budget": {"max_cost_usd": 1}}


@pytest.mark.parametrize("bad", [
    {"phase1": {"actors": [], "learn": False}},
    {"phase1": {"actors": ["student"], "learn": True}, "memory": {"enabled": True}},
    {"phase1": {"actors": ["student"], "judge": "student", "extractor": "student", "learn": True}},
    {"phase1": {"actors": ["student"], "learn": False}, "handoff_at": 100},
    {"phase1": {"actors": ["oracle"], "learn": False}},
    {"phase1": {"actors": ["student"], "learn": False}, "typo_field": 1},
])
def test_invalid_conditions_rejected(bad):
    with pytest.raises(ValidationError):
        ConditionConfig.model_validate(BASE | bad)
