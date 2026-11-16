from dataclasses import dataclass, field
from typing import Any


@dataclass
class Task:
    id: str
    prompt: str
    gold: Any
    meta: dict = field(default_factory=dict)


@dataclass
class GradeResult:
    correct: bool
    extracted: str | dict | None  # the answer we parsed from the model output (None if none found; Mind2Web: per-step metrics)


MEMORY_INTRO = (
    "Below are some memory items accumulated from past tasks that may be helpful to solve the task. "
    "You can use them when you feel they are relevant."
)


def with_memories(prompt: str, memories: list[str]) -> str:
    """Prepend retrieved memory items to a prompt, introduced as in ReasoningBank (no-op when there are none)."""
    if not memories:
        return prompt
    return "\n\n".join([MEMORY_INTRO, *memories, f"# Task\n{prompt}"])
