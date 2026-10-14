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
    extracted: str | None  # the answer we parsed from the model output (None if none found)


def with_memories(prompt: str, memories: list[str]) -> str:
    """Prepend retrieved memory items to a prompt (no-op when there are none)."""
    if not memories:
        return prompt
    notes = "\n".join(f"- {m}" for m in memories)
    return f"Notes from past tasks that may help:\n{notes}\n\n{prompt}"
