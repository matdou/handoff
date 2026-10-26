from datasets import load_dataset
from math_verify import parse, verify

from handoff.config import BenchmarkConfig, load as load_config
from handoff.bench.base import GradeResult, Task, with_memories

# Gemma ignores a plain "put your answer in \boxed{}" (14/20 unboxed); an explicit last line fixed it (20/20).
INSTRUCTION = "Solve step by step. The last line of your response must be exactly: Final answer: \\boxed{<answer>}"
DOMAIN = "mathematics"


def load() -> list[Task]:
    cfg = load_config(BenchmarkConfig, "benchmarks", "math500")
    rows = load_dataset(cfg.dataset, cfg.subset, split=cfg.split)
    return [Task(id=r["unique_id"], prompt=r["problem"], gold=r["answer"]) for r in rows]


def task_text(task: Task) -> str:
    """The task as the ReasoningBank judge and extractor see it."""
    return task.prompt


def format_prompt(task: Task, memories: list[str]) -> list[dict]:
    content = with_memories(f"{task.prompt}\n\n{INSTRUCTION}", memories)
    return [{"role": "user", "content": content}]


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...}, with nested braces handled."""
    start = text.rfind("\\boxed{")
    if start == -1:
        return None
    i = start + len("\\boxed{")
    depth = 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j]
    return None  # unbalanced braces


def grade(task: Task, output: str) -> GradeResult:
    answer = last_boxed(output)
    if answer is None:
        return GradeResult(correct=False, extracted=None)
    correct = verify(parse(f"${task.gold}$"), parse(f"${answer}$"))
    if not correct:  # fall back to plain string match
        correct = answer.replace(" ", "") == task.gold.replace(" ", "")
    return GradeResult(correct=correct, extracted=answer)
