from datasets import load_dataset

from handoff.config import BenchmarkConfig, load as load_config
from handoff.bench.base import GradeResult, Task, with_memories

DOMAIN = "medical diagnosis"


def load() -> list[Task]:
    cfg = load_config(BenchmarkConfig, "benchmarks", "ddxplus")
    rows = load_dataset(cfg.dataset, cfg.subset, split=cfg.split)
    labels = sorted(set(rows["PATHOLOGY"]))  # all 49 DDXPlus pathologies appear in the test split
    return [
        Task(id=f"ddxplus-{i}", prompt=r["PATIENT_PROFILE"], gold=r["PATHOLOGY"], meta={"labels": labels})
        for i, r in enumerate(rows)
    ]


def task_text(task: Task) -> str:
    """The task as the ReasoningBank judge and extractor see it."""
    options = "\n".join(task.meta["labels"])
    return f"{task.prompt}\n\nPossible diagnoses:\n{options}"


def format_prompt(task: Task, memories: list[str]) -> list[dict]:
    content = (
        "Act as a medical doctor and diagnose the patient.\n\n"
        f"{task_text(task)}\n\n"
        "Answer with exactly one diagnosis from the list, copied as written, and nothing else."
    )
    return [{"role": "user", "content": with_memories(content, memories)}]


def normalize(text: str) -> str:
    return " ".join(text.lower().strip(" .*\"'").split())


def grade(task: Task, output: str) -> GradeResult:
    """Correct only if the last line exactly names the gold diagnosis. `extracted` is None
    when the answer is not one of the 49 labels ("invalid")."""
    lines = [line for line in output.strip().splitlines() if line.strip()]
    answer = normalize(lines[-1].removeprefix("Diagnosis:")) if lines else ""
    labels = {normalize(label): label for label in task.meta["labels"]}
    extracted = labels.get(answer)
    return GradeResult(correct=extracted == task.gold, extracted=extracted)
