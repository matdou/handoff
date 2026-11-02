"""Spider (StreamBench test split): turn a question into a SQLite query for a given database.

Graded by execution accuracy: the predicted and gold queries are run on the database and must
return the same rows (in the same order only when the gold query has ORDER BY).
"""

import os
import re
import sqlite3
from functools import cache
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError

from handoff.bench.base import GradeResult, Task, with_memories
from handoff.config import BenchmarkConfig, load as load_config

MAX_SQLITE_STEPS = 10_000_000  # aborts runaway queries (e.g. accidental cross joins)
DOMAIN = "text-to-SQL"


def load() -> list[Task]:
    cfg = load_config(BenchmarkConfig, "benchmarks", "spider")
    rows = load_dataset(cfg.dataset, cfg.subset, split=cfg.split)
    return [
        Task(id=f"spider-{r['question_id']}", prompt=r["question"], gold=r["SQL"], meta={"db_id": r["db_id"]})
        for r in rows
    ]


@cache
def db_path(db_id: str) -> str:
    cfg = load_config(BenchmarkConfig, "benchmarks", "spider")
    get = lambda f: hf_hub_download(cfg.databases, f"test_database/{db_id}/{f}", repo_type="dataset",
                                    revision=cfg.databases_revision)
    try:
        return get(f"{db_id}.sqlite")
    except EntryNotFoundError:  # e_commerce ships as a SQL script (schema + data): build the file once
        script = Path(get("schema.sql"))
        path = script.parent / f"{db_id}.sqlite"
        if not path.exists():
            tmp = path.with_suffix(f".{os.getpid()}.tmp")  # one per process, so concurrent jobs don't share it
            tmp.unlink(missing_ok=True)
            with sqlite3.connect(tmp) as con:
                con.executescript(script.read_text(errors="replace"))
            tmp.rename(path)  # atomic, so concurrent jobs never see a half-built file
        return str(path)


def connect(db_id: str) -> sqlite3.Connection:
    """Read-only connection, so a model's query can never modify the database."""
    con = sqlite3.connect(f"file:{db_path(db_id)}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode(errors="replace")  # some Spider DBs have non-UTF-8 text
    return con


@cache
def schema(db_id: str) -> str:
    with connect(db_id) as con:
        return "\n".join(sql for (sql,) in con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL"))


def task_text(task: Task) -> str:
    """The task as the ReasoningBank judge and extractor see it."""
    return f"SQLite database schema:\n{schema(task.meta['db_id'])}\n\nQuestion: {task.prompt}"


def format_prompt(task: Task, memories: list[str]) -> list[dict]:
    content = (
        f"{task_text(task)}\n\n"
        "Write one SQLite query that answers the question. Reply with the query in a ```sql code block."
    )
    return [{"role": "user", "content": with_memories(content, memories)}]


def extract_sql(output: str) -> str | None:
    blocks = re.findall(r"```[a-zA-Z]*\s*(.*?)```", output, re.DOTALL)  # any language tag: sql, sqlite, ...
    sql = blocks[-1] if blocks else output
    return sql.strip().rstrip(";").strip() or None


def run(db_id: str, sql: str) -> list[tuple]:
    with connect(db_id) as con:
        steps = 0

        def too_long():
            nonlocal steps
            steps += 1000
            return steps > MAX_SQLITE_STEPS  # returning True aborts the query

        con.set_progress_handler(too_long, 1000)
        return con.execute(sql).fetchall()


def grade(task: Task, output: str) -> GradeResult:
    """`extracted` is the predicted SQL, or None when no query was found."""
    sql = extract_sql(output)
    if sql is None:
        return GradeResult(correct=False, extracted=None)
    gold = run(task.meta["db_id"], task.gold)
    try:
        pred = run(task.meta["db_id"], sql)
    except sqlite3.Error:  # invalid SQL, or aborted for running too long
        return GradeResult(correct=False, extracted=sql)
    if "order by" not in task.gold.lower():
        gold, pred = sorted(gold, key=repr), sorted(pred, key=repr)
    return GradeResult(correct=pred == gold, extracted=sql)
