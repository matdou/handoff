"""Run a condition over one benchmark stream and write one JSONL row per task.

Usage (inside serve_and_run.sbatch, so a vLLM server is up for the student):
  python -m handoff.run --condition no_memory_student --model student_gemma --benchmark math500 --seed 0
  python -m handoff.run --condition half_stream_student --model student_gemma --benchmark ddxplus
Teacher roles take --teacher, e.g. a Gemini teacher (needs $GEMINI_API_KEY, no GPU):
  python -m handoff.run --condition no_memory_teacher --teacher teacher_flash_38 --benchmark math500 --limit 10

With memory (ReasoningBank), each task first retrieves memory items learned from earlier tasks. In a learning phase,
the judge then labels the answer and the extractor turns it into new memory items, saved in the task's row.
Rerunning the same command resumes: tasks that already have a row are skipped.
"""

import argparse
import asyncio
import itertools
import json
import os
import subprocess
import time
from pathlib import Path

import openai

from handoff import reasoningbank
from handoff.bench import BENCHMARKS
from handoff.bench.streams import load_stream
from handoff.config import ConditionConfig, MemoryConfig, ModelConfig, PhaseConfig, load
from handoff.llm import make_embedder, make_llm
from handoff.memory import MemoryBank


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--condition", required=True)
    p.add_argument("--model", help="student model config, e.g. student_gemma")
    p.add_argument("--teacher", help="teacher model config, e.g. teacher_flash_38")
    p.add_argument("--benchmark", help="defaults to the condition's benchmark")
    p.add_argument("--seed", type=int, default=0, help="stream order and sampling seed")
    p.add_argument("--concurrency", type=int, default=16, help="tasks in flight at once")
    p.add_argument("--limit", type=int, help="only the first N tasks of the stream (for quick tests)")
    return p.parse_args()


def read_rows(path: Path) -> list[dict]:
    """Rows of items.jsonl, skipping a half-written last line if the job was killed mid-write."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def resolve_handoff(condition: ConditionConfig, n_tasks: int) -> ConditionConfig:
    """Turn a fractional handoff_at into a stream position: 0.5 of a 500-task stream is 250."""
    if isinstance(condition.handoff_at, float):
        return condition.model_copy(update={"handoff_at": max(1, int(condition.handoff_at * n_tasks))})
    return condition


def accuracy(rows: list[dict]) -> str:
    return f"{sum(r['correct'] for r in rows) / len(rows):.3f} ({len(rows)} tasks)" if rows else "n/a"


def phase_at(condition: ConditionConfig, idx: int) -> tuple[int, PhaseConfig]:
    if condition.handoff_at is not None and idx >= condition.handoff_at:
        return 2, condition.phase2
    return 1, condition.phase1


def batch_start(condition: ConditionConfig, memory: MemoryConfig | None, idx: int) -> int:
    """Tasks run in batches: a batch runs all at once and sees only the memories learned before it.
    A learning phase runs memory.batch_size tasks at a time; any other phase is a single batch."""
    number, phase = phase_at(condition, idx)
    start = condition.handoff_at if number == 2 else 0
    if not phase.learn:
        return start
    return start + (idx - start) // memory.batch_size * memory.batch_size


async def main():
    args = parse_args()
    condition = load(ConditionConfig, "conditions", args.condition)
    memory = load(MemoryConfig, "memory", "reasoningbank") if condition.memory else None
    phases = [p for p in (condition.phase1, condition.phase2) if p]
    if any(len(p.actors) != 1 for p in phases):
        raise SystemExit("Phases with several actors (q3a_shadow) aren't supported yet.")
    used = {role for p in phases for role in (*p.actors, p.judge, p.extractor)}
    roles = [role for role in ("teacher", "student") if role in used]
    names = {"teacher": args.teacher, "student": args.model}
    flags = {"teacher": "--teacher", "student": "--model"}
    missing = [flags[role] for role in roles if not names[role]]
    if missing:
        raise SystemExit(f"{condition.name} needs {' and '.join(missing)}.")
    llms = {role: make_llm(load(ModelConfig, "models", names[role])) for role in roles}
    benchmark_name = args.benchmark or condition.benchmark
    bench = BENCHMARKS[benchmark_name]

    run_id = f"{condition.name}_{'_'.join(llm.model.name for llm in llms.values())}_{benchmark_name}_seed{args.seed}"
    if args.limit:
        run_id += f"_limit{args.limit}"
    out_dir = Path(os.environ["HANDOFF_RESULTS"]) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    items_path = out_dir / "items.jsonl"

    # Resume: keep only complete rows (drops a half-written last line), then skip their tasks.
    rows = read_rows(items_path)
    items_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    done = {row["idx"] for row in rows}

    # run.json records the setup that made the rows; resuming them with other settings would mix two runs.
    setup = {
        "condition": condition.model_dump(),
        "models": {role: llm.model.model_dump() for role, llm in llms.items()},
        "memory": memory.model_dump() if memory else None,
        "benchmark": benchmark_name,
        "seed": args.seed,
    }
    git = ["git", "describe", "--always", "--dirty", "--abbrev=40"]  # "-dirty": uncommitted changes in the checkout
    commit = subprocess.run(git, capture_output=True, text=True).stdout.strip()
    run_json = out_dir / "run.json"
    if rows and run_json.exists():
        previous = json.loads(run_json.read_text())
        changed = [key for key, value in setup.items() if key in previous and previous[key] != value]
        if changed:
            raise SystemExit(f"{out_dir} has rows made with a different {', '.join(changed)}. Delete it to start over.")
    else:
        run_json.write_text(json.dumps({
            "run_id": run_id, **setup, "git_commit": commit, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, indent=2))

    tasks = {t.id: t for t in bench.load()}
    stream = load_stream(benchmark_name, args.seed)[:args.limit]
    condition = resolve_handoff(condition, len(stream))
    bank = None
    if memory:
        embedder = make_embedder(load(ModelConfig, "models", memory.embedder))
        bank = MemoryBank(embedder, [tasks[task_id].prompt for task_id in stream], bench.DOMAIN, memory.top_k)
        for row in rows:
            if row.get("extractor"):
                bank.add(row["idx"], row["extractor"]["items"])
    todo = [(idx, tasks[task_id]) for idx, task_id in enumerate(stream) if idx not in done]
    print(f"{run_id}: {len(done)} done, {len(todo)} to go")

    limit = asyncio.Semaphore(args.concurrency)

    with items_path.open("a") as out:
        async def solve(idx, task, start):
            number, phase = phase_at(condition, idx)
            actor = llms[phase.actors[0]]
            async with limit:
                sources = bank.retrieve(idx, before=start) if bank else []
                memories = [item for source in sources for item in bank.items[source]]
                row = {"run_id": run_id, "idx": idx, "task_id": task.id, "phase": number,
                       "actor_model": actor.model.name, "memory_from": sources, "judge": None, "extractor": None}
                try:
                    if hasattr(bench, "solve"):  # multi-turn benchmarks run their own conversation loop
                        prediction, responses = await bench.solve(actor, task, memories, args.seed)
                        answer = "\n\n".join(r.text for r in responses)  # the whole trajectory, for judge and extractor
                    else:
                        response = await reasoningbank.act(actor, bench, task, memories, args.seed)
                        prediction, responses, answer = response.text, [response], response.text
                except openai.APIError as e:  # one failed request fails this task, not the whole run
                    print(f"{task.id}: actor request failed, task counted wrong: {e}")
                    prediction, responses, answer = ([] if hasattr(bench, "solve") else ""), [], ""
                    row["error"] = str(e)
                grade = bench.grade(task, prediction)
                row |= {
                    "prediction": prediction, "extracted_answer": grade.extracted, "correct": grade.correct,
                    "gold": task.gold, "finish_reason": responses[-1].finish_reason if responses else None,
                    "n_calls": len(responses),
                    "texts": [r.text for r in responses] if hasattr(bench, "solve") else None,  # multi-turn: every reply
                    "tokens": {k: sum(r.tokens()[k] for r in responses) for k in ("in", "out", "reasoning")},
                    "latency_s": round(sum(r.latency_s for r in responses), 2),
                }
                if phase.learn and "error" not in row:
                    judge, extractor = llms[phase.judge], llms[phase.extractor]
                    try:
                        verdict = await reasoningbank.judge(judge, bench, task, answer, args.seed, memory.max_tokens)
                        items, extraction = await reasoningbank.extract(
                            extractor, bench, task, answer, verdict, args.seed, memory.max_tokens
                        )
                    except openai.APIError as e:  # nothing learned from this task, the run goes on
                        print(f"{task.id}: judge/extractor request failed, nothing learned: {e}")
                        row["error"] = str(e)
                    else:
                        bank.add(idx, items)
                        row["judge"] = {"model": judge.model.name, "success": verdict.success,
                                        "output": verdict.response.text, "finish_reason": verdict.response.finish_reason,
                                        "tokens": verdict.response.tokens()}
                        row["extractor"] = {"model": extractor.model.name, "items": items, "output": extraction.text,
                                            "finish_reason": extraction.finish_reason, "tokens": extraction.tokens()}
            out.write(json.dumps(row | {"git_commit": commit, "timestamp": time.time()}) + "\n")
            out.flush()

        for start, batch in itertools.groupby(todo, key=lambda item: batch_start(condition, memory, item[0])):
            await asyncio.gather(*(solve(idx, task, start) for idx, task in batch))

    rows = read_rows(items_path)
    if condition.handoff_at is None:
        print(f"done: accuracy {accuracy(rows)}")
    else:
        m = condition.handoff_at
        before, after = [r for r in rows if r["idx"] < m], [r for r in rows if r["idx"] >= m]
        print(f"done: accuracy {accuracy(rows)}, before handoff {accuracy(before)}, after handoff {accuracy(after)}")
    judged = [r for r in rows if r.get("judge")]
    if judged:
        agreement = sum(bool(r["judge"]["success"]) == r["correct"] for r in judged) / len(judged)
        unreadable = sum(r["judge"]["success"] is None for r in judged)
        print(f"judge agrees with the grader on {agreement:.3f} of {len(judged)} tasks ({unreadable} unreadable verdicts)")


if __name__ == "__main__":
    asyncio.run(main())
