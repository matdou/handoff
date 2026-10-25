"""Run a no-memory baseline over one benchmark stream and write one JSONL row per task.

Usage, student (inside serve_and_run.sbatch, so a vLLM server is up):
  python -m handoff.run --condition no_memory_student --model student_qwen --benchmark math500 --seed 0
Usage, teacher (Gemini API, needs $GEMINI_API_KEY, runs anywhere):
  python -m handoff.run --condition no_memory_teacher --model teacher_flash_38 --benchmark math500 --limit 10

Rerunning the same command resumes: tasks that already have a row are skipped.
"""

import argparse
import asyncio
import json
import os
import subprocess
import time
from pathlib import Path

from handoff.bench import BENCHMARKS
from handoff.bench.streams import load_stream
from handoff.config import ConditionConfig, ModelConfig, load
from handoff.llm import chat, make_client


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--condition", required=True)
    p.add_argument("--model", required=True, help="model config for the actor, e.g. student_qwen or teacher_flash_38")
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


async def main():
    args = parse_args()
    condition = load(ConditionConfig, "conditions", args.condition)
    if condition.memory or condition.phase2 or len(condition.phase1.actors) != 1:
        raise SystemExit("Only the no-memory single-actor baselines are implemented so far.")
    model = load(ModelConfig, "models", args.model)
    role = condition.phase1.actors[0]
    if not model.name.startswith(f"{role}_"):
        raise SystemExit(f"{args.condition} needs a {role} model ({role}_*), got {model.name}")
    benchmark_name = args.benchmark or condition.benchmark
    bench = BENCHMARKS[benchmark_name]

    run_id = f"{condition.name}_{model.name}_{benchmark_name}_seed{args.seed}"
    out_dir = Path(os.environ["HANDOFF_RESULTS"]) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    items_path = out_dir / "items.jsonl"

    # Resume: keep only complete rows (drops a half-written last line), then skip their tasks.
    rows = read_rows(items_path)
    items_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    done = {row["idx"] for row in rows}

    (out_dir / "run.json").write_text(json.dumps({
        "run_id": run_id,
        "condition": condition.model_dump(),
        "model": model.model_dump(),
        "benchmark": benchmark_name,
        "seed": args.seed,
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2))

    tasks = {t.id: t for t in bench.load()}
    stream = load_stream(benchmark_name, args.seed)[:args.limit]
    todo = [(idx, tasks[task_id]) for idx, task_id in enumerate(stream) if idx not in done]
    print(f"{run_id}: {len(done)} done, {len(todo)} to go")

    client = make_client(model)
    limit = asyncio.Semaphore(args.concurrency)

    with items_path.open("a") as out:
        async def solve(idx, task):
            async with limit:
                if hasattr(bench, "solve"):  # multi-turn benchmarks run their own conversation loop
                    prediction, responses = await bench.solve(client, model, task, memories=[], seed=args.seed)
                else:
                    response = await chat(client, model, bench.format_prompt(task, memories=[]), seed=args.seed)
                    prediction, responses = response.text, [response]
            grade = bench.grade(task, prediction)
            out.write(json.dumps({
                "run_id": run_id, "idx": idx, "task_id": task.id, "phase": 1, "actor_model": model.name,
                "prediction": prediction, "extracted_answer": grade.extracted, "correct": grade.correct,
                "gold": task.gold, "finish_reason": responses[-1].finish_reason if responses else None,
                "n_calls": len(responses),
                "texts": [r.text for r in responses] if hasattr(bench, "solve") else None,  # multi-turn: every raw reply
                "tokens": {"in": sum(r.in_tokens for r in responses), "out": sum(r.out_tokens for r in responses),
                           "reasoning": sum(r.reasoning_tokens for r in responses)},
                "latency_s": round(sum(r.latency_s for r in responses), 2), "timestamp": time.time(),
            }) + "\n")
            out.flush()

        await asyncio.gather(*(solve(idx, task) for idx, task in todo))

    rows = read_rows(items_path)
    print(f"done: {len(rows)} rows, accuracy {sum(r['correct'] for r in rows) / len(rows):.3f}")


if __name__ == "__main__":
    asyncio.run(main())
