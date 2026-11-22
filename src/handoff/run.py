"""Run a condition over one benchmark stream and write one JSONL row per task.

Usage, student (inside serve_and_run.sbatch, so a vLLM server is up):
  python -m handoff.run --condition half_stream_student --student student_gemma --benchmark math500 --seed 0
Usage, teacher (Gemini API, needs $GEMINI_API_KEY, runs anywhere):
  python -m handoff.run --condition no_memory_teacher --teacher teacher_flash_38 --benchmark math500 --limit 10

The condition says which role (student or teacher) acts, judges and extracts in each phase; --student and --teacher
pick each role's model from configs/models/, so any component can run on any model. With memory (ReasoningBank), each
task first retrieves memory items learned from earlier tasks. In a learning phase, the judge then labels the answer
and the extractor turns it into new memory items, saved in the task's row.
In shadow mode (q3a_shadow), the teacher and the student both attempt a task with the same memory items, the judge labels
both answers and the student's extractor contrasts them. The row is the teacher's; the student's attempt is in "shadow".
The on-demand conditions (q3a_on_demand, q3b_on_demand, q1_on_demand) have no handoff. On the whole stream, phase 1's
roles only work on a task that is new: no stored task is as similar to it as a cut-off the stream sets itself
(MemoryBank.stream_cutoffs). Phase 2's roles (the student alone) answer the other tasks, and nothing is learned from
those. The row's "new" says which way its task went, and "cutoff" where the cut-off was. The at-random conditions
(q3a_at_random, q3b_at_random) are their control: phase 1's roles work on a share of the tasks drawn with the seed
instead, whatever the tasks are. The row's "drawn" says which.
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

import numpy as np
import openai

from handoff import reasoningbank
from handoff.bench import BENCHMARKS
from handoff.bench.streams import load_stream
from handoff.config import ConditionConfig, MemoryConfig, ModelConfig, PhaseConfig, load
from handoff.llm import Embedder, make_llm, token_counts
from handoff.memory import MemoryBank


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--condition", required=True)
    p.add_argument("--student", "--model", help="model config for the student role, e.g. student_gemma")
    p.add_argument("--teacher", help="model config for the teacher role, e.g. teacher_flash_38 or teacher_proxy")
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
    """Turn handoff_at, a fraction of the stream, into a stream position: 0.5 of a 500-task stream is 250."""
    if condition.handoff_at is None:
        return condition
    return condition.model_copy(update={"handoff_at": int(condition.handoff_at * n_tasks)})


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


def attempt_fields(bench, task, actor, attempt: reasoningbank.Attempt) -> dict:
    """What a row records about one actor's attempt at a task."""
    grade = bench.grade(task, attempt.prediction)
    responses = attempt.responses
    return {
        "actor_model": actor.model.name, "prediction": attempt.prediction, "extracted_answer": grade.extracted,
        "correct": grade.correct,
        "finish_reason": responses[-1].finish_reason if responses else None, "n_calls": len(responses),
        "texts": [r.text for r in responses] if hasattr(bench, "solve") else None,  # multi-turn: every raw reply
        "transcript": attempt.text if hasattr(bench, "solve") else None,  # multi-turn: the conversation after the system prompt
        "tokens": token_counts(responses), "latency_s": round(sum(r.latency_s for r in responses), 2),
    }


def verdict_fields(judge, verdict: reasoningbank.Verdict) -> dict:
    return {"model": judge.model.name, "success": verdict.success, "output": verdict.response.text,
            "finish_reason": verdict.response.finish_reason, "tokens": token_counts([verdict.response])}


async def main():
    args = parse_args()
    condition = load(ConditionConfig, "conditions", args.condition)
    memory = load(MemoryConfig, "memory", "reasoningbank") if condition.memory else None
    phases = [p for p in (condition.phase1, condition.phase2) if p]
    used = {role for p in phases for role in (*p.actors, p.judge, p.extractor)}
    roles = [role for role in ("teacher", "student") if role in used]
    names = {"teacher": args.teacher, "student": args.student}
    missing = [f"--{role}" for role in roles if not names[role]]
    if missing:
        raise SystemExit(f"{condition.name} needs {' and '.join(missing)}.")
    llms = {role: make_llm(load(ModelConfig, "models", names[role])) for role in roles}
    benchmark_name = args.benchmark or condition.benchmark
    bench = BENCHMARKS[benchmark_name]
    if condition.at_random is not None and args.seed >= len(condition.at_random.get(benchmark_name, [])):
        raise SystemExit(f"{condition.name} has no share of the tasks for {benchmark_name}, seed {args.seed}.")

    run_id = f"{condition.name}_{'_'.join(llm.model.name for llm in llms.values())}_{benchmark_name}_seed{args.seed}"
    if args.limit:
        run_id += f"_limit{args.limit}"
    out_dir = Path(os.environ["HANDOFF_RESULTS"]) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    items_path = out_dir / "items.jsonl"

    rows = read_rows(items_path)

    # run.json records the setup that made the rows; resuming them with other settings would mix two runs.
    setup = {
        "condition": condition.model_dump(),
        "models": {role: llm.model.model_dump() for role, llm in llms.items()},
        "memory": memory.model_dump() if memory else None,
        "benchmark": benchmark_name,
        "seed": args.seed,
    }
    # The commit of the code that runs (the venv's checkout, maybe not the current directory); "-dirty": uncommitted changes.
    git = ["git", "-C", str(Path(__file__).parent), "describe", "--always", "--dirty", "--abbrev=40"]
    commit = subprocess.run(git, capture_output=True, text=True).stdout.strip()
    run_json = out_dir / "run.json"
    if rows and run_json.exists():
        previous = json.loads(run_json.read_text())
        if "condition" in previous:  # written before a condition setting existed: that setting gets its default
            previous["condition"] = ConditionConfig.model_validate(previous["condition"]).model_dump()
        changed = [key for key, value in setup.items() if key in previous and previous[key] != value]
        if changed:
            raise SystemExit(f"{out_dir} has rows made with a different {', '.join(changed)}. Delete it to start over.")
    else:
        run_json.write_text(json.dumps({
            "run_id": run_id, **setup, "git_commit": commit, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, indent=2))

    # Resume: keep only complete rows (drops a half-written last line), then skip their tasks. Rows whose request
    # failed move to errors.jsonl, and their tasks run again.
    failed = [row for row in rows if "error" in row]
    if failed:
        with (out_dir / "errors.jsonl").open("a") as f:
            f.write("".join(json.dumps(row) + "\n" for row in failed))
        rows = [row for row in rows if "error" not in row]
    items_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    done = {row["idx"] for row in rows}

    tasks = {t.id: t for t in bench.load()}
    stream = load_stream(benchmark_name, args.seed)[:args.limit]
    condition = resolve_handoff(condition, len(stream))
    bank = None
    if memory:
        embedder = Embedder(load(ModelConfig, "models", memory.embedder))
        bank = MemoryBank(embedder, [tasks[task_id].prompt for task_id in stream], bench.DOMAIN, memory.top_k)
        for row in rows:
            if row.get("extractor"):
                bank.add(row["idx"], row["extractor"]["items"])
    # Without a handoff, the tasks phase 1's roles work on. Neither way to pick them changes when the run resumes.
    cutoffs = bank.stream_cutoffs(memory.batch_size) if condition.on_demand else None
    drawn = None
    if condition.at_random is not None:
        share = condition.at_random[benchmark_name][args.seed]
        drawn = set(np.random.RandomState(args.seed).permutation(len(stream))[:round(share * len(stream))].tolist())
    todo = [(idx, tasks[task_id]) for idx, task_id in enumerate(stream) if idx not in done]
    print(f"{run_id}: {len(done)} done, {len(todo)} to go")

    limit = asyncio.Semaphore(args.concurrency)

    with items_path.open("a") as out:
        async def solve(idx, task, start):
            number, phase = phase_at(condition, idx)
            async with limit:
                sources = bank.retrieve(idx, before=start) if bank else []
                memories = [item for source in sources for item in bank.items[source]]
                picked = cutoff = None
                if cutoffs is not None:  # on demand: phase 1's roles only work on a task that is new
                    cutoff = float(cutoffs[idx])
                    picked = not sources or bank.similarity(idx, sources[0]) < cutoff
                elif drawn is not None:  # at random: on a task that was drawn
                    picked = idx in drawn
                if picked is not None and not picked:
                    phase = condition.phase2  # any other task goes to phase 2's roles, and leaves no memory
                actors = [llms[role] for role in phase.actors]
                error = None
                try:
                    attempts = await asyncio.gather(*(reasoningbank.act(a, bench, task, memories, args.seed) for a in actors))
                except openai.APIError as e:  # one failed request fails this task, not the whole run
                    print(f"{task.id}: actor request failed, task counted wrong: {e}")
                    error = str(e)
                    attempts = [reasoningbank.Attempt([] if hasattr(bench, "solve") else "", "", []) for _ in actors]
                row = {
                    "run_id": run_id, "idx": idx, "task_id": task.id, "phase": number,
                    "memory_from": sources, "gold": task.gold,
                    "prompt": None if hasattr(bench, "solve") else bench.format_prompt(task, memories),  # the actor's input
                    **attempt_fields(bench, task, actors[0], attempts[0]),
                    "judge": None, "extractor": None,
                }
                if picked is not None:
                    row["new" if drawn is None else "drawn"] = picked
                    if cutoffs is not None:
                        row["cutoff"] = cutoff if np.isfinite(cutoff) else None  # None: none yet, every task is new
                if len(actors) > 1:
                    row["shadow"] = attempt_fields(bench, task, actors[1], attempts[1]) | {"judge": None}
                if error:
                    row["error"] = error
                elif phase.learn:
                    judge, extractor = llms[phase.judge], llms[phase.extractor]
                    try:
                        verdicts = await asyncio.gather(*(
                            reasoningbank.judge(judge, bench, task, a.text, args.seed, memory.max_tokens) for a in attempts
                        ))
                        if len(attempts) > 1:  # shadow mode: actors are [teacher, student] and the student extracts
                            items, extraction = await reasoningbank.contrast(
                                extractor, bench, task, attempts[1].text, verdicts[1], attempts[0].text, verdicts[0],
                                args.seed, memory.max_tokens,
                            )
                        else:
                            items, extraction = await reasoningbank.extract(
                                extractor, bench, task, attempts[0].text, verdicts[0], args.seed, memory.max_tokens
                            )
                    except openai.APIError as e:  # nothing learned from this task, the run goes on
                        print(f"{task.id}: judge/extractor request failed, nothing learned: {e}")
                        row["error"] = str(e)
                    else:
                        bank.add(idx, items)
                        row["judge"] = verdict_fields(judge, verdicts[0])
                        if len(attempts) > 1:
                            row["shadow"]["judge"] = verdict_fields(judge, verdicts[1])
                        row["extractor"] = {"model": extractor.model.name, "items": items, "output": extraction.text,
                                            "finish_reason": extraction.finish_reason,
                                            "tokens": token_counts([extraction])}
            out.write(json.dumps(row | {"git_commit": commit, "timestamp": time.time()}) + "\n")
            out.flush()

        for start, batch in itertools.groupby(todo, key=lambda item: batch_start(condition, memory, item[0])):
            await asyncio.gather(*(solve(idx, task, start) for idx, task in batch))

    rows = read_rows(items_path)
    half = len(stream) // 2
    first, second = [r for r in rows if r["idx"] < half], [r for r in rows if r["idx"] >= half]
    print(f"done: accuracy {accuracy(rows)}, first half {accuracy(first)}, second half {accuracy(second)}")
    if condition.on_demand:
        print(f"on demand: {sum(r['new'] for r in rows)} of {len(rows)} tasks were new")
    if condition.at_random is not None:
        print(f"at random: {sum(r['drawn'] for r in rows)} of {len(rows)} tasks were drawn")
    shadows = [r["shadow"] for r in rows if r.get("shadow")]
    if shadows:
        print(f"shadow ({shadows[0]['actor_model']}): accuracy {accuracy(shadows)}")
    for name, attempts in (("judge", rows), ("judge on the shadow's answers", shadows)):
        judged = [r for r in attempts if r.get("judge")]
        if judged:
            agreement = sum(bool(r["judge"]["success"]) == r["correct"] for r in judged) / len(judged)
            unreadable = sum(r["judge"]["success"] is None for r in judged)
            print(f"{name} agrees with the grader on {agreement:.3f} of {len(judged)} tasks ({unreadable} unreadable verdicts)")


if __name__ == "__main__":
    asyncio.run(main())
