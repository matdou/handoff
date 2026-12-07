"""Run a condition over one benchmark stream and write one JSONL row per task.

Usage (inside serve_and_run.sbatch, so a vLLM server is up for each model):
  python -m handoff.run --condition q3a_on_demand_teacher_no_memory --student student_gemma_think \
    --teacher teacher_proxy --benchmark ddxplus --seed 0

The condition says which role (student or teacher) acts, judges and extracts; --student and --teacher pick each role's
model from configs/models/. With memory (ReasoningBank), each task first retrieves the memory items learned from the
most similar earlier task. In a learning phase, the judge then labels the answer and the extractor turns it into new
memory items, saved in the task's row.
The stream runs as if one task at a time: a task retrieves from what every task before it left. To save time, up to
--concurrency tasks run at once, and a task first waits for the earlier tasks it would retrieve from
(MemoryBank.retrieve), so it reads the same memory items either way.
In shadow mode (two actors), the teacher and the student both attempt a task, the teacher without the memory items and
the student with them, the judge labels both answers and the student's extractor contrasts them. The row is the
teacher's; the student's attempt is in "shadow".
A condition with a phase 2 shares the stream between the two phases: phase 1's roles work on some tasks, and phase 2's
(the student alone) answer the others with the memory items, and nothing is learned from those.
- On demand (q3a_on_demand_teacher_no_memory, and on_demand_student without the teacher), phase 1 gets the tasks that
  are new. The memory config's trigger decides: a reranker reads the task and its closest stored task (the one
  retrieval picks), and the task is new unless it says yes, or when nothing is stored yet. The row's "new" says which
  way its task went, and "trigger" what the reranker read and its probability of yes.
- At random (q3a_at_random_teacher_no_memory), phase 1 gets a share of the tasks drawn with the seed, whatever the
  tasks are. The row's "drawn" says which.
- Unsure (q3a_unsure_probability, q3a_unsure_stated), the trigger a cascade uses: the student answers every task first,
  with the memory items, and phase 1 gets the tasks whose answer it is least sure of, by the mean log-probability of
  the answer's tokens or by the probability it states when asked. The cut comes from a pass of the student alone over
  the same stream (no_memory_student_confidence, which records both), so that pass runs first. The row's "unsure" says
  which way its task went and "confidence" what was read.
With $HANDOFF_EMBEDDINGS set, a run reads the embeddings `python -m handoff.embed` saved there instead of loading the
embedder. Rerunning the same command resumes: tasks that already have a row are skipped.
"""

import argparse
import asyncio
import json
import os
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import openai

from handoff import reasoningbank
from handoff.bench import BENCHMARKS
from handoff.bench.streams import load_stream
from handoff.config import ConditionConfig, MemoryConfig, ModelConfig, load
from handoff.llm import Embedder, Reranker, SavedEmbedder, make_llm, token_counts
from handoff.memory import MemoryBank


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--condition", required=True)
    p.add_argument("--student", help="model config for the student role, e.g. student_gemma_think")
    p.add_argument("--teacher", help="model config for the teacher role, e.g. teacher_proxy")
    p.add_argument("--benchmark", required=True)
    p.add_argument("--seed", type=int, default=0, help="stream order and sampling seed")
    p.add_argument("--concurrency", type=int, default=16, help="tasks in flight at once (the results don't depend on it)")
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


def accuracy(rows: list[dict]) -> str:
    return f"{sum(r['correct'] for r in rows) / len(rows):.3f} ({len(rows)} tasks)" if rows else "n/a"


def logprob_fields(responses) -> dict:
    """The mean log-probability of the answer's tokens and of every output token, over the calls of an attempt that
    were asked for them, and in how many of those calls the answer was found among the tokens."""
    read = [r.logprob for r in responses if r.logprob]
    fields = {}
    for part in ("answer", "output"):
        total, tokens = sum(l[part][0] for l in read), sum(l[part][1] for l in read)
        fields |= {part: total / tokens if tokens else None, f"{part}_tokens": tokens}
    return fields | {"found": sum(l["found"] for l in read), "calls": len(read)}


async def read_confidence(student, bench, task, attempt: reasoningbank.Attempt, signals, seed: int) -> dict:
    """The student's confidence in its answer, by each signal asked for (ConditionConfig.confidence)."""
    read = {}
    if "probability" in signals:
        read["probability"] = logprob_fields(attempt.responses)["answer"]
    if "stated" in signals:
        stated, response = await reasoningbank.confidence(student, bench, task, attempt.text, seed)
        read |= {"stated": stated, "output": response.text, "tokens": token_counts([response]),
                 "latency_s": response.latency_s}
    return read


def signal_value(confidence: dict, signal: str) -> float:
    """The confidence by one signal; an answer without one counts as the least sure there is."""
    value = confidence.get(signal)
    return float("-inf") if value is None else float(value)


def unsure_cut(condition: ConditionConfig, student: str, benchmark: str, seed: int, limit: int | None, n_tasks: int) -> float:
    """The confidence at or under which the student counts as unsure of an answer (UnsureConfig): of the values its
    pass alone over the same stream recorded, the one that comes closest to sending the condition's share of that
    pass's tasks."""
    run_id = f"{condition.unsure.calibration}_{student}_{benchmark}_seed{seed}" + (f"_limit{limit}" if limit else "")
    rows = [r for r in read_rows(Path(os.environ["HANDOFF_RESULTS"]) / run_id / "items.jsonl") if "error" not in r]
    if len(rows) != n_tasks:
        raise SystemExit(f"{condition.name} reads its cut from {run_id}, which has {len(rows)} of {n_tasks} rows: run it first.")
    values = np.array([signal_value(r["confidence"], condition.unsure.signal) for r in rows])
    if np.isinf(values).mean() > 0.05:
        raise SystemExit(f"{run_id} has no {condition.unsure.signal} confidence for {int(np.isinf(values).sum())} of its tasks.")
    target = round(condition.unsure.share[benchmark][seed] * n_tasks)
    cuts = np.unique(values[np.isfinite(values)])
    return float(cuts[np.argmin([abs(int((values <= cut).sum()) - target) for cut in cuts])])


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
        **({"logprob": logprob_fields(responses)} if any(r.logprob for r in responses) else {}),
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
    bench = BENCHMARKS[args.benchmark]
    shares = condition.at_random if condition.at_random is not None else condition.unsure.share if condition.unsure else None
    if shares is not None and args.seed >= len(shares.get(args.benchmark, [])):
        raise SystemExit(f"{condition.name} has no share of the tasks for {args.benchmark}, seed {args.seed}.")

    run_id = f"{condition.name}_{'_'.join(llm.model.name for llm in llms.values())}_{args.benchmark}_seed{args.seed}"
    if args.limit:
        run_id += f"_limit{args.limit}"
    out_dir = Path(os.environ["HANDOFF_RESULTS"]) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    items_path = out_dir / "items.jsonl"

    rows = read_rows(items_path)
    stream = load_stream(args.benchmark, args.seed)[:args.limit]
    # The student's confidence in its answers: which signals a run reads, and on demand by them, the cut.
    signals = ("probability", "stated") if condition.confidence else (condition.unsure.signal,) if condition.unsure else ()
    cut = None
    if condition.unsure:
        cut = unsure_cut(condition, llms["student"].model.name, args.benchmark, args.seed, args.limit, len(stream))

    # run.json records the setup that made the rows; resuming them with other settings would mix two runs.
    setup = {
        "condition": condition.model_dump(),
        "models": {role: llm.model.model_dump() for role, llm in llms.items()},
        "memory": memory.model_dump() if memory else None,
        "benchmark": args.benchmark,
        "seed": args.seed,
        **({"unsure_cut": cut} if cut is not None else {}),
    }
    # The commit of the code that runs (the venv's checkout, maybe not the current directory); "-dirty": uncommitted changes.
    git = ["git", "-C", str(Path(__file__).parent), "describe", "--always", "--dirty", "--abbrev=40"]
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
    texts = [tasks[task_id].prompt for task_id in stream]  # what the embedder (and the trigger's reranker) reads
    bank = None
    if memory:
        model = load(ModelConfig, "models", memory.embedder)
        if os.environ.get("HANDOFF_EMBEDDINGS"):
            saved = Path(os.environ["HANDOFF_EMBEDDINGS"]) / f"{args.benchmark}_{memory.embedder}.npz"
            if not saved.exists():
                raise SystemExit(f"no {saved}: make it with python -m handoff.embed, or unset HANDOFF_EMBEDDINGS")
            embedder = SavedEmbedder(saved, model)
        else:
            embedder = Embedder(model)
        bank = MemoryBank(embedder, texts, bench.DOMAIN, memory.top_k)
        for row in rows:
            bank.add(row["idx"], row["extractor"]["items"] if row.get("extractor") else [])
    # The tasks phase 1's roles work on. No way to pick them changes when the run resumes.
    reranker = drawn = None
    if condition.on_demand:
        reranker = Reranker(load(ModelConfig, "models", memory.trigger.reranker))
    if condition.at_random is not None:
        share = condition.at_random[args.benchmark][args.seed]
        drawn = set(np.random.RandomState(args.seed).permutation(len(stream))[:round(share * len(stream))].tolist())
    todo = [(idx, tasks[task_id]) for idx, task_id in enumerate(stream) if idx not in done]
    print(f"{run_id}: {len(done)} done, {len(todo)} to go")

    limit = asyncio.Semaphore(args.concurrency)

    with items_path.open("a") as out:
        async def solve(idx, task):
            phase, picked = condition.phase1, None
            if drawn is not None:  # at random: phase 1's roles only work on a task that was drawn
                picked = idx in drawn
            if bank and (picked is False or not phase.learn):
                bank.add(idx, [])  # it will leave no memory: no later task waits for it
            sources = await bank.retrieve(idx) if bank else []
            memories = [item for source in sources for item in bank.items[source]]
            trigger = None
            if reranker is not None:  # on demand: new unless the closest stored task's learnings apply, says the reranker
                trigger = {"source": None, "similarity": None, "p_yes": None}  # nothing stored yet: new
                if sources:
                    p_yes = reranker.yes_probability(memory.trigger.instruction, task.prompt, texts[sources[0]])
                    trigger = {"source": sources[0], "similarity": bank.similarity(idx, sources[0]), "p_yes": p_yes}
                picked = not (trigger["p_yes"] or 0) > 0.5
                if not picked:
                    bank.add(idx, [])  # it will leave no memory: no later task waits for it
            if picked is False:
                phase = condition.phase2  # any other task goes to phase 2's roles, and leaves no memory
            items = []
            async with limit:
                error = first = confidence = None
                try:
                    if signals:  # the student answers first, and its confidence in that answer is read
                        student = replace(llms["student"], logprobs="probability" in signals)
                        first = await reasoningbank.act(student, bench, task, memories, args.seed)
                        confidence = await read_confidence(llms["student"], bench, task, first, signals, args.seed)
                    if cut is not None:  # unsure: at or under the cut, the task goes to phase 1's roles
                        picked = signal_value(confidence, condition.unsure.signal) <= cut
                        confidence["cut"] = cut
                        if not picked:
                            phase = condition.phase2
                            if bank:
                                bank.add(idx, [])  # it will leave no memory: no later task waits for it
                except openai.APIError as e:
                    print(f"{task.id}: the student's first answer failed, task counted wrong: {e}")
                    error = str(e)
                actors = [llms[role] for role in phase.actors]
                # The teacher answers without the memory items (the student's notes); the student reads them.
                reads = [[] if role == "teacher" else memories for role in phase.actors]

                async def attempt(role, actor, read):  # the student's first answer is its attempt
                    if role == "student" and first is not None:
                        return first
                    return await reasoningbank.act(actor, bench, task, read, args.seed)

                attempts = None
                if not error:
                    try:
                        attempts = await asyncio.gather(*(attempt(*each) for each in zip(phase.actors, actors, reads)))
                    except openai.APIError as e:  # one failed request fails this task, not the whole run
                        print(f"{task.id}: actor request failed, task counted wrong: {e}")
                        error = str(e)
                if attempts is None:
                    attempts = [reasoningbank.Attempt([] if hasattr(bench, "solve") else "", "", []) for _ in actors]
                row = {
                    "run_id": run_id, "idx": idx, "task_id": task.id, "memory_from": sources, "gold": task.gold,
                    "prompt": None if hasattr(bench, "solve") else bench.format_prompt(task, reads[0]),  # the actor's input
                    **attempt_fields(bench, task, actors[0], attempts[0]),
                    "judge": None, "extractor": None,
                }
                if confidence is not None:
                    row["confidence"] = confidence
                if picked is not None:
                    row["drawn" if drawn is not None else "unsure" if condition.unsure else "new"] = picked
                    if trigger is not None:
                        row["trigger"] = trigger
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
                        row["judge"] = verdict_fields(judge, verdicts[0])
                        if len(attempts) > 1:
                            row["shadow"]["judge"] = verdict_fields(judge, verdicts[1])
                        row["extractor"] = {"model": extractor.model.name, "items": items, "output": extraction.text,
                                            "finish_reason": extraction.finish_reason, "tokens": token_counts([extraction])}
            out.write(json.dumps(row | {"git_commit": commit, "timestamp": time.time()}) + "\n")
            out.flush()
            if bank:  # once its row is written, so a run that resumes finds the items later tasks read
                bank.add(idx, items)

        await asyncio.gather(*(solve(idx, task) for idx, task in todo))

    rows = read_rows(items_path)
    half = len(stream) // 2
    first, second = [r for r in rows if r["idx"] < half], [r for r in rows if r["idx"] >= half]
    print(f"done: accuracy {accuracy(rows)}, first half {accuracy(first)}, second half {accuracy(second)}")
    if condition.on_demand:
        print(f"on demand: {sum(r['new'] for r in rows)} of {len(rows)} tasks were new")
    if condition.at_random is not None:
        print(f"at random: {sum(r['drawn'] for r in rows)} of {len(rows)} tasks were drawn")
    if condition.unsure:
        print(f"unsure: the student was at or under the cut ({cut:.4g}) on {sum(bool(r.get('unsure')) for r in rows)} of {len(rows)} tasks")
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
