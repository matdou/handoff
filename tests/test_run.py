import asyncio
import json
import sys
import zlib
from dataclasses import dataclass, replace

import httpx2
import numpy as np
import openai
import pytest

from handoff import reasoningbank, run
from handoff.config import ConditionConfig, MemoryConfig, ModelConfig, load
from handoff.llm import Response

ITEM = "# Memory Item 1\n## Title Re-read\n## Description Always.\n## Content Re-read the findings before answering."


@dataclass
class FakeLLM:
    """Answers each DDXPlus patient with the gold diagnosis (any other task with "Done."); as the judge it says
    success, as the extractor it writes ITEM. Every config gets a copy that shares `prompts`."""

    model: ModelConfig | None
    gold_by_profile: dict
    prompts: list  # the actor's conversations, as text

    async def chat(self, messages, seed, max_tokens=None):
        system = messages[0]["content"] if messages[0]["role"] == "system" else ""
        if "Status:" in system:
            text = "Thoughts: matches the findings.\nStatus: success"
        elif "# Memory Item i" in system:  # the extraction prompt's template (BFCL's system prompt can hold ITEM)
            text = f"The agent read the findings carefully.\n\n{ITEM}"
        else:
            prompt = "\n\n".join(m["content"] for m in messages)
            self.prompts.append(prompt)
            text = next((gold for profile, gold in self.gold_by_profile.items() if profile in prompt), "Done.")
        return Response(text, 1, 1, 0, "stop", 0.0)


class FakeEmbedder:
    def embed(self, texts, instruction=None):
        vectors = np.array([[1.0, zlib.crc32(t.encode()) % 1000] for t in texts])
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def use_fakes(monkeypatch) -> FakeLLM:
    llm = FakeLLM(None, {t.prompt: t.gold for t in run.BENCHMARKS["ddxplus"].load()}, [])
    monkeypatch.setattr(run, "make_llm", lambda model: replace(llm, model=model))
    monkeypatch.setattr(run, "Embedder", lambda model: FakeEmbedder())
    return llm


def test_baseline_run_resumes_without_duplicates(tmp_path, monkeypatch, capsys):
    """A previous run 'crashed' after 4 rows (one of them wrong, for the last task) and a half-written line.
    Rerunning must fill in every other stream position exactly once, and split accuracy by stream position."""
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["run", "--condition", "no_memory_student",
                                      "--model", "student_qwen", "--benchmark", "ddxplus"])  # --model: old name of --student
    items = tmp_path / "no_memory_student_student_qwen_ddxplus_seed0" / "items.jsonl"
    items.parent.mkdir()
    previous = [{"idx": 1763, "correct": False}] + [{"idx": i, "correct": True} for i in range(3)]
    items.write_text("".join(json.dumps(row) + "\n" for row in previous) + '{"idx": 3, "corr')

    llm = use_fakes(monkeypatch)
    asyncio.run(run.main())

    rows = run.read_rows(items)
    assert sorted(r["idx"] for r in rows) == list(range(len(llm.gold_by_profile)))
    assert sum(not r["correct"] for r in rows) == 1
    assert "accuracy 0.999 (1764 tasks), first half 1.000 (882 tasks), second half 0.999 (882 tasks)" in capsys.readouterr().out


def test_reasoningbank_run_learns_between_batches_and_resumes(tmp_path, monkeypatch):
    """Each task retrieves only from earlier batches, and a resumed run retrieves exactly what the first one did."""
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["run", "--condition", "full_stream_student", "--student", "student_gemma",
                                      "--benchmark", "ddxplus", "--limit", "40"])
    llm = use_fakes(monkeypatch)
    asyncio.run(run.main())

    items = tmp_path / "full_stream_student_student_gemma_ddxplus_seed0_limit40" / "items.jsonl"
    rows = sorted(run.read_rows(items), key=lambda r: r["idx"])
    memory = load(MemoryConfig, "memory", "reasoningbank")
    assert [r["idx"] for r in rows] == list(range(40))
    for r in rows:
        start = r["idx"] // memory.batch_size * memory.batch_size
        assert len(r["memory_from"]) == min(memory.top_k, start)
        assert all(source < start for source in r["memory_from"])
        assert r["judge"]["success"] and r["extractor"]["items"] == [ITEM]
    assert sum(ITEM in prompt for prompt in llm.prompts) == 40 - memory.batch_size

    # Crash in the middle of a batch, leaving a half-written line, then resume.
    items.write_text("".join(json.dumps(r) + "\n" for r in rows[:20]) + '{"idx": 20, "jud')
    asyncio.run(run.main())
    resumed = sorted(run.read_rows(items), key=lambda r: r["idx"])
    assert [r["memory_from"] for r in resumed] == [r["memory_from"] for r in rows]


@pytest.mark.parametrize("benchmark", run.BENCHMARKS)
def test_half_stream_run_freezes_memory_for_the_second_half(benchmark, tmp_path, monkeypatch):
    """On every benchmark (BFCL's multi-turn tasks included), the first half learns and the second half answers
    with memory items from it, without judging or extracting."""
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["run", "--condition", "half_stream_student", "--student", "student_gemma",
                                      "--benchmark", benchmark, "--limit", "40"])
    llm = use_fakes(monkeypatch)
    asyncio.run(run.main())

    items = tmp_path / f"half_stream_student_student_gemma_{benchmark}_seed0_limit40" / "items.jsonl"
    rows = sorted(run.read_rows(items), key=lambda r: r["idx"])
    first, second = rows[:20], rows[20:]
    assert all(r["phase"] == 1 and r["extractor"]["items"] == [ITEM] for r in first)
    assert all(r["phase"] == 2 and r["judge"] is None and r["extractor"] is None for r in second)
    assert all(len(r["memory_from"]) == 1 and r["memory_from"][0] < 20 for r in second)
    assert sum(ITEM in prompt for prompt in llm.prompts) >= 20  # BFCL tasks make one call per turn
    if hasattr(run.BENCHMARKS[benchmark], "solve"):  # multi-call benchmarks (BFCL, Mind2Web) record the conversation
        assert all(r["prompt"] is None and r["transcript"] for r in rows)
    else:
        assert all(r["transcript"] is None and (ITEM in r["prompt"][-1]["content"]) == bool(r["memory_from"])
                   for r in rows)


def test_roles_run_on_their_own_models(tmp_path, monkeypatch):
    """q3b_reverse_shadow: the student acts, the teacher judges and extracts."""
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["run", "--condition", "q3b_reverse_shadow", "--student", "student_gemma",
                                      "--teacher", "teacher_proxy", "--benchmark", "ddxplus", "--limit", "20"])
    use_fakes(monkeypatch)
    asyncio.run(run.main())

    items = tmp_path / "q3b_reverse_shadow_teacher_proxy_student_gemma_ddxplus_seed0_limit20" / "items.jsonl"
    rows = run.read_rows(items)
    assert len(rows) == 20
    assert all(r["actor_model"] == "student_gemma" for r in rows)
    assert all(r["judge"]["model"] == r["extractor"]["model"] == "teacher_proxy" for r in rows if r["phase"] == 1)


@pytest.mark.parametrize("benchmark", ["ddxplus", "bfcl", "mind2web_task"])
def test_shadow_run(benchmark, tmp_path, monkeypatch, capsys):
    """q3a_shadow: on the first half both models attempt every task with the same memory, the teacher judges both answers
    and the student's extractor sees both. The second half is the student alone, on frozen memory. It resumes like any run."""
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["run", "--condition", "q3a_shadow", "--student", "student_gemma",
                                      "--teacher", "teacher_proxy", "--benchmark", benchmark, "--limit", "40"])
    answer, calls = FakeLLM.chat, []

    async def recorded_chat(self, messages, seed, max_tokens=None):
        calls.append((self.model.name, messages))
        return await answer(self, messages, seed, max_tokens)

    monkeypatch.setattr(FakeLLM, "chat", recorded_chat)
    llm = use_fakes(monkeypatch)
    asyncio.run(run.main())

    items = tmp_path / f"q3a_shadow_teacher_proxy_student_gemma_{benchmark}_seed0_limit40" / "items.jsonl"
    rows = sorted(run.read_rows(items), key=lambda r: r["idx"])
    first, second = rows[:20], rows[20:]
    assert [r["idx"] for r in rows] == list(range(40))
    for r in first:
        assert r["phase"] == 1 and r["actor_model"] == "teacher_proxy" and r["shadow"]["actor_model"] == "student_gemma"
        assert r["judge"]["model"] == r["shadow"]["judge"]["model"] == "teacher_proxy"
        assert r["extractor"]["model"] == "student_gemma" and r["extractor"]["items"] == [ITEM]
        assert r["shadow"]["tokens"]["in"] > 0 and "correct" in r["shadow"]
        assert all(source < r["idx"] // 16 * 16 for source in r["memory_from"])
    for r in second:
        assert r["phase"] == 2 and r["actor_model"] == "student_gemma" and "shadow" not in r
        assert r["judge"] is None and r["extractor"] is None
        assert len(r["memory_from"]) == 1 and r["memory_from"][0] < 20
    # 16 tasks have no memory yet, the 24 others have it, for both actors in phase 1: at least 4 + 4 + 20 prompts hold it.
    assert sum(ITEM in prompt for prompt in llm.prompts) >= 28

    judge_calls = [m for name, m in calls if "Status:" in m[0]["content"]]
    extractor_calls = [(name, m) for name, m in calls if "# Memory Item i" in m[0]["content"]]
    assert len(judge_calls) == 40 and all(name == "student_gemma" for name, _ in extractor_calls)
    assert len(extractor_calls) == 20
    assert all("**Your trajectory:**" in m[1]["content"] and "**The stronger agent's trajectory:**" in m[1]["content"]
               for _, m in extractor_calls)
    out = capsys.readouterr().out
    assert "shadow (student_gemma): accuracy" in out and "judge on the shadow's answers agrees" in out
    if benchmark.startswith("mind2web"):
        assert "Mind2Web (40 tasks): element accuracy" in out and "shadow: Mind2Web (20 tasks)" in out  # phase 1 only

    items.write_text("".join(json.dumps(r) + "\n" for r in rows[:25]))
    asyncio.run(run.main())
    assert sorted(r["idx"] for r in run.read_rows(items)) == list(range(40))


def test_contrast_prompt_shows_both_attempts_and_verdicts():
    """The extractor reads the student's answer as its own, and the two share one trajectory's budget."""
    bench = run.BENCHMARKS["ddxplus"]
    task = bench.load()[0]
    captured = []

    class Capture:
        async def chat(self, messages, seed, max_tokens=None):
            captured.append(messages)
            return Response(ITEM, 1, 1, 0, "stop", 0.0)

    def verdict(success, thoughts):
        return reasoningbank.Verdict(success, thoughts, Response("", 1, 1, 0, "stop", 0.0))

    items, _ = asyncio.run(reasoningbank.contrast(
        Capture(), bench, task, "own answer", verdict(False, "wrong organ"), "x" * 20000, verdict(True, ""), 0, 64))

    prompt = captured[0][1]["content"]
    assert items == [ITEM]
    assert prompt.index("own answer") < prompt.index("wrong organ") < prompt.index("**The stronger agent's trajectory:**")
    assert "A reviewer says this attempt failed because: wrong organ" in prompt
    assert "A reviewer says this attempt succeeded." in prompt  # no reason given: the verdict still shows
    assert len(prompt) < reasoningbank.MAX_EXTRACTOR_INPUT_CHARS + len(bench.task_text(task)) + 200  # one trajectory's budget


def test_resume_refuses_rows_from_other_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    monkeypatch.setenv("HANDOFF_VLLM_URLS", "Qwen/Qwen3.5-9B=http://localhost/v1")  # the client is built but never called
    monkeypatch.setattr(sys, "argv", ["run", "--condition", "no_memory_student",
                                      "--student", "student_qwen", "--benchmark", "ddxplus"])
    out_dir = tmp_path / "no_memory_student_student_qwen_ddxplus_seed0"
    out_dir.mkdir()
    (out_dir / "items.jsonl").write_text(json.dumps({"idx": 0, "correct": True}) + "\n")
    (out_dir / "run.json").write_text(json.dumps({"seed": 1}))
    with pytest.raises(SystemExit, match="different seed"):
        asyncio.run(run.main())


@pytest.mark.parametrize("argv, reason", [
    (["--condition", "no_memory_student"], "needs --student"),
    (["--condition", "no_memory_teacher", "--student", "student_qwen"], "needs --teacher"),
    (["--condition", "q1_frozen", "--student", "student_gemma"], "needs --teacher"),
    (["--condition", "q3a_shadow", "--student", "student_gemma"], "needs --teacher"),
])
def test_unsupported_runs_exit_before_starting(argv, reason, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run", *argv])
    with pytest.raises(SystemExit, match=reason):
        asyncio.run(run.main())


MEMORY = MemoryConfig(name="m", embedder="e", top_k=1, batch_size=16, max_tokens=64)


@pytest.mark.parametrize("condition, positions, starts", [
    ("no_memory_student", [0, 499], [0, 0]),
    ("full_stream_student", [0, 15, 16, 499], [0, 0, 16, 496]),
    ("half_stream_student", [0, 249, 250, 499], [0, 240, 250, 250]),  # handoff at 0.5 of 500 tasks
    ("q1_frozen", [249, 250, 499], [240, 250, 250]),  # the frozen phase 2 is one batch
    ("q2_continue", [250, 265, 266, 499], [250, 250, 266, 490]),  # phase 2 learns: batches restart at the handoff
])
def test_batch_start(condition, positions, starts):
    c = run.resolve_handoff(load(ConditionConfig, "conditions", condition), 500)
    assert [run.batch_start(c, MEMORY if c.memory else None, i) for i in positions] == starts


def test_failed_request_fails_only_that_task(tmp_path, monkeypatch):
    """A request error (timeout, context overflow, ...) marks that task wrong, learns nothing from it, and the run
    carries on. Here the 5th request fails: an actor call, or a judge call in the learning run. Resuming moves the
    failed row to errors.jsonl and runs its task again."""
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    answer, calls = FakeLLM.chat, []

    async def flaky_chat(self, messages, seed, max_tokens=None):
        calls.append(1)
        if len(calls) == 5:
            raise openai.APITimeoutError(request=httpx2.Request("POST", "http://localhost/v1"))
        return await answer(self, messages, seed, max_tokens)

    for condition in ("no_memory_student", "full_stream_student"):
        calls.clear()
        monkeypatch.setattr(FakeLLM, "chat", flaky_chat)
        monkeypatch.setattr(sys, "argv", ["run", "--condition", condition, "--student", "student_gemma",
                                          "--benchmark", "ddxplus", "--limit", "20"])
        use_fakes(monkeypatch)
        asyncio.run(run.main())
        out_dir = tmp_path / f"{condition}_student_gemma_ddxplus_seed0_limit20"
        rows = run.read_rows(out_dir / "items.jsonl")
        failed = [r for r in rows if "error" in r]
        assert len(rows) == 20 and len(failed) == 1 and failed[0]["extractor"] is None

        monkeypatch.setattr(FakeLLM, "chat", answer)
        asyncio.run(run.main())
        rows = run.read_rows(out_dir / "items.jsonl")
        assert sorted(r["idx"] for r in rows) == list(range(20)) and not any("error" in r for r in rows)
        assert run.read_rows(out_dir / "errors.jsonl") == failed


def test_mind2web_run_grades_every_step(tmp_path, monkeypatch, capsys):
    """A model that always gives the demonstration's action succeeds on every step whose target is among the
    candidates, and fails the others; the run prints MindAct's metrics. Rows regrade to the same result."""
    from handoff.bench import mind2web

    bench = run.BENCHMARKS["mind2web_task"]
    gold = {}
    for task in bench.load():
        for i, step in enumerate(task.gold):
            target = (step["targets"] or ["none"])[0]
            gold[mind2web.step_messages(task, i, [])[1]["content"]] = mind2web.format_action(step["op"], target, step["value"])
    calls = []

    async def gold_chat(self, messages, seed, max_tokens=None):
        calls.append(messages)
        return Response(gold[messages[-1]["content"]], 1, 1, 0, "stop", 0.0)

    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["run", "--condition", "no_memory_student", "--student", "student_gemma",
                                      "--benchmark", "mind2web_task", "--limit", "20"])
    use_fakes(monkeypatch)
    monkeypatch.setattr(FakeLLM, "chat", gold_chat)
    asyncio.run(run.main())

    tasks = {t.id: t for t in bench.load()}
    rows = run.read_rows(tmp_path / "no_memory_student_student_gemma_mind2web_task_seed0_limit20" / "items.jsonl")
    assert len(rows) == 20 and len(calls) == sum(len(tasks[r["task_id"]].gold) for r in rows)  # every step is asked
    for r in rows:
        shown = [bool(step["targets"]) for step in r["gold"]]
        assert r["extracted_answer"]["step_success"] == [int(s) for s in shown]
        assert r["correct"] == all(shown) and r["n_calls"] == len(shown) and len(r["texts"]) == len(shown)
        assert r["transcript"].count("## Step ") == len(shown)
        assert bench.grade(tasks[r["task_id"]], r["prediction"]).extracted == r["extracted_answer"]  # as regrade does
    assert "Mind2Web (20 tasks): element accuracy" in capsys.readouterr().out
