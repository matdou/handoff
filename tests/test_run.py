import asyncio
import json
import sys
import zlib

import httpx2
import numpy as np
import openai
import pytest

from handoff import run
from handoff.config import ConditionConfig, MemoryConfig, load
from handoff.llm import Response

ITEM = "# Memory Item 1\n## Title Re-read\n## Description Always.\n## Content Re-read the findings before answering."


class FakeLLM:
    """Answers each patient with the gold diagnosis; as the judge it says success, as the extractor it writes ITEM."""

    def __init__(self, gold_by_profile):
        self.gold_by_profile = gold_by_profile
        self.prompts = []

    async def chat(self, messages, seed, max_tokens=None):
        system = messages[0]["content"] if messages[0]["role"] == "system" else ""
        if "Status:" in system:
            text = "Thoughts: matches the findings.\nStatus: success"
        elif "Memory Item" in system:
            text = f"The agent read the findings carefully.\n\n{ITEM}"
        else:
            prompt = messages[-1]["content"]
            self.prompts.append(prompt)
            text = next(gold for profile, gold in self.gold_by_profile.items() if profile in prompt)
        return Response(text, 1, 1, 0, "stop", 0.0)


class FakeEmbedder:
    def embed(self, texts, instruction=None):
        vectors = np.array([[1.0, zlib.crc32(t.encode()) % 1000] for t in texts])
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def use_fakes(monkeypatch) -> FakeLLM:
    llm = FakeLLM({t.prompt: t.gold for t in run.BENCHMARKS["ddxplus"].load()})

    def make_llm(model):
        llm.model = model
        return llm

    monkeypatch.setattr(run, "make_llm", make_llm)
    monkeypatch.setattr(run, "make_embedder", lambda model: FakeEmbedder())
    return llm


def test_baseline_run_resumes_without_duplicates(tmp_path, monkeypatch, capsys):
    """A previous run 'crashed' after 4 rows (one of them wrong, for the last task) and a half-written line.
    Rerunning must fill in every other stream position exactly once, and split accuracy by stream position."""
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["run", "--condition", "no_memory_student",
                                      "--model", "student_qwen", "--benchmark", "ddxplus"])
    items = tmp_path / "no_memory_student_student_qwen_ddxplus_seed0" / "items.jsonl"
    items.parent.mkdir()
    previous = [{"idx": 1763, "correct": False}] + [{"idx": i, "correct": True} for i in range(3)]
    items.write_text("".join(json.dumps(row) + "\n" for row in previous) + '{"idx": 3, "corr')

    llm = use_fakes(monkeypatch)
    asyncio.run(run.main())

    rows = run.read_rows(items)
    assert sorted(r["idx"] for r in rows) == list(range(len(llm.gold_by_profile)))
    assert sum(not r["correct"] for r in rows) == 1
    assert "done: accuracy 0.999 (1764 tasks)\n" in capsys.readouterr().out  # no handoff: no split


def test_reasoningbank_run_learns_between_batches_and_resumes(tmp_path, monkeypatch):
    """Each task retrieves only from earlier batches, and a resumed run retrieves exactly what the first one did."""
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["run", "--condition", "full_stream_student", "--model", "student_gemma",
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


def test_half_stream_run_freezes_memory_for_the_second_half(tmp_path, monkeypatch):
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["run", "--condition", "half_stream_student", "--model", "student_gemma",
                                      "--benchmark", "ddxplus", "--limit", "40"])
    use_fakes(monkeypatch)
    asyncio.run(run.main())

    items = tmp_path / "half_stream_student_student_gemma_ddxplus_seed0_limit40" / "items.jsonl"
    rows = sorted(run.read_rows(items), key=lambda r: r["idx"])
    first, second = rows[:20], rows[20:]
    assert all(r["phase"] == 1 and r["extractor"]["items"] == [ITEM] for r in first)
    assert all(r["phase"] == 2 and r["judge"] is None and r["extractor"] is None for r in second)
    assert all(len(r["memory_from"]) == 1 and r["memory_from"][0] < 20 for r in second)


def test_resume_refuses_rows_from_other_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    monkeypatch.setenv("HANDOFF_BASE_URL", "http://localhost/v1")  # the client is built but never called
    monkeypatch.setattr(sys, "argv", ["run", "--condition", "no_memory_student",
                                      "--model", "student_qwen", "--benchmark", "ddxplus"])
    out_dir = tmp_path / "no_memory_student_student_qwen_ddxplus_seed0"
    out_dir.mkdir()
    (out_dir / "items.jsonl").write_text(json.dumps({"idx": 0, "correct": True}) + "\n")
    (out_dir / "run.json").write_text(json.dumps({"seed": 1}))
    with pytest.raises(SystemExit, match="different seed"):
        asyncio.run(run.main())


@pytest.mark.parametrize("argv, reason", [
    (["--condition", "no_memory_student"], "needs --model"),
    (["--condition", "q1_frozen", "--model", "student_gemma"], "needs --teacher"),
    (["--condition", "q3a_shadow", "--model", "student_gemma", "--teacher", "student_gemma"], "several actors"),
])
def test_unsupported_runs_exit_before_starting(argv, reason, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run", *argv])
    with pytest.raises(SystemExit, match=reason):
        asyncio.run(run.main())


MEMORY = MemoryConfig(name="m", embedder="e", top_k=1, batch_size=16, max_tokens=64)


@pytest.mark.parametrize("condition, positions, starts", [
    ("no_memory_student", [0, 499], [0, 0]),
    ("full_stream_student", [0, 15, 16, 499], [0, 0, 16, 496]),
    ("q1_frozen", [99, 100, 499], [96, 100, 100]),  # handoff at 100; the frozen phase 2 is one batch
    ("q2_continue", [100, 115, 116, 499], [100, 100, 116, 484]),  # phase 2 learns: batches restart at the handoff
    ("half_stream_student", [0, 249, 250, 499], [0, 240, 250, 250]),  # handoff at 0.5 of 500 tasks
])
def test_batch_start(condition, positions, starts):
    c = run.resolve_handoff(load(ConditionConfig, "conditions", condition), 500)
    assert [run.batch_start(c, MEMORY if c.memory else None, i) for i in positions] == starts


def test_failed_request_fails_only_that_task(tmp_path, monkeypatch):
    """A request error (timeout, context overflow, ...) marks that task wrong and the run carries on."""
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["run", "--condition", "no_memory_student", "--model", "student_gemma",
                                      "--benchmark", "ddxplus", "--limit", "20"])
    llm = use_fakes(monkeypatch)
    answer = llm.chat
    calls = []

    async def flaky_chat(messages, seed, max_tokens=None):
        calls.append(1)
        if len(calls) == 5:
            raise openai.APITimeoutError(request=httpx2.Request("POST", "http://localhost/v1"))
        return await answer(messages, seed, max_tokens)

    llm.chat = flaky_chat
    asyncio.run(run.main())
    rows = run.read_rows(tmp_path / "no_memory_student_student_gemma_ddxplus_seed0_limit20" / "items.jsonl")
    assert len(rows) == 20 and sum(not r["correct"] for r in rows) == 1
    assert [r for r in rows if "error" in r][0]["correct"] is False


def test_summary_splits_at_the_handoff(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["run", "--condition", "q1_frozen", "--model", "student_gemma",
                                      "--teacher", "student_gemma", "--benchmark", "ddxplus", "--limit", "120"])
    use_fakes(monkeypatch)
    asyncio.run(run.main())
    assert "before handoff 1.000 (100 tasks), after handoff 1.000 (20 tasks)" in capsys.readouterr().out
