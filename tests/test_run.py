import asyncio
import json
import sys
import zlib
from dataclasses import dataclass, replace

import httpx2
import numpy as np
import openai
import pytest

from handoff import embed, reasoningbank, run
from handoff.config import MemoryConfig, ModelConfig, load
from handoff.llm import Response

ITEM = "# Memory Item 1\n## Title Re-read\n## Description Always.\n## Content Re-read the findings before answering."
STUDENT, TEACHER = "student_gemma_think", "teacher_proxy"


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


def command(monkeypatch, condition, *more, benchmark="ddxplus"):
    """A run's command line. Both models are always named, as the paper's jobs do: a run uses its roles' models."""
    monkeypatch.setattr(sys, "argv", ["run", "--condition", condition, "--student", STUDENT, "--teacher", TEACHER,
                                      "--benchmark", benchmark, *more])


def read(out_dir) -> list[dict]:
    return sorted(run.read_rows(out_dir / "items.jsonl"), key=lambda r: r["idx"])


def test_baseline_run_resumes_without_duplicates(tmp_path, monkeypatch, capsys):
    """A previous run 'crashed' after 4 rows (one of them wrong, for the last task) and a half-written line.
    Rerunning must fill in every other stream position exactly once, and split accuracy by stream position."""
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    command(monkeypatch, "no_memory_student")
    items = tmp_path / f"no_memory_student_{STUDENT}_ddxplus_seed0" / "items.jsonl"
    items.parent.mkdir()
    previous = [{"idx": 1763, "correct": False}] + [{"idx": i, "correct": True} for i in range(3)]
    items.write_text("".join(json.dumps(row) + "\n" for row in previous) + '{"idx": 3, "corr')

    llm = use_fakes(monkeypatch)
    asyncio.run(run.main())

    rows = run.read_rows(items)
    assert sorted(r["idx"] for r in rows) == list(range(len(llm.gold_by_profile)))
    assert sum(not r["correct"] for r in rows) == 1
    assert "accuracy 0.999 (1764 tasks), first half 1.000 (882 tasks), second half 0.999 (882 tasks)" in capsys.readouterr().out


def test_reasoningbank_run_learns_from_every_earlier_task_and_resumes(tmp_path, monkeypatch):
    """Each task retrieves from the tasks before it, and a resumed run retrieves exactly what the first one did."""
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    command(monkeypatch, "full_stream_student", "--limit", "40")
    llm = use_fakes(monkeypatch)
    asyncio.run(run.main())

    out_dir = tmp_path / f"full_stream_student_{STUDENT}_ddxplus_seed0_limit40"
    rows = read(out_dir)
    memory = load(MemoryConfig, "memory", "reasoningbank")
    assert [r["idx"] for r in rows] == list(range(40))
    for r in rows:
        assert len(r["memory_from"]) == min(memory.top_k, r["idx"])
        assert all(source < r["idx"] for source in r["memory_from"])
        assert r["judge"]["success"] and r["extractor"]["items"] == [ITEM]
        assert r["transcript"] is None and (ITEM in r["prompt"][-1]["content"]) == bool(r["memory_from"])
    assert sum(ITEM in prompt for prompt in llm.prompts) == 39  # every task but the first

    # Crash in the middle of the stream, leaving a half-written line, then resume.
    (out_dir / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[:20]) + '{"idx": 20, "jud')
    asyncio.run(run.main())
    assert [r["memory_from"] for r in read(out_dir)] == [r["memory_from"] for r in rows]


def test_bfcl_conversations_run_like_any_task(tmp_path, monkeypatch):
    """On BFCL a task is a multi-turn conversation: the row keeps it instead of a prompt, and the memory items go
    into its system prompt."""
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    command(monkeypatch, "full_stream_student", "--limit", "24", benchmark="bfcl")
    llm = use_fakes(monkeypatch)
    asyncio.run(run.main())

    rows = read(tmp_path / f"full_stream_student_{STUDENT}_bfcl_seed0_limit24")
    assert [r["idx"] for r in rows] == list(range(24))
    for r in rows:
        assert r["prompt"] is None and r["transcript"].startswith("user: ") and r["texts"]
        assert r["actor_model"] == STUDENT and r["extractor"]["items"] == [ITEM]
    assert any(ITEM in prompt for prompt in llm.prompts)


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
    monkeypatch.setenv("HANDOFF_VLLM_URLS", "google/gemma-4-E4B-it=http://localhost/v1")  # the client is built but never called
    command(monkeypatch, "no_memory_student")
    out_dir = tmp_path / f"no_memory_student_{STUDENT}_ddxplus_seed0"
    out_dir.mkdir()
    (out_dir / "items.jsonl").write_text(json.dumps({"idx": 0, "correct": True}) + "\n")
    (out_dir / "run.json").write_text(json.dumps({"seed": 1}))
    with pytest.raises(SystemExit, match="different seed"):
        asyncio.run(run.main())


@pytest.mark.parametrize("argv, reason", [
    (["--condition", "no_memory_student"], "needs --student"),
    (["--condition", "no_memory_teacher", "--student", STUDENT], "needs --teacher"),
])
def test_unsupported_runs_exit_before_starting(argv, reason, tmp_path, monkeypatch):
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["run", "--benchmark", "ddxplus", *argv])
    use_fakes(monkeypatch)
    with pytest.raises(SystemExit, match=reason):
        asyncio.run(run.main())
    assert not list(tmp_path.iterdir())  # it stops before a results folder exists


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
        monkeypatch.setattr(sys, "argv", ["run", "--condition", condition, "--student", "student_gemma_think",
                                          "--benchmark", "ddxplus", "--limit", "20"])
        use_fakes(monkeypatch)
        asyncio.run(run.main())
        out_dir = tmp_path / f"{condition}_student_gemma_think_ddxplus_seed0_limit20"
        rows = run.read_rows(out_dir / "items.jsonl")
        failed = [r for r in rows if "error" in r]
        assert len(rows) == 20 and len(failed) == 1 and failed[0]["extractor"] is None

        monkeypatch.setattr(FakeLLM, "chat", answer)
        asyncio.run(run.main())
        rows = run.read_rows(out_dir / "items.jsonl")
        assert sorted(r["idx"] for r in rows) == list(range(20)) and not any("error" in r for r in rows)
        assert run.read_rows(out_dir / "errors.jsonl") == failed


def test_saved_embeddings_are_read_instead_of_loading_the_embedder(tmp_path, monkeypatch):
    """With $HANDOFF_EMBEDDINGS, a run reads the vectors handoff.embed saved there instead of loading the embedder,
    and retrieves exactly what the embedder itself would give; a missing file, or one made with another model, stops
    the run."""
    monkeypatch.setattr(embed, "Embedder", lambda model: FakeEmbedder())
    monkeypatch.setenv("HANDOFF_EMBEDDINGS", str(tmp_path / "embeddings"))
    monkeypatch.setattr(sys, "argv", ["embed", "--benchmark", "ddxplus", "--embedder", "embedder_qwen"])
    embed.main()

    command(monkeypatch, "full_stream_student", "--limit", "30")
    use_fakes(monkeypatch)
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path / "saved"))
    monkeypatch.setattr(run, "Embedder", lambda model: pytest.fail("the run loaded the embedder"))
    asyncio.run(run.main())
    name = f"full_stream_student_{STUDENT}_ddxplus_seed0_limit30"
    saved = read(tmp_path / "saved" / name)

    monkeypatch.delenv("HANDOFF_EMBEDDINGS")
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path / "loaded"))
    monkeypatch.setattr(run, "Embedder", lambda model: FakeEmbedder())
    asyncio.run(run.main())
    loaded = read(tmp_path / "loaded" / name)
    assert [r["memory_from"] for r in saved] == [r["memory_from"] for r in loaded] and any(r["memory_from"] for r in saved)

    monkeypatch.setenv("HANDOFF_EMBEDDINGS", str(tmp_path / "embeddings"))
    command(monkeypatch, "full_stream_student", "--limit", "30", benchmark="bfcl")  # its file was never made
    with pytest.raises(SystemExit, match="handoff.embed"):
        asyncio.run(run.main())
    with pytest.raises(SystemExit, match="was made with"):
        run.SavedEmbedder(tmp_path / "embeddings" / "ddxplus_embedder_qwen.npz", load(ModelConfig, "models", "teacher_proxy"))


def test_tasks_running_at_once_read_what_one_task_at_a_time_would(tmp_path, monkeypatch):
    """Requests take different times, so tasks finish out of order, and one task in four leaves no memory item.
    Every task still retrieves from the most similar earlier task that left items, as if the stream ran one task at
    a time. A run that resumes reads the same."""
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    command(monkeypatch, "full_stream_student", "--limit", "120")
    answer = FakeLLM.chat

    async def slow_chat(self, messages, seed, max_tokens=None):
        key = zlib.crc32(messages[-1]["content"].encode())
        await asyncio.sleep(key % 5 / 1000)
        response = await answer(self, messages, seed, max_tokens)
        if "# Memory Item i" in messages[0]["content"] and key % 4 == 0:
            return replace(response, text="")  # nothing to learn from this task
        return response

    monkeypatch.setattr(FakeLLM, "chat", slow_chat)
    use_fakes(monkeypatch)
    embedder = FakeEmbedder()
    monkeypatch.setattr(run, "Embedder", lambda model: embedder)
    asyncio.run(run.main())

    items = tmp_path / f"full_stream_student_{STUDENT}_ddxplus_seed0_limit120" / "items.jsonl"
    written = run.read_rows(items)
    rows = sorted(written, key=lambda r: r["idx"])
    assert [r["idx"] for r in rows] == list(range(120)) and [r["idx"] for r in written] != list(range(120))
    left = [bool(r["extractor"] and r["extractor"]["items"]) for r in rows]
    assert 0 < sum(left) < sum(r["extractor"] is not None for r in rows)  # some tasks learned from left nothing

    # The same stream one task at a time, from what each task left.
    tasks = {t.id: t for t in run.BENCHMARKS["ddxplus"].load()}
    vectors = embedder.embed([tasks[r["task_id"]].prompt for r in rows])
    similar = vectors @ vectors.T
    for i, r in enumerate(rows):
        source = max((j for j in range(i) if left[j]), key=lambda j: (similar[i, j], -j), default=None)
        assert r["memory_from"] == ([] if source is None else [source])

    items.write_text("".join(json.dumps(r) + "\n" for r in written[:50]))
    asyncio.run(run.main())
    assert [r["memory_from"] for r in read(items.parent)] == [r["memory_from"] for r in rows]
