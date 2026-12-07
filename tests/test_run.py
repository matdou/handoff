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
NOTE = "Re-read the findings before answering."
STUDENT, TEACHER = "student_gemma_think", "teacher_proxy"
METHOD = "q3a_on_demand_teacher_no_memory"


@dataclass
class FakeLLM:
    """Answers each DDXPlus patient with the gold diagnosis (any other task with "Done."); as the judge it says
    success, as the extractor it writes ITEM. Every config gets a copy that shares `prompts`."""

    model: ModelConfig | None
    gold_by_profile: dict
    prompts: list  # the actor's conversations, as text
    logprobs: bool = False  # asked for its tokens' log-probabilities: an answer's depend on its patient alone

    def sure(self, text: str) -> float:
        """How sure the model is of its answer to the patient in the text, from 0 to 1: the same whatever notes it read."""
        return zlib.crc32(next(profile for profile in self.gold_by_profile if profile in text).encode()) % 1000 / 1000

    async def chat(self, messages, seed, max_tokens=None):
        system = messages[0]["content"] if messages[0]["role"] == "system" else ""
        if "Probability:" in system:  # the confidence it states in an answer, asked in one more call
            return Response(f"Probability: {self.sure(messages[1]['content']):.3f}", 1, 1, 0, "stop", 0.0)
        if "Status:" in system:
            text = "Thoughts: matches the findings.\nStatus: success"
        elif "# Memory Item i" in system:  # the extraction prompt's template (BFCL's system prompt can hold ITEM)
            text = f"The agent read the findings carefully.\n\n{ITEM}"
        else:
            prompt = "\n\n".join(m["content"] for m in messages)
            self.prompts.append(prompt)
            text = next((gold for profile, gold in self.gold_by_profile.items() if profile in prompt), "Done.")
            if self.logprobs:  # two answer tokens after three of thinking
                answer = 2 * (self.sure(prompt) - 1)
                return Response(text, 1, 1, 0, "stop", 0.0, {"answer": [answer, 2], "output": [answer - 3, 5], "found": True})
        return Response(text, 1, 1, 0, "stop", 0.0)


class FakeEmbedder:
    def embed(self, texts, instruction=None):
        vectors = np.array([[1.0, zlib.crc32(t.encode()) % 1000] for t in texts])
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class TypeEmbedder:
    """One axis per diagnosis: a patient is as similar as can be to any patient with the same diagnosis, and not at
    all to the others."""

    def __init__(self, gold_by_profile: dict):
        self.gold_by_profile = gold_by_profile
        self.axis = {gold: i for i, gold in enumerate(sorted(set(gold_by_profile.values())))}

    def embed(self, texts, instruction=None):
        return np.eye(len(self.axis))[[self.axis[self.gold_by_profile[t]] for t in texts]]


class FakeReranker:
    """Says yes (the learnings apply) when the stored task has the arriving task's diagnosis, and no otherwise."""

    def __init__(self, gold_by_profile: dict):
        self.gold_by_profile = gold_by_profile
        self.instructions = set()

    def yes_probability(self, instruction, query, document):
        self.instructions.add(instruction)
        return 0.9 if self.gold_by_profile[query] == self.gold_by_profile[document] else 0.1


def use_fakes(monkeypatch) -> FakeLLM:
    llm = FakeLLM(None, {t.prompt: t.gold for t in run.BENCHMARKS["ddxplus"].load()}, [])
    monkeypatch.setattr(run, "make_llm", lambda model: replace(llm, model=model))
    monkeypatch.setattr(run, "Embedder", lambda model: FakeEmbedder())
    monkeypatch.setattr(run, "Reranker", lambda model: FakeReranker(llm.gold_by_profile))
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


def test_the_teacher_works_on_the_new_tasks(tmp_path, monkeypatch, capsys):
    """The method. A task is new unless the reranker says yes about it and its closest stored task. Here a task is as
    similar as can be to the tasks of its diagnosis, and the reranker says yes when the two share the diagnosis: the
    first task of each diagnosis is new, from the start of the stream. On a new task both models attempt it, the
    teacher without the notes and the student with them, the teacher judges both answers and the student's extractor
    reads both. The student answers the others alone with the notes of their diagnosis, and they leave none. The row
    keeps what the reranker read and said, and a run that resumes decides the same."""
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    command(monkeypatch, METHOD, "--limit", "120")
    answer, calls = FakeLLM.chat, []

    async def recorded_chat(self, messages, seed, max_tokens=None):
        calls.append((self.model.name, messages))
        return await answer(self, messages, seed, max_tokens)

    monkeypatch.setattr(FakeLLM, "chat", recorded_chat)
    llm = use_fakes(monkeypatch)
    reranker = FakeReranker(llm.gold_by_profile)
    monkeypatch.setattr(run, "Reranker", lambda model: reranker)
    monkeypatch.setattr(run, "Embedder", lambda model: TypeEmbedder(llm.gold_by_profile))
    asyncio.run(run.main())

    out_dir = tmp_path / f"{METHOD}_{TEACHER}_{STUDENT}_ddxplus_seed0_limit120"
    rows = read(out_dir)
    golds = [r["gold"] for r in rows]
    new = [gold not in golds[:i] for i, gold in enumerate(golds)]
    assert [r["new"] for r in rows] == new and any(new[60:]) and not all(new[60:])
    assert rows[0]["trigger"] == {"source": None, "similarity": None, "p_yes": None}
    for r in rows:
        prompt = "\n\n".join(m["content"] for m in r["prompt"])
        if r["idx"]:
            source = r["trigger"]["source"]
            assert r["memory_from"] == [source] and rows[source]["new"]
            assert r["trigger"]["p_yes"] == (0.9 if rows[source]["gold"] == r["gold"] else 0.1)
            assert r["trigger"]["similarity"] == (1.0 if rows[source]["gold"] == r["gold"] else 0.0)
        if r["new"]:
            assert r["actor_model"] == TEACHER and NOTE not in prompt  # the counted answer: the teacher's, without notes
            assert r["shadow"]["actor_model"] == STUDENT and "correct" in r["shadow"]
            assert r["judge"]["model"] == r["shadow"]["judge"]["model"] == TEACHER
            assert r["extractor"]["model"] == STUDENT and r["extractor"]["items"] == [ITEM]
            if r["memory_from"]:  # the student's own attempt reads the notes
                profile = next(p for p in llm.gold_by_profile if p in prompt)
                assert any(profile in p and NOTE in p for p in llm.prompts)
        else:
            assert r["actor_model"] == STUDENT and "shadow" not in r and NOTE in prompt
            assert r["judge"] is None and r["extractor"] is None
    extractions = [(name, m) for name, m in calls if "# Memory Item i" in m[0]["content"]]
    assert len(extractions) == sum(new) and all(name == STUDENT for name, _ in extractions)
    assert all("**Your trajectory:**" in m[1]["content"] and "**The stronger agent's trajectory:**" in m[1]["content"]
               for _, m in extractions)
    assert sum("Status:" in m[0]["content"] for _, m in calls) == 2 * sum(new)
    setup = json.loads((out_dir / "run.json").read_text())
    assert setup["condition"]["on_demand"] is True and reranker.instructions == {setup["memory"]["trigger"]["instruction"]}
    out = capsys.readouterr().out
    assert f"on demand: {sum(new)} of 120 tasks were new" in out
    assert f"shadow ({STUDENT}): accuracy" in out and "judge on the shadow's answers agrees" in out

    (out_dir / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[:40]))
    asyncio.run(run.main())
    fields = lambda r: (r["new"], r["trigger"], r["memory_from"])
    assert [fields(r) for r in read(out_dir)] == [fields(r) for r in rows]


def test_bfcl_conversations_run_like_any_task(tmp_path, monkeypatch):
    """On BFCL a task is a multi-turn conversation: the row keeps it instead of a prompt, and the memory items go
    into its system prompt. Here the reranker calls about half of the tasks new."""
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    command(monkeypatch, METHOD, "--limit", "24", benchmark="bfcl")
    llm = use_fakes(monkeypatch)

    class Half:  # says yes about half of the tasks, whatever is stored
        def yes_probability(self, instruction, query, document):
            return zlib.crc32(query.encode()) % 2

    monkeypatch.setattr(run, "Reranker", lambda model: Half())
    asyncio.run(run.main())

    rows = read(tmp_path / f"{METHOD}_{TEACHER}_{STUDENT}_bfcl_seed0_limit24")
    assert [r["idx"] for r in rows] == list(range(24)) and 2 < sum(r["new"] for r in rows) < 22
    for r in rows:
        assert r["prompt"] is None and r["transcript"].startswith("user: ") and r["texts"]
        assert r["actor_model"] == (TEACHER if r["new"] else STUDENT) and ("shadow" in r) == r["new"]
        assert (r["extractor"] is not None) == r["new"]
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
    (["--condition", METHOD, "--student", STUDENT], "needs --teacher"),
    (["--condition", "q3a_at_random_teacher_no_memory", "--student", STUDENT, "--teacher", TEACHER, "--seed", "3"], "no share"),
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


def test_the_student_alone_on_demand_learns_only_from_the_new_tasks(tmp_path, monkeypatch):
    """on_demand_student (Student + RB on demand): the same trigger, without a teacher. The student answers, judges its
    answer and writes notes only on the tasks the reranker finds new, the first of each diagnosis here as with the
    teacher on demand, and answers the others with those notes, leaving none. The run needs no --teacher."""
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["run", "--condition", "on_demand_student", "--student", "student_gemma_think",
                                      "--benchmark", "ddxplus", "--limit", "120"])
    llm = use_fakes(monkeypatch)
    monkeypatch.setattr(run, "Embedder", lambda model: TypeEmbedder(llm.gold_by_profile))
    asyncio.run(run.main())

    items = tmp_path / "on_demand_student_student_gemma_think_ddxplus_seed0_limit120" / "items.jsonl"
    rows = sorted(run.read_rows(items), key=lambda r: r["idx"])
    golds = [r["gold"] for r in rows]
    assert [r["new"] for r in rows] == [gold not in golds[:i] for i, gold in enumerate(golds)]
    assert any(r["new"] for r in rows[60:]) and not all(r["new"] for r in rows[60:])
    for r in rows:
        assert r["actor_model"] == "student_gemma_think" and "shadow" not in r
        if r["new"]:
            assert r["judge"]["model"] == r["extractor"]["model"] == "student_gemma_think" and r["extractor"]["items"] == [ITEM]
        else:
            assert r["judge"] is None and r["extractor"] is None
            assert rows[r["memory_from"][0]]["new"] and rows[r["memory_from"][0]]["gold"] == r["gold"]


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
        run.SavedEmbedder(tmp_path / "embeddings" / "ddxplus_embedder_qwen.npz", load(ModelConfig, "models", "reranker_qwen"))


def test_at_random_draws_the_share_of_the_tasks(tmp_path, monkeypatch, capsys):
    """The control for the trigger: phase 1's roles work on the condition's share of the tasks (0.06463 of DDXPlus
    seed 0: 8 of 120), drawn with the seed whatever the tasks are, and the same when the run resumes. The student
    answers the others alone, with what the drawn tasks before them stored, and leaves no memory."""
    condition = "q3a_at_random_teacher_no_memory"
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    use_fakes(monkeypatch)
    command(monkeypatch, condition, "--limit", "120")
    asyncio.run(run.main())
    out_dir = tmp_path / f"{condition}_{TEACHER}_{STUDENT}_ddxplus_seed0_limit120"
    rows = read(out_dir)
    drawn = [r["drawn"] for r in rows]
    assert sum(drawn) == 8 and 0 < sum(drawn[:60]) < 8 and "new" not in rows[0]  # spread over the stream
    for r in rows:
        if r["drawn"]:
            assert r["actor_model"] == TEACHER and r["shadow"]["actor_model"] == STUDENT
            assert r["judge"]["model"] == TEACHER and r["extractor"]["items"] == [ITEM]
        else:
            assert r["actor_model"] == STUDENT and "shadow" not in r
            assert r["judge"] is None and r["extractor"] is None
        assert bool(r["memory_from"]) == any(drawn[:r["idx"]])  # a task reads the drawn tasks before it
        assert all(source < r["idx"] and rows[source]["drawn"] for source in r["memory_from"])
    assert "at random: 8 of 120 tasks were drawn" in capsys.readouterr().out

    (out_dir / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[:40]))
    asyncio.run(run.main())
    assert [(r["drawn"], r["memory_from"]) for r in read(out_dir)] == [(r["drawn"], r["memory_from"]) for r in rows]


@pytest.mark.parametrize("condition", ["full_stream_student", METHOD, "q3a_at_random_teacher_no_memory"])
def test_tasks_running_at_once_read_what_one_task_at_a_time_would(condition, tmp_path, monkeypatch):
    """Requests take different times, so tasks finish out of order, and one task in four leaves no memory item.
    Every task still retrieves from the most similar earlier task that left items, as if the stream ran one task at
    a time, and on demand the reranker reads that task. A run that resumes reads the same."""
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    command(monkeypatch, condition, "--limit", "120")
    answer = FakeLLM.chat

    async def slow_chat(self, messages, seed, max_tokens=None):
        key = zlib.crc32(messages[-1]["content"].encode())
        await asyncio.sleep(key % 5 / 1000)
        response = await answer(self, messages, seed, max_tokens)
        if "# Memory Item i" in messages[0]["content"] and key % 4 == 0:
            return replace(response, text="")  # nothing to learn from this task
        return response

    monkeypatch.setattr(FakeLLM, "chat", slow_chat)
    llm = use_fakes(monkeypatch)
    embedder = TypeEmbedder(llm.gold_by_profile) if condition == METHOD else FakeEmbedder()
    monkeypatch.setattr(run, "Embedder", lambda model: embedder)
    asyncio.run(run.main())

    models = STUDENT if condition == "full_stream_student" else f"{TEACHER}_{STUDENT}"
    items = tmp_path / f"{condition}_{models}_ddxplus_seed0_limit120" / "items.jsonl"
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
        if condition == METHOD:  # the reranker reads the closest task that left items
            assert r["trigger"]["source"] == source
            assert r["new"] == (source is None or rows[source]["gold"] != r["gold"])
            assert (r["extractor"] is not None) == r["new"]

    items.write_text("".join(json.dumps(r) + "\n" for r in written[:50]))
    asyncio.run(run.main())
    assert [r["memory_from"] for r in read(items.parent)] == [r["memory_from"] for r in rows]


@pytest.mark.parametrize("signal", ["probability", "stated"])
def test_the_teacher_works_on_the_tasks_the_student_is_least_sure_of(signal, tmp_path, monkeypatch, capsys):
    """The cascade's trigger with the method's notes. The student's pass alone records its confidence in each answer
    both ways. An unsure condition reads its cut from that pass (the value that comes closest to sending its share:
    0.06463 of 120 tasks is 8) and refuses to start without it. The student then answers every task first, with the
    memory items; at or under the cut the teacher answers without them, the student's first answer is its attempt and
    it writes the notes; over the cut its answer is the one counted and the task leaves nothing. Here the student is
    as sure of a patient in both runs, so the tasks the pass would send are the ones sent. A run that resumes
    decides the same."""
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    llm = use_fakes(monkeypatch)
    argv = lambda condition: ["run", "--condition", condition, "--student", "student_gemma_think", "--teacher", "teacher_proxy",
                              "--benchmark", "ddxplus", "--limit", "120"]
    read = lambda out_dir: sorted(run.read_rows(out_dir / "items.jsonl"), key=lambda r: r["idx"])
    monkeypatch.setattr(sys, "argv", argv(f"q3a_unsure_{signal}"))
    with pytest.raises(SystemExit, match="has 0 of 120 rows: run it first"):
        asyncio.run(run.main())

    monkeypatch.setattr(sys, "argv", argv("no_memory_student_confidence"))
    asyncio.run(run.main())
    alone = read(tmp_path / "no_memory_student_confidence_student_gemma_think_ddxplus_seed0_limit120")
    assert len(alone) == 120
    for r in alone:
        sure = llm.sure(r["prompt"][-1]["content"])
        assert r["actor_model"] == "student_gemma_think" and r["memory_from"] == [] and "unsure" not in r
        assert r["confidence"]["probability"] == pytest.approx(sure - 1) and r["confidence"]["stated"] == round(sure, 3)
        assert r["logprob"] == {"answer": pytest.approx(sure - 1), "answer_tokens": 2, "output": pytest.approx((2 * sure - 5) / 5),
                                "output_tokens": 5, "found": 1, "calls": 1}
        assert r["confidence"]["tokens"] == {"in": 1, "out": 1, "reasoning": 0} and r["tokens"] == {"in": 1, "out": 1, "reasoning": 0}
    values = [r["confidence"][signal] for r in alone]

    monkeypatch.setattr(sys, "argv", argv(f"q3a_unsure_{signal}"))
    llm.prompts.clear()
    asyncio.run(run.main())
    out_dir = tmp_path / f"q3a_unsure_{signal}_teacher_proxy_student_gemma_think_ddxplus_seed0_limit120"
    rows = read(out_dir)
    cut = json.loads((out_dir / "run.json").read_text())["unsure_cut"]
    sent = sum(v <= cut for v in values)
    assert abs(sent - 8) == min(abs(sum(v <= c for v in values) - 8) for c in values)  # no cut comes closer to 8
    assert [r["unsure"] for r in rows] == [v <= cut for v in values] and "new" not in rows[0] and "drawn" not in rows[0]
    assert f"on {sent} of 120 tasks" in capsys.readouterr().out
    note = "Re-read the findings before answering."
    for r, value in zip(rows, values):
        assert r["confidence"][signal] == pytest.approx(value) and r["confidence"]["cut"] == cut
        assert ("stated" in r["confidence"]) == (signal == "stated") and ("probability" in r["confidence"]) == (signal == "probability")
        prompt = "\n\n".join(m["content"] for m in r["prompt"])
        if r["unsure"]:
            assert r["actor_model"] == "teacher_proxy" and note not in prompt  # the teacher answers without the notes
            assert r["shadow"]["actor_model"] == "student_gemma_think" and r["judge"]["model"] == "teacher_proxy"
            assert r["extractor"]["model"] == "student_gemma_think" and r["extractor"]["items"] == [ITEM]
            assert ("logprob" in r["shadow"]) == (signal == "probability") and "logprob" not in r
        else:
            assert r["actor_model"] == "student_gemma_think" and "shadow" not in r and r["judge"] is None and r["extractor"] is None
            assert (note in prompt) == bool(r["memory_from"])  # its first answer, with the notes, is the one counted
        assert bool(r["memory_from"]) == any(values[i] <= cut for i in range(r["idx"]))
        assert all(rows[source]["unsure"] for source in r["memory_from"])
    assert len(llm.prompts) == 120 + sent  # the student answers each task once, the teacher the tasks sent to it

    (out_dir / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[:40]))
    asyncio.run(run.main())
    assert [(r["unsure"], r["memory_from"]) for r in read(out_dir)] == [(r["unsure"], r["memory_from"]) for r in rows]


def test_an_unsure_run_needs_a_pass_that_recorded_its_signal(tmp_path, monkeypatch):
    """A pass whose rows hold no confidence by the signal (a server that returned none) gives no cut: the run stops
    rather than send every task to the teacher."""
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    use_fakes(monkeypatch)
    argv = lambda condition: ["run", "--condition", condition, "--student", "student_gemma_think", "--teacher", "teacher_proxy",
                              "--benchmark", "ddxplus", "--limit", "20"]
    monkeypatch.setattr(sys, "argv", argv("no_memory_student_confidence"))
    asyncio.run(run.main())
    items = tmp_path / "no_memory_student_confidence_student_gemma_think_ddxplus_seed0_limit20" / "items.jsonl"
    rows = run.read_rows(items)
    items.write_text("".join(json.dumps(r | {"confidence": r["confidence"] | {"stated": None}}) + "\n" for r in rows))
    monkeypatch.setattr(sys, "argv", argv("q3a_unsure_stated"))
    with pytest.raises(SystemExit, match="has no stated confidence for 20 of its tasks"):
        asyncio.run(run.main())
