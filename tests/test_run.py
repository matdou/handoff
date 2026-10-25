import asyncio
import json
import sys

import pytest

from handoff import run
from handoff.llm import Response


def test_baseline_run_resumes_without_duplicates(tmp_path, monkeypatch):
    """A previous run 'crashed' after 3 rows and a half-written line. Rerunning must
    fill in every other stream position exactly once."""
    monkeypatch.setenv("HANDOFF_RESULTS", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["run", "--condition", "no_memory_student",
                                      "--model", "student_qwen", "--benchmark", "ddxplus"])
    items = tmp_path / "no_memory_student_student_qwen_ddxplus_seed0" / "items.jsonl"
    items.parent.mkdir()
    items.write_text("".join(json.dumps({"idx": i, "correct": True}) + "\n" for i in range(3)) + '{"idx": 3, "corr')

    # Fake model: answers each patient with the gold diagnosis.
    gold_by_profile = {t.prompt: t.gold for t in run.BENCHMARKS["ddxplus"].load()}

    async def fake_chat(client, model, messages, seed):
        gold = next(g for profile, g in gold_by_profile.items() if profile in messages[0]["content"])
        return Response(gold, 1, 1, 0, "stop", 0.0)

    monkeypatch.setattr(run, "make_client", lambda model: None)
    monkeypatch.setattr(run, "chat", fake_chat)
    asyncio.run(run.main())

    rows = run.read_rows(items)
    assert sorted(r["idx"] for r in rows) == list(range(len(gold_by_profile)))
    assert all(r["correct"] for r in rows)


def test_model_must_match_condition_role(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run", "--condition", "no_memory_teacher", "--model", "student_qwen"])
    with pytest.raises(SystemExit, match="needs a teacher model"):
        asyncio.run(run.main())
