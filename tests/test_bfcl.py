import asyncio

import pytest

from handoff.bench import bfcl
from handoff.config import ModelConfig
from handoff.llm import Response


@pytest.mark.parametrize("text, calls", [
    ("[cd(folder='document'), ls()]", ["cd(folder='document')", "ls()"]),
    ("sort('final_report.pdf')", ["sort('final_report.pdf')"]),
    ("```\n[ls(a=True)]\n```", ["ls(a=True)"]),
    ("[]", []),
])
def test_parse_calls(text, calls):
    assert bfcl.parse_calls(text) == calls


@pytest.mark.parametrize("text", [
    "Which file do you mean?",           # plain text ends the turn
    "[os.system('rm -rf /')]",           # attribute calls are not allowed
    "[cat(file_name=open('/etc/passwd'))]",  # only literal arguments
    "[ls()][cd(folder='a')]",                # two lists back to back (parses as indexing)
])
def test_parse_calls_rejects(text):
    with pytest.raises((SyntaxError, ValueError)):
        bfcl.parse_calls(text)


def test_solve_with_gold_replay_is_graded_correct(monkeypatch):
    """A fake model that answers each turn with the gold calls, then stops, must pass BFCL's checker.
    Covers every category, including miss_func (functions added mid-conversation)."""
    tasks = bfcl.load()
    sample = [t for cat in ["base", "miss_func", "miss_param", "long_context"]
              for t in [t for t in tasks if t.id.startswith(f"multi_turn_{cat}_")][:3]]

    for task in sample:
        replies = []
        for turn in task.gold:
            if turn:
                replies.append("[" + ", ".join(turn) + "]")
            replies.append("Done.")  # text without calls ends the turn
        replies = iter(replies)

        async def fake_chat(client, model, messages, seed):
            return Response(next(replies), 10, 5, 0, "stop", 0.1)

        monkeypatch.setattr(bfcl, "chat", fake_chat)
        model = ModelConfig(name="fake", model_id="fake")
        trace, responses = asyncio.run(bfcl.solve(None, model, task, memories=[], seed=0))
        assert bfcl.grade(task, trace).correct, task.id
