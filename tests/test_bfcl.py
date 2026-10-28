import asyncio
from collections.abc import Iterator
from dataclasses import dataclass

import pytest

from handoff.bench import bfcl
from handoff.config import ModelConfig
from handoff.llm import Response


@pytest.mark.parametrize("text, calls", [
    ("[cd(folder='document'), ls()]", ["cd(folder='document')", "ls()"]),
    ("sort('final_report.pdf')", ["sort('final_report.pdf')"]),
    ("```\n[ls(a=True)]\n```", ["ls(a=True)"]),
    ("[]", []),
    ("[ls(a=true), get_stock_info(symbol=AAPL)]", ["ls(a='true')", "get_stock_info(symbol='AAPL')"]),  # as BFCL reads them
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


def test_tweets_get_their_own_default_mentions():
    """bfcl_eval's post_tweet shares its default mentions list between calls; bfcl.py gives each call its own."""
    first, second = bfcl.TwitterAPI(), bfcl.TwitterAPI()
    for api in (first, second):
        api._load_scenario({"authenticated": True})
    first.mention(first.post_tweet("hello")["id"], ["@alice"])
    assert second.post_tweet("hello")["mentions"] == []


@dataclass
class ReplayLLM:
    """Replies with the given texts, in order."""

    model: ModelConfig
    replies: Iterator[str]

    async def chat(self, messages, seed, max_tokens=None):
        return Response(next(self.replies), 10, 5, 0, "stop", 0.1)


def test_solve_with_gold_replay_is_graded_correct():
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

        llm = ReplayLLM(ModelConfig(name="fake", model_id="fake"), iter(replies))
        trace, responses, text = asyncio.run(bfcl.solve(llm, task, memories=[], seed=0))
        assert bfcl.grade(task, trace).correct, task.id
        # The judge and extractor see every reply, but not the system prompt with the function list.
        assert text.startswith("user: ") and all(reply in text for reply in replies), task.id
