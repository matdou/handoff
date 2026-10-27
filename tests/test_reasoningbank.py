import numpy as np
import pytest

from handoff.memory import MemoryBank
from handoff.reasoningbank import clip, parse_judgment, split_items


def test_clip_keeps_the_end_where_the_answer_is():
    long = "x" * 20000 + "\\boxed{7}"
    assert clip(long, 12000).endswith("\\boxed{7}") and len(clip(long, 12000)) == 12001
    assert clip("short", 12000) == "short"


@pytest.mark.parametrize("text, success, thoughts", [
    ('Thoughts: The sum is 5.\nStatus: "success"', True, "The sum is 5."),
    ("**Thoughts:** Wrong sign.\n**Status:** Failure", False, "Wrong sign."),
    ("Thoughts: it says status: success, but it is wrong.\nStatus: fail", False, "it says status: success, but it is wrong."),
    ("The answer looks right.", None, "The answer looks right."),
])
def test_parse_judgment(text, success, thoughts):
    assert parse_judgment(text) == (success, thoughts)


ITEM_1 = "# Memory Item 1\n## Title Check units\n## Description When units are mixed.\n## Content Convert them first."
ITEM_2 = "# Memory Item 2\n## Title Verify\n## Description Always.\n## Content Substitute the answer back."


@pytest.mark.parametrize("text, items", [
    (f"It worked because the units were checked.\n\n{ITEM_1}\n\n{ITEM_2}", [ITEM_1, ITEM_2]),
    (f"```markdown\n{ITEM_1}\n```\n\n```markdown\n{ITEM_2}\n```", [ITEM_1, ITEM_2]),
    ("**Memory Item 1**\nTitle: Verify", ["**Memory Item 1**\nTitle: Verify"]),
    ("Always substitute the answer back.", ["Always substitute the answer back."]),
    ("", []),
    ("\n\n".join([ITEM_1, ITEM_2, ITEM_1, ITEM_2]), [ITEM_1, ITEM_2, ITEM_1]),  # at most 3, as the prompt asks
    ("x" * 5000, ["x" * 1000]),  # a runaway item is clipped
])
def test_split_items(text, items):
    assert split_items(text) == items


class StubEmbedder:
    def __init__(self, vectors):
        self.vectors = np.array(vectors, dtype=float)

    def embed(self, texts, instruction=None):
        return self.vectors


def test_memory_bank_retrieves_most_similar_earlier_tasks():
    bank = MemoryBank(StubEmbedder([[1, 0], [0, 1], [1, 0], [0.6, 0.8], [1, 0]]), ["task"] * 5, "mathematics", top_k=2)
    bank.add(0, ["a"])
    bank.add(1, ["b"])
    bank.add(2, ["c"])
    bank.add(3, [])  # nothing learned, so never retrieved
    assert bank.retrieve(4, before=4) == [0, 2]  # a tie goes to the earlier task
    assert bank.retrieve(4, before=2) == [0, 1]
    assert bank.retrieve(3, before=4) == [1, 0]
    assert bank.retrieve(4, before=0) == []
