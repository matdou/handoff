import pytest

from handoff.reasoningbank import clip, parse_judgment, parse_probability, split_items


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


@pytest.mark.parametrize("reply,stated", [
    ("Probability: 0.85", 0.85), ("**Probability:** 1.0", 1.0), ("Probability: 85%", 0.85), ("Probability: 0", 0.0),
    ("I first thought Probability: 0.2.\nProbability: 0.6", 0.6),  # the last one given
    ("Probability: 7", None), ("I am fairly sure.", None), ("", None),
])
def test_parse_probability(reply, stated):
    assert parse_probability(reply) == stated
