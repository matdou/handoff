import re

import pytest

from handoff.bench import BENCHMARKS, ddxplus, math500, mind2web, spider
from handoff.bench.base import Task
from handoff.bench.streams import make_stream
from handoff.config import BenchmarkConfig, load


def math_task(gold):
    return Task(id="t", prompt="", gold=gold)


@pytest.mark.parametrize("text, expected", [
    ("so \\boxed{5}", "5"),
    ("\\boxed{1} then \\boxed{\\frac{1}{2}}", "\\frac{1}{2}"),
    ("\\boxed{\\left( 3, \\frac{\\pi}{2} \\right)}", "\\left( 3, \\frac{\\pi}{2} \\right)"),
    ("no box here", None),
    ("\\boxed{unclosed", None),
])
def test_last_boxed(text, expected):
    assert math500.last_boxed(text) == expected


@pytest.mark.parametrize("gold, output, correct", [
    ("\\frac{1}{2}", "\\boxed{\\dfrac{1}{2}}", True),
    ("\\frac{1}{2}", "\\boxed{0.5}", True),
    ("[2, 5)", "\\boxed{[2,5)}", True),
    ("3, 5", "\\boxed{5, 3}", True),
    ("10", "\\boxed{10\\text{ cm}}", True),
    ("10", "\\boxed{11}", False),
    ("10", "the answer is 10", False),
])
def test_math_grade(gold, output, correct):
    assert math500.grade(math_task(gold), output).correct == correct


LABELS = ["Bronchitis", "Acute COPD exacerbation / infection", "Pneumonia"]


@pytest.mark.parametrize("output, extracted", [
    ("Pneumonia", "Pneumonia"),
    ("I think so.\n**pneumonia.**", "Pneumonia"),
    ("Diagnosis: Acute COPD exacerbation / infection", "Acute COPD exacerbation / infection"),
    ("Bronchitis", "Bronchitis"),
    ("Flu", None),
    ("", None),
])
def test_ddxplus_grade(output, extracted):
    task = Task(id="t", prompt="", gold="Pneumonia", meta={"labels": LABELS})
    result = ddxplus.grade(task, output)
    assert result.extracted == extracted
    assert result.correct == (extracted == "Pneumonia")


def test_stream_is_seeded_permutation():
    ids = [str(i) for i in range(100)]
    assert make_stream(ids, 0) == make_stream(list(reversed(ids)), 0)
    assert make_stream(ids, 0) != make_stream(ids, 1)
    assert sorted(make_stream(ids, 0)) == sorted(ids)


# Downloads the datasets from HF on first run (cached after).
@pytest.mark.parametrize("name", BENCHMARKS)
def test_loader_count_and_gold_grades_100(name):
    bench = BENCHMARKS[name]
    tasks = bench.load()
    assert len(tasks) == load(BenchmarkConfig, "benchmarks", name).n_items
    assert len({t.id for t in tasks}) == len(tasks)
    if isinstance(bench, mind2web.Mind2Web):  # a step can only succeed if its target is among the candidates shown
        for t in tasks:
            grade = bench.grade(t, [gold_reply(g) for g in t.gold])
            assert grade.extracted["step_success"] == [int(bool(g["targets"])) for g in t.gold]
            assert grade.correct == all(g["targets"] for g in t.gold)
        return
    gold_as_output = {
        "math500": lambda t: f"\\boxed{{{t.gold}}}",
        "ddxplus": lambda t: t.gold,
        "bfcl": lambda t: [[turn] if turn else [] for turn in t.gold],  # one step per turn
        "spider": lambda t: f"```sql\n{t.gold}\n```",
    }[name]
    assert all(bench.grade(t, gold_as_output(t)).correct for t in tasks)


@pytest.mark.parametrize("output, sql", [
    ("```sql\nSELECT count(*) FROM club;\n```", "SELECT count(*) FROM club"),
    ("Here:\n```SQL\nSELECT 1\n```\nand better:\n```sql\nSELECT 2\n```", "SELECT 2"),
    ("SELECT name FROM club", "SELECT name FROM club"),
    ("```sqlite\nSELECT name FROM club\n```", "SELECT name FROM club"),
    ("", None),
])
def test_spider_extract_sql(output, sql):
    assert spider.extract_sql(output) == sql


def test_spider_grading_is_by_result_and_read_only():
    task = next(t for t in spider.load() if t.gold == "SELECT count(*) FROM club")
    assert spider.grade(task, "```sql\nSELECT COUNT(*) FROM club AS c\n```").correct  # same result, different SQL
    assert not spider.grade(task, "```sql\nSELECT count(*) + 1 FROM club\n```").correct
    assert not spider.grade(task, "```sql\nSELEC nonsense\n```").correct
    assert not spider.grade(task, "```sql\nDROP TABLE club\n```").correct  # read-only: fails, doesn't drop
    assert spider.grade(task, "```sql\nSELECT count(*) FROM club\n```").correct  # table still there


def gold_reply(gold: dict) -> str:
    """A Mind2Web reply with the gold action (on an id that is no target when no target is shown)."""
    return "I'll do it.\n" + mind2web.format_action(gold["op"], (gold["targets"] or ["none"])[0], gold["value"])


@pytest.mark.parametrize("output, action", [
    ("CLICK [136]", ("CLICK", "136", "")),
    ("`TYPE [12] [New York]`", ("TYPE", "12", "New York")),
    ("The search box.\nAction: type [id=12] [ New York ]", ("TYPE", "12", "New York")),
    ("CLICK [5]\nOn second thought:\nSELECT [7] [One Way]", ("SELECT", "7", "One Way")),  # the last action counts
    ("CLICK [5] [ignored]", ("CLICK", "5", "")),  # CLICK takes no value
    ("TYPE [5]", ("TYPE", "5", "")),
    ("TYPE [91] []AMC]", ("TYPE", "91", "]AMC")),  # a value with a bracket (in the cross-domain split)
    ("Next: `TYPE [12] [New York]`.", ("TYPE", "12", "New York")),
    # Without brackets, as Gemma replies.
    ("CLICK 143", ("CLICK", "143", "")),
    ("`CLICK 143`", ("CLICK", "143", "")),
    ("The NBA link.\nCLICK id=143", ("CLICK", "143", "")),
    ("TYPE 12 New York", ("TYPE", "12", "New York")),
    ('TYPE 12 "New York"', ("TYPE", "12", "New York")),
    ("`SELECT 7 One Way`", ("SELECT", "7", "One Way")),
    ("TYPE [12] New York", ("TYPE", "12", "New York")),
    ("TYPE 12", ("TYPE", "12", "")),
    ("Click on the search box first.", None),  # a bare id must be a number
    ("I would click the search button.", None),
    ("", None),
])
def test_mind2web_parse_action(output, action):
    assert mind2web.parse_action(output) == action


@pytest.mark.parametrize("pred, label, f1", [
    ("CLICK", "CLICK", 1.0),
    ("TYPE new york", "TYPE New York", 1 / 3),  # case-sensitive tokens, as in MindAct
    ("TYPE york new", "TYPE new york", 1.0),  # token sets: order doesn't count
    ("SELECT One Way", "TYPE One Way", 2 * (2 / 3) * (2 / 3) / (4 / 3)),
    ("", "CLICK", 0.0),
])
def test_mind2web_action_f1(pred, label, f1):
    assert mind2web.f1(pred, label) == pytest.approx(f1)


def mind2web_task():
    gold = [
        {"op": "CLICK", "value": "", "targets": ["10", "11"]},
        {"op": "TYPE", "value": "New York", "targets": ["20"]},
        {"op": "SELECT", "value": "One Way", "targets": []},  # the target is not among the candidates shown
    ]
    return Task(id="t", prompt="Find flights to New York", gold=gold, meta={})


@pytest.mark.parametrize("replies, element_acc, action_f1, step_success", [
    (["CLICK [11]", "TYPE [20] [New York]", "SELECT [30] [One Way]"], [1, 1, 0], [1, 1, 0], [1, 1, 0]),
    (["CLICK [12]", "TYPE [20] [New]", "nothing"], [0, 1, 0], [1, 0.8, 0], [0, 0, 0]),  # wrong element; partial value
    (["TYPE [10] [x]", "CLICK [20]"], [1, 1, 0], [0, 0, 0], [0, 0, 0]),  # wrong operations; a missing reply
    ([], [0, 0, 0], [0, 0, 0], [0, 0, 0]),  # the request failed
])
def test_mind2web_grade(replies, element_acc, action_f1, step_success):
    grade = mind2web.grade(mind2web_task(), replies)
    assert grade.extracted["element_acc"] == element_acc
    assert grade.extracted["action_f1"] == pytest.approx(action_f1)
    assert grade.extracted["step_success"] == step_success
    assert not grade.correct


def test_mind2web_task_succeeds_only_if_every_step_does():
    task = mind2web_task()
    task.gold = task.gold[:2]
    assert mind2web.grade(task, ["CLICK [10]", "TYPE [20] [New York]"]).correct
    assert not mind2web.grade(task, ["CLICK [10]", "TYPE [20] [New Yorkk]"]).correct


def test_mind2web_summary_is_macro_averaged():
    rows = [{"extracted_answer": mind2web.grade(mind2web_task(), r).extracted}
            for r in (["CLICK [11]", "TYPE [20] [New York]", ""], [])]
    # Per task: element accuracy 2/3 and 0, step success 2/3 and 0; no task fully succeeds.
    assert mind2web.summary(rows) == ("Mind2Web (2 tasks): element accuracy 33.3, action F1 33.3, "
                                      "step success rate 33.3, success rate 0.0")


def test_mind2web_page_keeps_only_the_candidates_ids():
    from lxml import etree
    from handoff.bench.dom import get_tree_repr, prune_tree

    html = """<html backend_node_id="1"><body backend_node_id="2">
      <div backend_node_id="3"><button backend_node_id="4" aria_label="Search flights"><text>Search</text></button>
      <input backend_node_id="5" type="text" placeholder="From" /></div>
      <a backend_node_id="6" href="https://x.com" title="Deals"><text>Deals</text></a></body></html>"""
    page = get_tree_repr(prune_tree(etree.fromstring(html), ["4", "6"]))
    assert "<button id=4 search flights>Search</button>" in page
    assert "<a id=6 deals>Deals</a>" in page
    assert "id=5" not in page and "id=3" not in page and "https" not in page


def test_mind2web_scores_refuse_classes():
    import pickle

    class Payload:
        def __reduce__(self):
            return (print, ("ran",))

    with pytest.raises(pickle.UnpicklingError):
        mind2web._NoClasses(__import__("io").BytesIO(pickle.dumps(Payload()))).load()
    data = {"ranks": {"a_b": {"1": 0}}, "scores": {"a_b": {"1": 0.5}}}
    assert mind2web._NoClasses(__import__("io").BytesIO(pickle.dumps(data))).load() == data


def test_mind2web_prompt_shows_page_task_and_last_previous_actions():
    from handoff.bench.base import MEMORY_INTRO

    bench = BENCHMARKS["mind2web_website"]
    task = next(t for t in bench.load() if len(t.gold) > 7)
    system, user = mind2web.step_messages(task, 7, ["MEMORY ITEM"])
    content = user["content"]
    assert "CLICK [id]" in system["content"]
    assert content.index("MEMORY ITEM") < content.index(task.meta["pages"][7]) < content.index(f"Task: {task.prompt}")
    previous = content.split("Previous actions:\n")[1].split("\nWhat should be the next action?")[0]
    assert previous.split("\n") == task.meta["action_reprs"][2:7]  # the last 5, in order
    first = mind2web.step_messages(task, 0, [])[1]["content"]
    assert "Previous actions:\nNone\nWhat should" in first and MEMORY_INTRO not in first


def test_mind2web_pages_show_at_most_top_k_candidates_and_their_targets():
    for name in mind2web.SPLITS:
        top_k = load(BenchmarkConfig, "benchmarks", name).top_k
        for task in BENCHMARKS[name].load():
            for page, gold in zip(task.meta["pages"], task.gold):
                ids = re.findall(r"\bid=(\S+?)[\s>/]", page)
                assert len(ids) <= top_k and len(set(ids)) == len(ids)
                assert all(target in ids for target in gold["targets"])


def test_mind2web_data_can_live_outside_the_hf_cache(tmp_path, monkeypatch):
    """With $HANDOFF_MIND2WEB_CACHE set, the data is read from (and downloaded to) that folder, not the HF cache."""
    calls = []
    monkeypatch.setattr(mind2web, "hf_hub_download", lambda *args, **kwargs: calls.append(kwargs) or str(tmp_path / "f"))
    cfg = load(BenchmarkConfig, "benchmarks", "mind2web_task")
    mind2web.download(cfg, "test.zip")
    monkeypatch.setenv("HANDOFF_MIND2WEB_CACHE", str(tmp_path))
    mind2web.download(cfg, "test.zip")
    assert [c["cache_dir"] for c in calls] == [None, str(tmp_path)]
    assert all(c["revision"] == cfg.revision for c in calls)
