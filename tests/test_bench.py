import pytest

from handoff.bench import BENCHMARKS, ddxplus, math500, spider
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
