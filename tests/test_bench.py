import os
import re
import warnings

import pytest

from handoff.bench import BENCHMARKS, ddxplus, ds1000, math500, spider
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
    if name == "ds1000":
        return  # its gold answers run in DS-1000's own Python: test_ds1000_gold_passes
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


DS1000_PYTHON = pytest.mark.skipif(
    not os.path.exists(os.environ.get("HANDOFF_DS1000_PYTHON", "")),
    reason="needs DS-1000's test Python (infra/slurm/setup_ds1000.sbatch) in HANDOFF_DS1000_PYTHON",
)


def ds1000_task(task_id):
    return next(t for t in ds1000.load() if t.id == task_id)


def ds1000_harness(task):
    return re.search(r'exec_context = r"""(.*?)"""', task.meta["code_context"], re.DOTALL).group(1)


def test_ds1000_gold_fits_its_harness():
    warnings.simplefilter("ignore", SyntaxWarning)  # some DS-1000 harnesses have invalid escapes like "\\]"
    for task in ds1000.load():
        code = ds1000.extract_code(task, f"```python\n{task.gold}\n```")
        compile(ds1000_harness(task).replace("[insert]", code), task.id, "exec")
        if not task.meta["indent"]:
            assert code == task.gold.rstrip()  # top-level answers go in unchanged


@pytest.mark.parametrize("output, code", [
    ("```python\nresult = df.iloc[List]\n```", "result = df.iloc[List]"),
    ("First:\n```python\nresult = 1\n```\nBetter:\n```py\nresult = df.iloc[List]\n```", "result = df.iloc[List]"),
    ("result = df.iloc[List]\n</code>\nEND SOLUTION", "result = df.iloc[List]"),  # DS-1000's own format
    ("", None),
    ("```python\n\n```", None),
])
def test_ds1000_extract_code(output, code):
    assert ds1000.extract_code(ds1000_task("ds1000-0"), output) == code


@pytest.mark.parametrize("output", [
    "```python\nresult = df.where(df.apply(lambda x: x.map(x.value_counts())) >= 2, 'other')\nreturn result\n```",
    "```python\ndef f(df):\n    result = df\n    return result\n\nprint(f(df))\n```",  # repeats the def line, then calls it
])
def test_ds1000_answer_inside_a_function_is_indented(output):
    task = ds1000_task("ds1000-4")  # the harness inserts the answer as the body of `def f(df):`
    code = ds1000.extract_code(task, output)
    assert all(line.startswith("    ") for line in code.split("\n") if line.strip())
    assert "print" not in code and "def f" not in code
    compile(ds1000_harness(task).replace("[insert]", code), task.id, "exec")


@DS1000_PYTHON
def test_ds1000_gold_passes():
    tasks = [t for t in ds1000.load() if t.id in ("ds1000-0", "ds1000-4", "ds1000-511", "ds1000-739", "ds1000-772")]
    assert all(ds1000.grade(t, f"```python\n{t.gold}\n```").correct for t in tasks)


@DS1000_PYTHON
def test_ds1000_wrong_or_broken_answers_fail():
    task = ds1000_task("ds1000-0")
    assert not ds1000.grade(task, "```python\nresult = df\n```").correct  # wrong result
    assert not ds1000.grade(task, "```python\nresult = df.iloc[\n```").correct  # syntax error
    assert not ds1000.grade(task, "```python\nimport os\nresult = os.environ['GEMINI_API_KEY']\n```").correct  # no secrets
