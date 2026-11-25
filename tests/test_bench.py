import pytest

from handoff.bench import BENCHMARKS, ddxplus
from handoff.bench.base import Task
from handoff.bench.streams import make_stream
from handoff.config import BenchmarkConfig, load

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


# Downloads DDXPlus from HF on first run (cached after).
@pytest.mark.parametrize("name", BENCHMARKS)
def test_loader_count_and_gold_grades_100(name):
    bench = BENCHMARKS[name]
    tasks = bench.load()
    assert len(tasks) == load(BenchmarkConfig, "benchmarks", name).n_items
    assert len({t.id for t in tasks}) == len(tasks)
    gold_as_output = {
        "ddxplus": lambda t: t.gold,
        "bfcl": lambda t: [[turn] if turn else [] for turn in t.gold],  # one step per turn
    }[name]
    assert all(bench.grade(t, gold_as_output(t)).correct for t in tasks)
