"""Re-score finished runs with the current grader, from the stored predictions (no model calls). Only finished runs:
items.jsonl is replaced, so rows that a running job writes afterwards would be lost.

Usage: python -m handoff.regrade <run_dir> [<run_dir> ...]
"""

import json
import sys
from pathlib import Path

from handoff.bench import BENCHMARKS
from handoff.run import read_rows

for run_dir in map(Path, sys.argv[1:]):
    bench = BENCHMARKS[json.loads((run_dir / "run.json").read_text())["benchmark"]]
    tasks = {t.id: t for t in bench.load()}
    rows = read_rows(run_dir / "items.jsonl")
    for row in rows:
        grade = bench.grade(tasks[row["task_id"]], row["prediction"])
        row["correct"], row["extracted_answer"] = grade.correct, grade.extracted
    tmp = run_dir / "items.jsonl.tmp"
    tmp.write_text("".join(json.dumps(row) + "\n" for row in rows))
    tmp.rename(run_dir / "items.jsonl")
    print(f"{run_dir.name}: {len(rows)} rows, accuracy {sum(r['correct'] for r in rows) / len(rows):.3f}")
