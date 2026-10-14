"""Fixed, seeded task orders. Run `uv run python -m handoff.bench.streams` to (re)write streams/."""

import json
import random
from pathlib import Path

from handoff.bench import BENCHMARKS

STREAMS_DIR = Path(__file__).resolve().parents[3] / "streams"
SEEDS = [0, 1, 2]


def make_stream(task_ids: list[str], seed: int) -> list[str]:
    order = sorted(task_ids)
    random.Random(seed).shuffle(order)
    return order


def load_stream(benchmark: str, seed: int) -> list[str]:
    return json.loads((STREAMS_DIR / f"{benchmark}_seed{seed}.json").read_text())


if __name__ == "__main__":
    STREAMS_DIR.mkdir(exist_ok=True)
    for name, bench in BENCHMARKS.items():
        ids = [t.id for t in bench.load()]
        for seed in SEEDS:
            (STREAMS_DIR / f"{name}_seed{seed}.json").write_text(json.dumps(make_stream(ids, seed), indent=0))
