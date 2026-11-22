"""The paper's tables and Figure 1, from finished runs (docs/PAPER_RESULTS.md has the runs and their commands).

Usage: python -m handoff.paper <results_dir> [<results_dir> ...]

Reads <results_dir>/<run>/items.jsonl for student_gemma_think and teacher_proxy on DDXPlus and BFCL, seeds 0-2, and
prints, as Markdown:
  Table 1   the handoff paradigms: the student alone on the last 50% of the stream, after a handoff at 50%
  Table 2   the teacher on demand, on the whole stream
  Figure 1  the share of the tasks the teacher works on, in each tenth of the stream
  Table 3   on demand against its ablations, and the differences between them
  Phase 2   on demand and at random, only the tasks the student answers alone: on the whole stream and its last 50%

A gain is the difference between two runs of the same seed, task by task. Its ± is the standard error of the mean
difference when the tasks of one type in a seed (a DDXPlus diagnosis, a BFCL scenario) count as one group: they read
the same few memory items, so they go right or wrong together. The teacher's tokens are the input and output tokens
of every call it makes, as a share of what its own ReasoningBank run spends on the whole stream.
"""

import argparse
from pathlib import Path

import numpy as np

from handoff.bench.streams import load_stream
from handoff.config import ConditionConfig, load
from handoff.run import read_rows

STUDENT, TEACHER = "student_gemma_think", "teacher_proxy"
BENCHMARKS = {"ddxplus": "DDXPlus", "bfcl": "BFCL"}
SEEDS = (0, 1, 2)
OWN, TEACHER_OWN = "full_stream_student", "full_stream_teacher"  # each model's own ReasoningBank, on the whole stream
FROZEN = "half_stream_student"  # the student's own ReasoningBank, frozen at 50% like the handoffs' memory


def run_name(condition: str, bench: str, seed: int) -> str:
    """The folder handoff.run writes this condition's run to."""
    config = load(ConditionConfig, "conditions", condition)
    used = {role for p in (config.phase1, config.phase2) if p for role in (*p.actors, p.judge, p.extractor)}
    models = [model for role, model in (("teacher", TEACHER), ("student", STUDENT)) if role in used]
    return f"{condition}_{'_'.join(models)}_{bench}_seed{seed}"


def load_runs(results: list[Path], condition: str, bench: str) -> dict[int, list[dict]]:
    """{seed: the run's rows in stream order}, each from the first results directory that has the whole stream."""
    runs = {}
    for seed in SEEDS:
        name, n = run_name(condition, bench, seed), len(load_stream(bench, seed))
        found = [sorted(read_rows(d / name / "items.jsonl"), key=lambda r: r["idx"]) for d in results]
        whole = [rows for rows in found if [r["idx"] for r in rows] == list(range(n))]
        if not whole:
            raise SystemExit(f"{name}: no run with all {n} tasks (rows found: {[len(rows) for rows in found]}).")
        runs[seed] = whole[0]
    return runs


def kind(bench: str, row: dict) -> str:
    """A task's type: its diagnosis (DDXPlus), or the scenario its four variants share (BFCL)."""
    return row["task_id"].rsplit("_", 1)[1] if bench == "bfcl" else row["gold"]


def grouped_se(diffs, groups) -> float:
    """Standard error of the mean of per-task differences when the tasks of a group move together (cluster-robust:
    from each group's summed deviations). groups: one label per difference."""
    d = np.asarray(diffs, float)
    d = d - d.mean()
    sums: dict = {}
    for x, g in zip(d, groups):
        sums[g] = sums.get(g, 0.0) + x
    s = np.array(list(sums.values()))
    return float(np.sqrt(len(s) / (len(s) - 1) * (s ** 2).sum()) / len(d))


def accuracy(runs: dict, start: int = 0) -> float:
    """Mean over seeds of the accuracy (%) on the tasks from stream position `start` on."""
    return float(np.mean([100 * np.mean([r["correct"] for r in rows[start:]]) for rows in runs.values()]))


def gain(bench: str, runs: dict, other: dict, start: int = 0) -> str:
    """`runs` minus `other` in points, paired by task from position `start` on, with its grouped standard error."""
    diffs = [100.0 * (a["correct"] - b["correct"]) for s in SEEDS for a, b in zip(runs[s][start:], other[s][start:])]
    groups = [(s, kind(bench, row)) for s in SEEDS for row in other[s][start:]]
    return f"{np.mean(diffs):+.1f} ± {grouped_se(diffs, groups):.1f}".replace("-", "−")


def teacher_tokens(rows: list[dict]) -> int:
    """Input and output tokens of every call the teacher made in a run: its answers, verdicts and memory items."""
    calls = []
    for r in rows:
        calls += [r] if r["actor_model"] == TEACHER else []
        calls += [r[part] for part in ("judge", "extractor") if r.get(part) and r[part]["model"] == TEACHER]
        shadow = r.get("shadow")  # shadow mode: the student's attempt, which the teacher judges too
        calls += [shadow["judge"]] if shadow and shadow["judge"] and shadow["judge"]["model"] == TEACHER else []
    return sum(c["tokens"]["in"] + c["tokens"]["out"] for c in calls)


def token_share(runs: dict, teacher_own: dict) -> str:
    return f"{np.mean([100 * teacher_tokens(runs[s]) / teacher_tokens(teacher_own[s]) for s in SEEDS]):.1f}%"


def on_teacher(row: dict) -> bool:
    """Whether phase 1's roles (the teacher's) worked on the task: a new one, a drawn one, or one before the handoff."""
    return bool(row.get("new", row.get("drawn", row["phase"] == 1)))


def task_share(runs: dict) -> str:
    return f"{np.mean([100 * np.mean([on_teacher(r) for r in rows]) for rows in runs.values()]):.1f}%"


def phase2(bench: str, runs: dict, own: dict, start: int = 0) -> list[str]:
    """Phase 2's tasks of on-demand or at-random runs (the ones the student answers alone) from stream position
    `start` on, all the seeds' tasks together: their share of those positions, and the accuracy on them with the gain
    over `own` on the same tasks."""
    tasks = [(s, i) for s in SEEDS for i in range(start, len(runs[s])) if not on_teacher(runs[s][i])]
    right = np.array([100.0 * runs[s][i]["correct"] for s, i in tasks])
    diffs = right - np.array([100.0 * own[s][i]["correct"] for s, i in tasks])
    groups = [(s, kind(bench, own[s][i])) for s, i in tasks]
    share = 100 * len(tasks) / sum(len(runs[s]) - start for s in SEEDS)
    score = f"{right.mean():.1f} ({diffs.mean():+.1f} ± {grouped_se(diffs, groups):.1f})"
    return [f"{share:.1f}%", score.replace("-", "−")]


def roles(condition: str) -> str:
    """Who answers / judges / writes the memory in the condition's phase 1."""
    p = load(ConditionConfig, "conditions", condition).phase1
    return " / ".join(["both" if len(p.actors) > 1 else p.actors[0], p.judge, p.extractor])


def table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(line) + " |" for line in [header, ["---"] * len(header), *rows])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path, nargs="+", help="directories of run folders, as $HANDOFF_RESULTS")
    args = p.parse_args()
    names = list(BENCHMARKS.values())
    halfway = {b: len(load_stream(b, SEEDS[0])) // 2 for b in BENCHMARKS}
    runs = {b: {} for b in BENCHMARKS}  # benchmark -> condition -> seed -> rows

    def get(bench, condition):
        if condition not in runs[bench]:
            runs[bench][condition] = load_runs(args.results, condition, bench)
        return runs[bench][condition]

    def scores(condition, base, last_half=False):
        """Per benchmark: the condition's accuracy and, unless it is the base itself, its gain over the base."""
        out = []
        for b in BENCHMARKS:
            start = halfway[b] if last_half else 0
            acc = f"{accuracy(get(b, condition), start):.1f}"
            out.append(acc if condition == base else f"{acc} ({gain(b, get(b, condition), get(b, base), start)})")
        return out

    def tokens(condition):
        return " / ".join(token_share(get(b, condition), get(b, TEACHER_OWN)) for b in BENCHMARKS)

    def differences(pairs, last_half=False):
        print("\nDifferences, on the same tasks:\n")
        print(table(["", *names], [
            [label, *(gain(b, get(b, a), get(b, c), halfway[b] if last_half else 0) for b in BENCHMARKS)] for label, a, c in pairs
        ]))

    print("## Table 1: the paradigms\n")
    print("Handoff after 50% of the stream. Accuracy (%) of the student alone on the last 50%, and in brackets the gain "
          "over the student's own ReasoningBank.\n")
    handoffs = [("Q1, plain handover", "q1_frozen"), ("Q3a, shadow", "q3a_shadow"), ("Q3b, reverse shadow", "q3b_reverse_shadow")]
    print(table(["", "Answers / judges / writes", f"Teacher tokens ({' / '.join(names)})", *names], [
        ["Student, no memory", "", "none", *scores("no_memory_student", FROZEN, last_half=True)],
        ["Student's own ReasoningBank", roles(FROZEN), "none", *scores(FROZEN, FROZEN, last_half=True)],
        *([label, roles(c), tokens(c), *scores(c, FROZEN, last_half=True)] for label, c in handoffs),
        ["The teacher itself", "", "all", *scores(TEACHER_OWN, FROZEN, last_half=True)],
    ]))
    differences([("Q3a minus Q1", "q3a_shadow", "q1_frozen"), ("Q3b minus Q1", "q3b_reverse_shadow", "q1_frozen"),
                 ("Q3a minus Q3b", "q3a_shadow", "q3b_reverse_shadow")], last_half=True)

    print("\n## Table 2: the teacher on demand\n")
    print("Whole stream. Accuracy (%), and in brackets the gain over the student's own ReasoningBank.\n")
    header = [""]
    for name in names:
        header += [f"Teacher on, {name} (tasks / tokens)", name]

    def row2(label, condition, cost=None):
        line = [label]
        for b, score in zip(BENCHMARKS, scores(condition, OWN)):
            line += [cost or f"{task_share(get(b, condition))} / {token_share(get(b, condition), get(b, TEACHER_OWN))}", score]
        return line

    print(table(header, [row2("Student's own ReasoningBank", OWN, "none"), row2("On demand, Q3a", "q3a_on_demand"),
                         row2("On demand, Q3b", "q3b_on_demand"), row2("Teacher's own ReasoningBank", TEACHER_OWN, "all")]))
    differences([("On demand Q3a minus the teacher's own", "q3a_on_demand", TEACHER_OWN),
                 ("On demand Q3b minus the teacher's own", "q3b_on_demand", TEACHER_OWN),
                 ("On demand, Q3a minus Q3b", "q3a_on_demand", "q3b_on_demand")])

    print("\n## Figure 1: the teacher disengages\n")
    print("On demand: the teacher's share of the tasks in each tenth of the stream (%).\n")

    def tenths(b):
        shares = []
        for rows in get(b, "q3b_on_demand").values():  # the three on-demand conditions call the same tasks new
            edges = np.linspace(0, len(rows), 11).astype(int)
            shares.append([100 * np.mean([r["new"] for r in rows[lo:hi]]) for lo, hi in zip(edges[:-1], edges[1:])])
        return [f"{x:.0f}" for x in np.mean(shares, axis=0)]

    print(table(["Tenth", *map(str, range(1, 11))], [[BENCHMARKS[b], *tenths(b)] for b in BENCHMARKS]))

    print("\n## Table 3: ablations\n")
    print("Whole stream. Gain over the student's own ReasoningBank.\n")
    ablations = [("The new tasks (on demand)", "q3a_on_demand", "Q3a"), ("The new tasks (on demand)", "q3b_on_demand", "Q3b"),
                 ("As many tasks, at random", "q3a_at_random", "Q3a"), ("As many tasks, at random", "q3b_at_random", "Q3b"),
                 ("The new tasks", "q1_on_demand", "Q1 (the teacher answers and writes the memory)")]
    print(table(["Teacher works on", "Roles", f"Teacher tokens ({' / '.join(names)})", *names], [
        [label, q, tokens(c), *(gain(b, get(b, c), get(b, OWN)) for b in BENCHMARKS)] for label, c, q in ablations
    ]))
    differences([("At random minus on demand, Q3a", "q3a_at_random", "q3a_on_demand"),
                 ("At random minus on demand, Q3b", "q3b_at_random", "q3b_on_demand"),
                 ("Q1 roles minus Q3a, on demand", "q1_on_demand", "q3a_on_demand"),
                 ("Q1 roles minus Q3b, on demand", "q1_on_demand", "q3b_on_demand")])

    print("\n## Phase 2 only: the student's answers\n")
    print("On demand and at random, phase 2's roles are the student alone, on the tasks the teacher does not work on. "
          "Their share of the tasks, the accuracy (%) on them and, in brackets, the gain over the student's own "
          "ReasoningBank on the same tasks.")
    alone = [("On demand, Q3a", "q3a_on_demand"), ("On demand, Q3b", "q3b_on_demand"), ("On demand, Q1", "q1_on_demand"),
             ("At random, Q3a", "q3a_at_random"), ("At random, Q3b", "q3b_at_random")]
    header = [""]
    for name in names:
        header += [f"{name}: share of the tasks", name]
    for title, last_half in (("Whole stream", False), ("Last 50% of the stream", True)):
        print(f"\n{title}:\n")
        print(table(header, [
            [label, *(cell for b in BENCHMARKS for cell in phase2(b, get(b, c), get(b, OWN), halfway[b] if last_half else 0))]
            for label, c in alone
        ]))


if __name__ == "__main__":
    main()
