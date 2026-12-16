"""Recompute the tables of docs/PAPER_RESULTS.md, docs/PAPER_APPENDIX.md and docs/GPU_HOURS.md from the logs in this
folder (Python's standard library only).

    python results/paper/recompute.py          # print the tables
    python results/paper/recompute.py --check  # compare every row with the docs', exit 1 if one differs

Accuracies are means over the three streams (seeds), and their ± is the sample standard deviation over the streams.
"""

import gzip
import json
import re
import sys
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).parent
SEEDS = (0, 1, 2)
S, T = "student_gemma_think", "teacher_proxy"
OURS = "MaRTTD"
BENCHES = {"ddxplus": "DDXPlus", "bfcl": "BFCL V4 multi-turn"}
RUNS = {
    "student": f"no_memory_student_{S}",
    "rb": f"full_stream_student_{S}",
    "teacher": f"no_memory_teacher_{T}",
    "ours": f"q3a_on_demand_teacher_no_memory_{T}_{S}",
    "confidence": f"no_memory_student_confidence_{S}",
    "own": f"on_demand_student_{S}",
    "random": f"q3a_at_random_teacher_no_memory_{T}_{S}",
}


def rows_of(run: str) -> list[dict]:
    """A run's rows in the stream's order."""
    with gzip.open(HERE / run / "items.jsonl.gz", "rt") as f:
        return sorted(map(json.loads, f), key=lambda r: r["idx"])


def tokens(row: dict) -> dict:
    """{model: [in, out]} of every call behind a row: the answer, the verdict, the notes, the attempt not served."""
    out = {S: [0, 0], T: [0, 0]}
    shadow = row.get("shadow") or {}
    calls = [(row["actor_model"], row["tokens"]), (shadow.get("actor_model"), shadow.get("tokens"))]
    calls += [(c["model"], c["tokens"]) for c in (row.get("judge"), row.get("extractor"), shadow.get("judge")) if c]
    for model, used in calls:
        if used:
            out[model][0] += used["in"]
            out[model][1] += used["out"]
    return out


def load(bench: str) -> dict:
    """{system: [per seed, [(correct, the teacher answered, tokens) per task]]}, with the systems put together from runs."""
    logs = {key: [rows_of(f"{run}_{bench}_seed{s}") for s in SEEDS] for key, run in RUNS.items()}
    flag = {"random": "drawn", "teacher": None}
    out = {key: [[(r["correct"], r["actor_model"] == T, tokens(r)) for r in rows] for rows in seeds] for key, seeds in logs.items()}
    assert all(r[1] == r_[flag.get(k, "new")] for k in ("ours", "random") for a, b in zip(out[k], logs[k]) for r, r_ in zip(a, b))
    both = lambda a, b: {m: [x + y for x, y in zip(a[m], b[m])] for m in (S, T)}
    out |= {"cascade": [], "ownnotes": [], "nonotes": []}
    for s in SEEDS:
        novel = [r[1] for r in out["ours"][s]]
        # the cascade: the teacher's answer where the student's answer tokens were least probable, as many tasks as ours
        prob = [r["confidence"]["probability"] for r in logs["confidence"][s]]
        low = set(sorted(range(len(prob)), key=lambda i: float("-inf") if prob[i] is None else prob[i])[: sum(novel)])
        out["cascade"].append([(t[0], True, both(a[2], t[2])) if i in low else a
                               for i, (a, t) in enumerate(zip(out["confidence"][s], out["teacher"][s]))])
        for name, base in (("ownnotes", "own"), ("nonotes", "student")):
            out[name].append([t if n else b for n, t, b in zip(novel, out["teacher"][s], out[base][s])])
    return out | {"logs": logs}


def pm(values: list[float], sign: str = "") -> str:
    return f"{mean(values):{sign}.1f} ± {stdev(values):.1f}"


def accuracy(system, keep=lambda s, i: True) -> list[float]:
    """Accuracy (%) of each stream, on the tasks kept."""
    return [100 * mean(r[0] for i, r in enumerate(rows) if keep(s, i)) for s, rows in enumerate(system)]


def calls(system, keep=lambda s, i: True) -> float:
    return mean(100 * mean(r[1] for i, r in enumerate(rows) if keep(s, i)) for s, rows in enumerate(system))


def used(system, model, keep=lambda s, i: True) -> list[float]:
    """Millions of tokens (in, out) a model spends on a stream, mean of the streams."""
    return [mean(sum(r[2][model][k] for i, r in enumerate(rows) if keep(s, i)) for s, rows in enumerate(system)) / 1e6 for k in (0, 1)]


def table(*cells) -> str:
    return "| " + " | ".join(cells) + " |"


def main() -> list[str]:
    data = {b: load(b) for b in BENCHES}
    lines = []
    systems = [("student", "Student"), ("rb", "Student + own memory"), ("cascade", "Cascade"), ("ours", f"**{OURS} (ours)**"), ("teacher", "Teacher")]
    shown = lambda t: "n/a" if not sum(t) else f"{t[0]:.2f} / {t[1]:.2f}"
    for title, part in (("Table I. Main results, whole stream", 1), ("Table II. The last 10% of the stream", 10)):
        for b, d in data.items():
            n = len(d["student"][0])
            keep = lambda s, i: part == 1 or i >= n - n // part
            lines += ["", f"{title}: {BENCHES[b]}"]
            for key, label in systems:
                alone = key in ("student", "rb")
                teacher = used(d[key], T, keep)
                cells = [pm(accuracy(d[key], keep)), "n/a" if alone else f"{calls(d[key], keep):.1f}".replace("100.0", "100")]
                if part == 1:
                    cells += [shown(used(d[key], S)), shown(teacher)]
                cells.append("n/a" if alone else f"{100 * sum(teacher) / sum(used(d['teacher'], T, keep)):.0f}%")
                lines.append(table(label, *cells))

    lines += ["", "Table III. Is the student learning?"]
    for key, label in (("student", "Student"), ("rb", "Student + own memory"), ("ours", f"**Student in {OURS}**"), ("teacher", "Teacher")):
        cells = []
        for d in data.values():
            alone = lambda s, i: not d["ours"][s][i][1]
            here, base = accuracy(d[key], alone), accuracy(d["student"], alone)
            cells += [pm(here), "n/a" if key == "student" else pm([x - y for x, y in zip(here, base)], "+")]
        lines.append(table(label, *cells))

    lines += ["", "Table IV. Ablation of the distillation"]
    for key, label, notes in (("ours", f"**{OURS} (ours)**", "from the teacher's answers"), ("ownnotes", "Own notes", "written by the student alone"),
                              ("nonotes", "No notes", "none (routing only)")):
        lines.append(table(label, notes, *(pm(accuracy(d[key])) for d in data.values())))

    lines += ["", "Table V. Ablation of the trigger"]
    for key, *label in (("ours", "**Novelty in memory (ours)**", "the task, the memory", "nothing"), ("random", "At random", "nothing", "the share")):
        lines.append(table(*label, *(c for d in data.values() for c in (f"{calls(d[key]):.1f}", pm(accuracy(d[key]))))))

    lines += ["", "Table VI. What the retrieved notes do to the student (DDXPlus)"]
    d = data["ddxplus"]
    ours = d["logs"]["ours"]
    source = lambda s, i: ours[s][ours[s][i]["memory_from"][0]]  # the task whose notes task i read
    reads = lambda s, i: not ours[s][i]["new"] and bool(ours[s][i]["memory_from"])
    for label, test in (("the same diagnosis", lambda s, i: source(s, i)["gold"] == ours[s][i]["gold"]),
                        ("another diagnosis", lambda s, i: source(s, i)["gold"] != ours[s][i]["gold"]),
                        ("right for this task", lambda s, i: source(s, i)["extracted_answer"] == ours[s][i]["gold"]),
                        ("wrong for this task", lambda s, i: source(s, i)["extracted_answer"] != ours[s][i]["gold"])):
        keep = lambda s, i: reads(s, i) and test(s, i)
        share = mean(100 * sum(keep(s, i) for i in range(len(ours[s]))) / sum(not r["new"] for r in ours[s]) for s in SEEDS)
        before, after = accuracy(d["student"], keep), accuracy(d["ours"], keep)
        lines.append(table(label, f"{share:.1f}", f"{mean(before):.1f}", f"{mean(after):.1f}", pm([a - b for a, b in zip(after, before)], "+")))
    return lines


def appendix() -> list[str]:
    """The paper's worked example: two DDXPlus tasks of the first stream, the notes of the first, and who read them."""
    ours, student = rows_of(f"{RUNS['ours']}_ddxplus_seed0"), rows_of(f"{RUNS['student']}_ddxplus_seed0")
    novel, later = ours[59], ours[234]
    assert novel["new"] and later["memory_from"] == [59]
    lines = ["", "Appendix. The two tasks, the notes, the later tasks that read them",
             table("Novel task", "60", f"{novel['trigger']['p_yes']:.2f}", f"{novel['extracted_answer']} (the teacher)",
                   f"{novel['shadow']['extracted_answer']} (the student's own attempt)", novel["gold"]),
             table("Later task", "235", f"{later['trigger']['p_yes']:.2f}", f"{later['extracted_answer']} (the student, with the notes)",
                   f"{student[234]['extracted_answer']} (the student without memory)", later["gold"])]
    for note in novel["extractor"]["items"]:
        lines.append(table(*(re.search(rf"## {part} (.*)", note)[1].strip() for part in ("Title", "Description"))))
    readers = [i for i, r in enumerate(ours) if not r["new"] and r["memory_from"] == [59]]
    return lines + [table(*(str(x) for x in (len(readers), sum(ours[i]["correct"] for i in readers), sum(student[i]["correct"] for i in readers))))]


def gpu_hours() -> list[str]:
    """GPU-hours of each method, from the runs' record.json."""
    def hours(key, bench, field="gpu_hours"):
        records = [json.loads((HERE / f"{RUNS[key]}_{bench}_seed{s}" / "record.json").read_text())["hardware"] for s in SEEDS]
        return [r[field] if field in r else sum(j["job_hours"] * r["gpu_count"] for j in r["jobs"]) for r in records], records[0]["gpu_count"]

    lines, total = ["", "GPU-hours by method"], 0
    against = {b: mean(hours("teacher", b)[0]) for b in BENCHES}
    methods = [("student", "Student only"), ("rb", "Student + own memory"), ("ours", "**MaRTTD (ours)**"), ("teacher", "Teacher only"),
               ("random", "MaRTTD, teacher's tasks at random"), ("own", "Student with its own notes on novel tasks"),
               ("confidence", "Student only, answer probability recorded")]
    for key, label in methods:
        cells, both = [], 0
        for b in BENCHES:
            got, gpus = hours(key, b)
            cells += [f"{mean(got):.1f}", f"{100 * mean(got) / against[b]:.0f}%"]
            both += sum(got)
        total += both
        lines.append(table(label, str(gpus), *cells, f"{both:.1f}"))
    lines.append(table("**All 42 runs**", "", "", "", "", "", f"**{total:.1f}**"))
    lines += ["", "GPU-hours of a stream, three ways"]
    for key, label in (("ours", "**MaRTTD (ours)**"), ("random", "MaRTTD, teacher's tasks at random"), ("teacher", "Teacher only")):
        lines.append(table(label, *(f"{mean(hours(key, b, field)[0]):.1f}" for b in BENCHES for field in ("gpu_hours", "gpu_hours_running", "whole jobs"))))
    return lines


if __name__ == "__main__":
    lines = main() + appendix() + gpu_hours()
    print("\n".join(lines))
    if "--check" in sys.argv:
        docs = [x for name in ("PAPER_RESULTS", "PAPER_APPENDIX", "GPU_HOURS") for x in (HERE.parents[1] / "docs" / f"{name}.md").read_text().splitlines()]
        rows = [x for x in lines if x.startswith("|")]
        wrong = [x for x in rows if x not in docs]
        print(f"\n{len(rows) - len(wrong)} of {len(rows)} rows are in the docs as recomputed", *wrong, sep="\n")
        sys.exit(bool(wrong))
