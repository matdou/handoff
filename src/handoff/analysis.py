"""Summaries and plots from run directories (results/<run_id>/{run.json,items.jsonl}).

Usage: python -m handoff.analysis <results_dir> [--out plots] [--window 50]

Prints one table row per (benchmark, student, condition), averaged over seeds, and writes per
benchmark and student:
  <benchmark>_<model>_stream.png   rolling accuracy over the stream, one line per condition,
                                   mean ± std band across seeds, dashed line at the handoff point
  <benchmark>_<model>_tokens.png   cumulative tokens (in + out) over the stream
  <benchmark>_<model>_accuracy.png accuracy after the handoff per condition, all on the same tasks
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no display (works on the cluster)
import matplotlib.pyplot as plt
import numpy as np

from handoff.run import read_rows

# Color follows the condition, in a fixed order (validated categorical palette, light surface). half_stream_student
# reuses full_stream_teacher's color: runs without a student are plotted in their teacher's own panel.
CONDITIONS = ["no_memory_teacher", "no_memory_student", "full_stream_teacher", "full_stream_student",
              "half_stream_student", "q1_frozen", "q2_continue", "q3a_shadow", "q3b_reverse_shadow"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#1baf7a", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
COLOR = dict(zip(CONDITIONS, COLORS))
INK, MUTED, GRID = "#2b2b2a", "#6b6a64", "#e4e3dc"


def load_runs(results_dir: Path) -> list[dict]:
    """One run per (benchmark, model, condition, seed): a --limit run has its own directory, so keep the longest."""
    runs = {}
    for run_json in sorted(results_dir.glob("*/run.json")):
        meta = json.loads(run_json.read_text())
        rows = sorted(read_rows(run_json.parent / "items.jsonl"), key=lambda r: r["idx"])
        if rows:
            models = meta.get("models") or {"actor": meta["model"]}  # runs from before ReasoningBank had one model
            model = models.get("student") or next(iter(models.values()))  # the student, or a teacher-only run's teacher
            condition = meta["condition"]["name"]
            if "student" in models and "teacher" in models:  # with another teacher, it's another condition
                condition += f" ({models['teacher']['name']})"
            run = {
                "benchmark": meta["benchmark"], "model": model["name"], "seed": meta["seed"], "condition": condition,
                "handoff_at": next((i for i, r in enumerate(rows) if r["phase"] == 2), None),  # None: no phase 2 (yet)
                "correct": np.array([r["correct"] for r in rows], dtype=float),
                "tokens": np.array([total_tokens(r) for r in rows], dtype=float),
            }
            key = (run["benchmark"], run["model"], run["condition"], run["seed"])
            if key not in runs or len(rows) > len(runs[key]["correct"]):
                runs[key] = run
    return list(runs.values())


def total_tokens(row: dict) -> int:
    """In + out tokens of every model call a task made: the actor's, and in a learning phase the judge's and extractor's.
    In shadow mode, also the second actor's attempt and the judge's verdict on it."""
    calls = [row["tokens"]] + [row[part]["tokens"] for part in ("judge", "extractor") if row.get(part)]
    shadow = row.get("shadow")
    if shadow:
        calls += [shadow["tokens"]] + ([shadow["judge"]["tokens"]] if shadow["judge"] else [])
    return sum(c["in"] + c["out"] for c in calls)


def config_name(condition: str) -> str:
    """The condition's config name: "q1_frozen (teacher_proxy)" -> "q1_frozen"."""
    return condition.split(" (")[0]


def color(condition: str) -> str:
    return COLOR.get(config_name(condition), MUTED)


def group(runs: list[dict]) -> dict[tuple, list[dict]]:
    """(benchmark, model, condition) -> runs over seeds, truncated to the shortest stream."""
    groups = defaultdict(list)
    for run in runs:
        groups[run["benchmark"], run["model"], run["condition"]].append(run)
    for seeds in groups.values():
        n = min(len(r["correct"]) for r in seeds)
        for r in seeds:
            r["correct"], r["tokens"] = r["correct"][:n], r["tokens"][:n]
    return groups


def mean_std(values) -> str:
    values = np.asarray(values) * 100
    return f"{values.mean():.1f} ± {values.std(ddof=1):.1f}" if len(values) > 1 else f"{values.mean():.1f}"


def summary_table(groups) -> str:
    lines = ["| benchmark | student | condition | seeds | tasks | accuracy % | before handoff % | after handoff % |",
             "|---|---|---|---|---|---|---|---|"]
    for (bench, model, cond), seeds in sorted(groups.items()):
        m = seeds[0]["handoff_at"]
        before = mean_std([r["correct"][:m].mean() for r in seeds]) if m else "—"
        after = mean_std([r["correct"][m:].mean() for r in seeds]) if m else "—"
        lines.append(f"| {bench} | {model} | {cond} | {len(seeds)} | {len(seeds[0]['correct'])} | "
                     f"{mean_std([r['correct'].mean() for r in seeds])} | {before} | {after} |")
    return "\n".join(lines)


def rolling(x: np.ndarray, window: int) -> np.ndarray:
    """Trailing mean; the first points average over what exists so far."""
    c = np.cumsum(np.insert(x, 0, 0))
    i = np.arange(1, len(x) + 1)
    return (c[i] - c[np.maximum(i - window, 0)]) / np.minimum(i, window)


def style(ax, xlabel, ylabel):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)  # grid behind the data
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)


def legend_above(ax, n):
    """Legend in a row above the plot, clear of the data and the handoff line; title moves up a row."""
    ax.legend(frameon=False, fontsize=8, ncol=n, loc="lower right", bbox_to_anchor=(1, 1.0))
    ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=11, color=INK, pad=22)


def label_line_ends(ax, ys: dict):
    """Direct labels at the right end of each line (identity is never color alone)."""
    for cond, y in ys.items():
        ax.annotate(cond, (len(y) - 1, y[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)


def plot_stream(cells: dict, window: int, title: str, path: Path):
    fig, ax = plt.subplots(figsize=(8, 4))
    ends, handoff = {}, None
    for cond, seeds in cells.items():
        curves = np.array([rolling(r["correct"], window) for r in seeds]) * 100
        x = np.arange(curves.shape[1])
        mean = curves.mean(axis=0)
        ax.plot(x, mean, color=color(cond), linewidth=2, label=cond)
        if len(seeds) > 1:
            std = curves.std(axis=0, ddof=1)
            ax.fill_between(x, np.clip(mean - std, 0, 100), np.clip(mean + std, 0, 100),
                            color=color(cond), alpha=0.15, linewidth=0)
        ends[cond] = mean
        handoff = handoff or seeds[0]["handoff_at"]
    if handoff:
        ax.axvline(handoff, color=MUTED, linestyle="--", linewidth=1)
        ax.annotate("handoff", (handoff, 1), xycoords=("data", "axes fraction"), xytext=(4, -10),
                    textcoords="offset points", fontsize=8, color=MUTED)
    label_line_ends(ax, ends)
    style(ax, "stream position", f"rolling accuracy % (window {window})")
    ax.set_ylim(0, 100)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    if len(cells) > 1:  # a single line is named by its direct label
        legend_above(ax, len(cells))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_tokens(cells: dict, title: str, path: Path):
    fig, ax = plt.subplots(figsize=(8, 4))
    ends = {}
    for cond, seeds in cells.items():
        y = np.mean([np.cumsum(r["tokens"]) for r in seeds], axis=0) / 1e6
        x = np.arange(len(y))
        ax.plot(x, y, color=color(cond), linewidth=2, label=cond)
        ends[cond] = y
    label_line_ends(ax, ends)
    style(ax, "stream position", "cumulative tokens (millions, in + out)")
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    if len(cells) > 1:
        legend_above(ax, len(cells))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_accuracy(cells: dict, title: str, path: Path):
    """Accuracy after the handoff, mean ± std over seeds. Single-phase conditions are scored on the same tasks, after
    the panel's handoff (the whole stream if no condition has one)."""
    conds = list(cells)
    handoff = next((s[0]["handoff_at"] for s in cells.values() if s[0]["handoff_at"]), 0)
    vals = [[r["correct"][r["handoff_at"] or handoff:].mean() * 100 for r in cells[c]] for c in conds]
    means = [np.mean(v) for v in vals]
    errs = [np.std(v, ddof=1) if len(v) > 1 else 0 for v in vals]
    fig, ax = plt.subplots(figsize=(max(4, 1.2 * len(conds) + 2), 4))
    ax.bar(range(len(conds)), means, width=0.6, color=[color(c) for c in conds],
                  edgecolor="white", linewidth=2, yerr=errs, error_kw={"ecolor": MUTED, "elinewidth": 1})
    for i, (m, e) in enumerate(zip(means, errs)):  # value above the error bar
        ax.annotate(f"{m:.1f}", (i, m + e), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(conds)), conds, rotation=20, ha="right")
    ax.set_xlim(-1, len(conds))  # keeps a lone bar from filling the whole width
    style(ax, "", "accuracy after handoff %")
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results_dir", type=Path)
    p.add_argument("--out", type=Path, default=Path("plots"))
    p.add_argument("--window", type=int, default=50)
    args = p.parse_args()

    groups = group(load_runs(args.results_dir))
    print(summary_table(groups))

    args.out.mkdir(parents=True, exist_ok=True)
    by_panel = defaultdict(dict)  # (benchmark, model) -> {condition: runs}
    for (bench, model, cond), seeds in groups.items():
        by_panel[bench, model][cond] = seeds
    for (bench, model), cells in by_panel.items():
        rank = {c: i for i, c in enumerate(CONDITIONS)}
        cells = dict(sorted(cells.items(), key=lambda kv: rank.get(config_name(kv[0]), 99)))
        title = f"{bench} · {model}"
        plot_stream(cells, args.window, title, args.out / f"{bench}_{model}_stream.png")
        plot_tokens(cells, title, args.out / f"{bench}_{model}_tokens.png")
        plot_accuracy(cells, title, args.out / f"{bench}_{model}_accuracy.png")
    print(f"plots written to {args.out}/")


if __name__ == "__main__":
    main()
