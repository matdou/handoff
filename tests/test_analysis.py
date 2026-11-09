import json
import sys

import numpy as np

from handoff import analysis


def write_run(root, condition, seed, correct, handoff_at=None, teacher=None, suffix=""):
    """handoff_at: the stream position where phase 2 starts."""
    d = root / f"{condition}_{teacher}_s{seed}{suffix}"
    d.mkdir()
    models = {"student": {"name": "student_gemma"}} | ({"teacher": {"name": teacher}} if teacher else {})
    (d / "run.json").write_text(json.dumps({
        "benchmark": "ddxplus", "seed": seed, "models": models, "condition": {"name": condition},
    }))
    phase = lambda i: 2 if handoff_at is not None and i >= handoff_at else 1
    (d / "items.jsonl").write_text("".join(
        json.dumps({"idx": i, "phase": phase(i), "correct": c, "tokens": {"in": 10, "out": 5}}) + "\n"
        for i, c in enumerate(correct)))


def test_summary_and_plots(tmp_path, monkeypatch):
    results = tmp_path / "results"
    results.mkdir()
    for seed in range(3):
        write_run(results, "no_memory_student", seed, [i % 2 == 0 for i in range(100)])  # 50%
        # q1: 0% before the handoff at 40, 100% after
        write_run(results, "q1_frozen", seed, [i >= 40 for i in range(100)], handoff_at=40)
        # half_stream: handoff at half the stream, here 0% before and 100% after
        write_run(results, "half_stream_student", seed, [i >= 50 for i in range(100)], handoff_at=50)
        # the same condition with two teachers: two rows, not six seeds
        write_run(results, "q3b_reverse_shadow", seed, [True] * 100, teacher="teacher_a")
        write_run(results, "q3b_reverse_shadow", seed, [False] * 100, teacher="teacher_b")
    write_run(results, "no_memory_student", 0, [False] * 10, suffix="_limit10")  # a smoke test, not a fourth seed

    groups = analysis.group(analysis.load_runs(results))
    table = analysis.summary_table(groups)
    assert "| ddxplus | student_gemma | no_memory_student | 3 | 100 | 50.0 ± 0.0 | — | — |" in table
    assert "| ddxplus | student_gemma | q1_frozen | 3 | 100 | 60.0 ± 0.0 | 0.0 ± 0.0 | 100.0 ± 0.0 |" in table
    assert "| ddxplus | student_gemma | half_stream_student | 3 | 100 | 50.0 ± 0.0 | 0.0 ± 0.0 | 100.0 ± 0.0 |" in table
    assert "| ddxplus | student_gemma | q3b_reverse_shadow (teacher_a) | 3 | 100 | 100.0 ± 0.0 | — | — |" in table
    assert "| ddxplus | student_gemma | q3b_reverse_shadow (teacher_b) | 3 | 100 | 0.0 ± 0.0 | — | — |" in table

    out = tmp_path / "plots"
    monkeypatch.setattr(sys, "argv", ["analysis", str(results), "--out", str(out), "--window", "10"])
    analysis.main()
    assert {p.name for p in out.iterdir()} == {
        "ddxplus_student_gemma_stream.png", "ddxplus_student_gemma_tokens.png", "ddxplus_student_gemma_accuracy.png"}


def test_runs_from_before_reasoningbank_still_load(tmp_path):
    """They recorded a single "model" instead of one per role."""
    d = tmp_path / "no_memory_teacher_teacher_flash_38_math500_seed0"
    d.mkdir()
    (d / "run.json").write_text(json.dumps({
        "benchmark": "math500", "seed": 0, "model": {"name": "teacher_flash_38"},
        "condition": {"name": "no_memory_teacher", "handoff_at": None},
    }))
    (d / "items.jsonl").write_text(json.dumps({"idx": 0, "phase": 1, "correct": True, "tokens": {"in": 10, "out": 5}}) + "\n")
    assert analysis.load_runs(tmp_path)[0]["model"] == "teacher_flash_38"


def test_unfinished_run_splits_where_phase_2_started(tmp_path):
    """half_stream_student stopped after 70 of 100 tasks: before/after split at task 50, not at half of 70."""
    write_run(tmp_path, "half_stream_student", 0, [i >= 50 for i in range(70)], handoff_at=50)
    assert "| 70 | 28.6 | 0.0 | 100.0 |" in analysis.summary_table(analysis.group(analysis.load_runs(tmp_path)))


def test_tokens_count_the_judge_and_extractor_too():
    row = {"tokens": {"in": 1, "out": 2}, "judge": {"tokens": {"in": 3, "out": 4}}, "extractor": {"tokens": {"in": 5, "out": 6}}}
    assert analysis.total_tokens(row) == 21
    assert analysis.total_tokens(row | {"judge": None, "extractor": None}) == 3
    shadow = {"tokens": {"in": 7, "out": 8}, "judge": {"tokens": {"in": 9, "out": 10}}}
    assert analysis.total_tokens(row | {"shadow": shadow}) == 21 + 34
    assert analysis.total_tokens(row | {"shadow": shadow | {"judge": None}}) == 21 + 15


def test_rolling():
    assert np.allclose(analysis.rolling(np.array([1, 0, 1, 1.0]), 2), [1, 0.5, 0.5, 1])
