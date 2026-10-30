import json
import sys

import numpy as np

from handoff import analysis


def write_run(root, condition, seed, correct, handoff_at=None):
    d = root / f"{condition}_s{seed}"
    d.mkdir()
    (d / "run.json").write_text(json.dumps({
        "benchmark": "ddxplus", "seed": seed, "model": {"name": "student_gemma"},
        "condition": {"name": condition, "handoff_at": handoff_at},
    }))
    (d / "items.jsonl").write_text("".join(
        json.dumps({"idx": i, "correct": c, "tokens": {"in": 10, "out": 5}}) + "\n" for i, c in enumerate(correct)))


def test_summary_and_plots(tmp_path, monkeypatch):
    results = tmp_path / "results"
    results.mkdir()
    for seed in range(3):
        write_run(results, "no_memory_student", seed, [i % 2 == 0 for i in range(100)])  # 50%
        # q1: 0% before the handoff at 40, 100% after
        write_run(results, "q1_frozen", seed, [i >= 40 for i in range(100)], handoff_at=40)

    groups = analysis.group(analysis.load_runs(results))
    table = analysis.summary_table(groups)
    assert "| ddxplus | student_gemma | no_memory_student | 3 | 100 | 50.0 ± 0.0 | — | — |" in table
    assert "| ddxplus | student_gemma | q1_frozen | 3 | 100 | 60.0 ± 0.0 | 0.0 ± 0.0 | 100.0 ± 0.0 |" in table

    out = tmp_path / "plots"
    monkeypatch.setattr(sys, "argv", ["analysis", str(results), "--out", str(out), "--window", "10"])
    analysis.main()
    assert {p.name for p in out.iterdir()} == {
        "ddxplus_student_gemma_stream.png", "ddxplus_student_gemma_tokens.png", "ddxplus_student_gemma_accuracy.png"}


def test_rolling():
    assert np.allclose(analysis.rolling(np.array([1, 0, 1, 1.0]), 2), [1, 0.5, 0.5, 1])


def test_run_model_reads_old_and_new_run_json():
    assert analysis.run_model({"model": {"name": "student_gemma"}}) == "student_gemma"
    assert analysis.run_model({"models": {"teacher": {"name": "teacher_flash_38"}, "student": {"name": "student_gemma"}}}) == "student_gemma"
    assert analysis.run_model({"models": {"teacher": {"name": "teacher_flash_38"}}}) == "teacher_flash_38"
