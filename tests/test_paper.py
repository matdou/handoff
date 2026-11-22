import numpy as np
import pytest

from handoff import paper

STUDENT, TEACHER = paper.STUDENT, paper.TEACHER


def test_run_names_are_the_folders_handoff_run_writes():
    assert paper.run_name("q3a_on_demand", "ddxplus", 0) == f"q3a_on_demand_{TEACHER}_{STUDENT}_ddxplus_seed0"
    assert paper.run_name("full_stream_teacher", "bfcl", 2) == f"full_stream_teacher_{TEACHER}_bfcl_seed2"
    assert paper.run_name("half_stream_student", "bfcl", 1) == f"half_stream_student_{STUDENT}_bfcl_seed1"


def test_grouped_se_counts_tasks_that_move_together_as_one_draw():
    diffs = [1.0, 0.0, 1.0, 0.0, 0.0]
    assert paper.grouped_se(diffs, range(5)) == pytest.approx(np.std(diffs, ddof=1) / np.sqrt(5))  # each its own group
    # Two tasks per group, always the same: three draws, not six.
    assert paper.grouped_se([1, 1, 0, 0, 1, 1], "aabbcc") == pytest.approx(np.std([1, 0, 1], ddof=1) / np.sqrt(3))


def row(idx, correct, actor=STUDENT, gold="flu", **more):
    return {"idx": idx, "task_id": f"multi_turn_base_{idx}", "gold": gold, "phase": 1, "correct": correct,
            "actor_model": actor, "tokens": {"in": 10, "out": 5}, "judge": None, "extractor": None, **more}


def test_gain_pairs_two_runs_task_by_task():
    """Per seed: four tasks of two diagnoses. One run is right on all, the other only on the second diagnosis."""
    golds = ["flu", "flu", "cold", "cold"]
    a = {s: [row(i, True, gold=g) for i, g in enumerate(golds)] for s in paper.SEEDS}
    b = {s: [row(i, g == "cold", gold=g) for i, g in enumerate(golds)] for s in paper.SEEDS}
    assert paper.accuracy(a) == 100 and paper.accuracy(b) == 50 and paper.accuracy(b, start=2) == 100
    assert paper.gain("ddxplus", a, b) == "+50.0 ± 22.4"  # six groups (seed, diagnosis) of two tasks: ±100 each
    assert paper.gain("ddxplus", b, a) == "−50.0 ± 22.4"
    assert paper.gain("ddxplus", a, b, start=2) == "+0.0 ± 0.0"  # the last half: both are right
    # On BFCL the type is the scenario: here every task is its own, so the error is the plain one over 12 tasks.
    assert paper.gain("bfcl", a, b) == f"+50.0 ± {np.std([100, 100, 0, 0] * 3, ddof=1) / np.sqrt(12):.1f}"


def test_teacher_tokens_count_every_call_the_teacher_makes():
    def call(model):
        return {"model": model, "tokens": {"in": 100, "out": 1}}

    rows = [
        row(0, True),  # the student alone: nothing of the teacher's
        row(1, True, judge=call(TEACHER), extractor=call(TEACHER)),  # reverse shadow: the teacher judges and writes
        row(2, True, actor=TEACHER, judge=call(TEACHER), extractor=call(STUDENT),  # shadow: it answers and judges both
            shadow={"actor_model": STUDENT, "tokens": {"in": 7, "out": 7}, "judge": call(TEACHER)}),
    ]
    assert paper.teacher_tokens(rows) == 202 + (15 + 101 + 101)
    assert paper.token_share({s: rows for s in paper.SEEDS}, {s: rows + rows for s in paper.SEEDS}) == "50.0%"


def test_the_teacher_works_on_new_tasks_drawn_tasks_or_the_tasks_before_the_handoff():
    rows = [row(0, True, new=True), row(1, True, new=False), row(2, True, drawn=True), row(3, True, drawn=False),
            row(4, True), row(5, True) | {"phase": 2}]
    assert [paper.on_teacher(r) for r in rows] == [True, False, True, False, True, False]
    assert paper.task_share({0: rows}) == "50.0%"


def test_phase_2_scores_only_the_tasks_the_student_answers_alone():
    """Per seed: the teacher works on tasks 0 and 3 (new), the student answers 1 (right) and 2 (wrong) alone. Its own
    ReasoningBank run gets both wrong."""
    runs = {s: [row(0, True, new=True), row(1, True, gold="cold", new=False), row(2, False, new=False),
                row(3, False, new=True)] for s in paper.SEEDS}
    own = {s: [row(0, False), row(1, False, gold="cold"), row(2, False), row(3, True)] for s in paper.SEEDS}
    assert paper.phase2("ddxplus", runs, own) == ["50.0%", "50.0 (+50.0 ± 22.4)"]  # six groups of one task: ±50 each
    assert paper.phase2("ddxplus", runs, own, start=2) == ["50.0%", "0.0 (+0.0 ± 0.0)"]  # task 2 only
    drawn = {s: [row(i, True, drawn=i == 0) for i in range(4)] for s in paper.SEEDS}  # at random: all but task 0
    assert paper.phase2("ddxplus", drawn, own) == ["75.0%", "100.0 (+66.7 ± 9.9)"]


def test_roles_come_from_the_condition():
    assert paper.roles("q3a_on_demand") == paper.roles("q3a_shadow") == "both / teacher / student"
    assert paper.roles("q3b_at_random") == "student / teacher / teacher"
