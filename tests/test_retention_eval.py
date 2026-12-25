"""Standalone unittest suite for learning_eval."""

from __future__ import annotations

import unittest
from datetime import date

from scripts.evaluate_retention import summarize


def rec(
    learner: str, concept: str, day: str, form: str, correct: bool = True, hinted: bool = False
) -> dict[str, object]:
    return {"learner": learner, "concept": concept, "day": day, "form": form, "correct": correct, "hinted": hinted}


class TestLearningEval(unittest.TestCase):
    def test_empty_and_zero_denominators(self) -> None:
        empty = {"eligible": 0, "tested": 0, "passed": 0, "coverage": None, "accuracy": None}
        self.assertEqual(summarize([]), empty)
        incomplete = [rec("a", "c1", "2026-01-01", "f1"), rec("a", "c1", "2026-01-09", "f2")]
        self.assertEqual(summarize(incomplete), empty)
        untested = [rec("a", "c1", "2026-01-01", "f1"), rec("a", "c1", "2026-01-11", "f2")]
        self.assertEqual(
            summarize(untested),
            {"eligible": 1, "tested": 0, "passed": 0, "coverage": 0.0, "accuracy": None},
        )

    def test_window_seen_forms_hints_and_earliest(self) -> None:
        rows = [
            # a/c1: day 6 marks f2 seen; day 7 f3 hinted; day 8 f4 fails; day 9 f5 ignored.
            rec("a", "c1", "2026-01-01", "f1", False, True),
            rec("a", "c1", "2026-01-07", "f2", True, False),
            rec("a", "c1", "2026-01-08", "f1", True, False),
            rec("a", "c1", "2026-01-08", "f2", True, False),
            rec("a", "c1", "2026-01-08", "f3", True, True),
            rec("a", "c1", "2026-01-09", "f3", True, False),
            rec("a", "c1", "2026-01-09", "f4", False, False),
            rec("a", "c1", "2026-01-10", "f5", True, False),
            # a/c2: separate concept reuses f1, passes fresh f2 on day 9.
            rec("a", "c2", "2026-01-01", "f1"), rec("a", "c2", "2026-01-10", "f2"),
            # b/c1: only 8 days to max date Jan 10 -> ineligible despite day-7 pass.
            rec("b", "c1", "2026-01-02", "f1"), rec("b", "c1", "2026-01-09", "f2"),
            # c/c1: eligible, only retested seen baseline form -> untested.
            rec("c", "c1", "2026-01-01", "f1"), rec("c", "c1", "2026-01-08", "f1"),
        ]
        expected = {"eligible": 3, "tested": 2, "passed": 1, "coverage": 2 / 3, "accuracy": 0.5}
        self.assertEqual(summarize(rows), expected)
        self.assertEqual(summarize(reversed(rows)), expected)

    def test_cutoff_option_and_filtering(self) -> None:
        rows = [
            rec("a", "c1", "2026-01-01", "f1"),
            rec("a", "c1", "2026-01-08", "f2"),
            rec("b", "c1", "2026-01-12", "f1"),
        ]
        full = {"eligible": 1, "tested": 1, "passed": 1, "coverage": 1.0, "accuracy": 1.0}
        self.assertEqual(summarize(rows, cutoff="2026-01-09")["eligible"], 0)
        self.assertEqual(summarize(rows, cutoff=date(2026, 1, 10)), full)
        self.assertEqual(summarize(rows[:2])["eligible"], 0)
        self.assertEqual(summarize(rows[:2], cutoff="2026-01-10"), full)

    def test_same_day_determinism_and_validation(self) -> None:
        same_day = [
            rec("a", "c1", "2026-01-01", "f1"),
            rec("a", "c1", "2026-01-08", "f2", True, False),
            rec("a", "c1", "2026-01-08", "f2", True, True),
            rec("a", "c1", "2026-01-10", "f3", True, False),
            rec("a", "c1", "2026-01-10", "f3", False, False),
        ]
        expected = {"eligible": 1, "tested": 1, "passed": 0, "coverage": 1.0, "accuracy": 0.0}
        self.assertEqual(summarize(same_day), expected)
        self.assertEqual(summarize(reversed(same_day)), expected)
        with self.assertRaises(ValueError):
            summarize([rec("a", "c1", "2026-99-01", "f1")])
        with self.assertRaises(TypeError):
            summarize([rec("a", "c1", "2026-01-01", "f1", correct=1)])  # type: ignore[arg-type]


def test_day_level_metric_never_selects_the_best_form_by_name():
    rows = [
        rec("a", "c", "2026-02-01", "baseline"),
        rec("a", "c", "2026-02-08", "a", True),
        rec("a", "c", "2026-02-08", "b", False),
        rec("a", "c", "2026-02-09", "retry", True),
    ]
    assert summarize(rows, cutoff="2026-02-10")["passed"] == 0
    assert summarize(reversed(rows), cutoff="2026-02-10")["passed"] == 0


def test_reject_empty_or_malformed_identifiers():
    import pytest

    for value in ("", "  ", None, True, 42):
        with pytest.raises((ValueError, TypeError)):
            summarize([rec(value, "c", "2026-01-01", "form")])
    with pytest.raises(ValueError):
        summarize([rec("a", "c", "20260101", "f")])


def test_cli_only_prints_aggregates(tmp_path, capsys):
    import json
    from scripts.evaluate_retention import main

    private = tmp_path / "input.json"
    private.write_text(json.dumps([
        rec("secret", "private", "2026-01-01", "f1"),
        rec("secret", "private", "2026-01-08", "f2"),
    ]))
    main([str(private), "--cutoff", "2026-01-10"])
    captured = capsys.readouterr()
    assert "secret" not in captured.out and "private" not in captured.out
    assert json.loads(captured.out) == dict(eligible=1, tested=1, passed=1, coverage=1, accuracy=1)
