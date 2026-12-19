from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from langgraph.store.memory import InMemoryStore

import scripts.evaluate_learner_memory as evaluator
import services.memory as memory
import services.memory_context as mc
import services.session as session_svc


class TestEvaluateLearnerMemory(unittest.TestCase):
    def test_four_modes_determinism_and_core_contracts(self) -> None:
        r1 = evaluator.run_evaluation()
        r2 = evaluator.run_evaluation()

        self.assertIn("context visibility", r1["scope_notice"].lower())
        self.assertTrue(r1["contracts"]["passed"], r1["contracts"]["failures"])
        self.assertEqual(set(r1["modes"].keys()), {"none", "history", "basic", "full"})
        self.assertEqual(r1["modes"], r2["modes"])
        self.assertEqual(r1["contracts"], r2["contracts"])

        for mode in ("none", "history", "basic", "full"):
            summary = r1["modes"][mode]
            self.assertIn("total_context_tokens", summary)
            self.assertIn(mode, r1["stage_timings_ms"]["modes_ms"])
            for metric in summary["metrics"].values():
                self.assertIn("numerator", metric)
                self.assertIn("denominator", metric)
                self.assertIn("rate", metric)

        none_m = r1["modes"]["none"]["metrics"]
        hist_m = r1["modes"]["history"]["metrics"]
        basic_m = r1["modes"]["basic"]["metrics"]
        full_m = r1["modes"]["full"]["metrics"]

        self.assertEqual(r1["modes"]["none"]["total_context_tokens"], 0)
        self.assertEqual(none_m["recall"]["rate"], 0.0)
        self.assertGreater(hist_m["cross_doc_contamination"]["rate"], 0.0)
        self.assertGreater(hist_m["stale_info_usage"]["rate"], 0.0)
        self.assertLess(basic_m["correction_success"]["rate"], full_m["correction_success"]["rate"])
        self.assertLess(
            basic_m["preference_adherence"]["rate"], full_m["preference_adherence"]["rate"]
        )
        self.assertEqual(full_m["recall"]["rate"], 1.0)
        self.assertEqual(full_m["preference_adherence"]["rate"], 1.0)
        self.assertEqual(full_m["cross_doc_contamination"]["rate"], 0.0)
        self.assertEqual(full_m["weak_point_target_coverage"]["rate"], 1.0)
        self.assertEqual(full_m["stale_info_usage"]["rate"], 0.0)
        self.assertEqual(full_m["correction_success"]["rate"], 1.0)

    def test_embedded_call_does_not_overwrite_active_store(self) -> None:
        sentinel_store = InMemoryStore()
        sentinel_store.put(("users", "live_user", "sentinel"), "k", {"alive": True})
        orig_store = memory.store
        memory.store = sentinel_store
        try:
            evaluator.run_evaluation()
            self.assertIs(memory.store, sentinel_store)
            item = memory.store.get(("users", "live_user", "sentinel"), "k")
            self.assertIsNotNone(item)
            self.assertEqual(item.value, {"alive": True})
        finally:
            memory.store = orig_store

    def test_empty_sample_metrics_are_null(self) -> None:
        minimal_case = {
            "id": "no_sample_case",
            "user_id": "eval_u_empty",
            "document_id": "doc_empty.pdf",
            "dialogue_history": [],
            "sessions": [],
            "expectations": {
                "must_recall": [],
                "forbidden_cross_doc": [],
                "expected_weak_targets": [],
                "expected_preferences": {},
                "stale_tokens": [],
                "correction_checks": [],
            },
        }
        report = evaluator.run_evaluation(cases=[minimal_case])
        for metric in report["modes"]["full"]["metrics"].values():
            self.assertEqual(metric, {"numerator": 0, "denominator": 0, "rate": None})

    def test_failure_counterexample_fails_contract_and_returns_nonzero(self) -> None:
        leaked_card = AsyncMock(return_value="【学习者画像】\n- 泄露：栈的出入顺序 short_answer")
        broken_opts = AsyncMock(
            return_value={
                "difficulty": "easy",
                "question_type": "short_answer",
                "difficulty_score": 0.2,
                "weak_points": ["栈的出入顺序"],
                "prompt_safe_hints": {},
            }
        )
        with (
            patch.object(mc, "build_profile_card", leaked_card),
            patch.object(session_svc, "resolve_quiz_generation_options", broken_opts),
            tempfile.TemporaryDirectory() as tmp_dir,
        ):
            out_path = Path(tmp_dir) / "failed.json"
            exit_code = evaluator.main(["--output", str(out_path)])
            self.assertNotEqual(exit_code, 0)
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertFalse(payload["contracts"]["passed"])
            self.assertGreater(len(payload["contracts"]["failures"]), 0)
            full_m = payload["modes"]["full"]["metrics"]
            self.assertGreater(full_m["cross_doc_contamination"]["rate"], 0.0)
            self.assertGreater(full_m["stale_info_usage"]["rate"], 0.0)
            self.assertLess(full_m["preference_adherence"]["rate"], 1.0)

    def test_cli_output_writes_valid_json_and_zero_exit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "report.json"
            exit_code = evaluator.main(["--output", str(out_path)])
            self.assertEqual(exit_code, 0)
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(payload["contracts"]["passed"])
            self.assertEqual(len(payload["cases"]), 3)


def test_no_evidence_cannot_pass_the_suite():
    assert not evaluator.run_evaluation(cases=[])["contracts"]["passed"]
    assert not evaluator.run_evaluation(
        cases=[
            {
                "id": "missing",
                "user_id": "synthetic",
                "document_id": "doc",
            }
        ]
    )["contracts"]["passed"]


def test_contract_checks_exact_counts_before_rounding():
    measures = {name: evaluator._ratio(0, 0) for name in evaluator.METRIC_NAMES}
    measures["recall"] = evaluator._ratio(99999, 100000)
    assert measures["recall"]["rate"] == 1.0
    assert not evaluator._check_full_contracts(measures)["passed"]
