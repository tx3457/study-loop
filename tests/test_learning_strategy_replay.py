"""Stage I tests: explainable read-only teaching strategy replay and next-step plan."""

from __future__ import annotations

import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from langgraph.store.memory import InMemoryStore

import services.learner_preferences as lp
import services.learning_strategy as ls
import services.memory as memory
import services.memory_persist as memory_persist
import services.srs as srs
from models.grader import GradingReport, QuestionGrade


class TestLearningStrategyReplayI(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.snap_path = str(Path(self.temp_dir.name) / "memory_snapshot.json")
        self.orig_store = memory.store
        memory.store = InMemoryStore()
        self.addCleanup(setattr, memory, "store", self.orig_store)
        self.snap_patch = patch.object(memory_persist, "snapshot_path", return_value=self.snap_path)
        self.snap_patch.start()
        self.addCleanup(self.snap_patch.stop)

    def test_synthetic_trajectory_enforces_no_future_leakage_same_point_matching_dedup_and_unknown_unretested(self):
        decisions = [
            # D1: at T=10, eligible=["动态规划"], actual="动态规划" (HIT!), has future same-point PASS at T=20
            {
                "decision_id": "dec-1",
                "timestamp": "2026-12-01T10:00:00Z",
                "strategy": "due_review",
                "trigger_reason": "SRS 到期复习",
                "document_id": "algo.pdf",
                "concept": "动态规划",
                "eligible_targets": ["动态规划", "贪心算法"],
                "actual_question_concept": "动态规划",
                "question_type": "choice",
                "difficulty": "medium",
            },
            # Exact duplicate dec-1 MUST NOT be double counted!
            {
                "decision_id": "dec-1",
                "timestamp": "2026-12-01T10:00:00Z",
                "strategy": "due_review",
                "trigger_reason": "SRS 到期复习",
                "document_id": "algo.pdf",
                "concept": "动态规划",
                "eligible_targets": ["动态规划", "贪心算法"],
                "actual_question_concept": "动态规划",
                "question_type": "choice",
                "difficulty": "medium",
            },
            # D2: at T=15, eligible=["递归基"], actual="无关概念" (MISS!), NO subsequent same-point observation -> UNKNOWN (not failure!)
            {
                "decision_id": "dec-2",
                "timestamp": "2026-12-01T15:00:00Z",
                "strategy": "remediate_error",
                "trigger_reason": "未解决错题补强",
                "document_id": "algo.pdf",
                "concept": "递归基",
                "eligible_targets": ["递归基"],
                "actual_question_concept": "哈希表",
                "question_type": "short_answer",
                "difficulty": "hard",
            },
        ]
        observations = [
            # Prior observation BEFORE dec-1 (T=05) -> visible in dec-1 prior_state
            {
                "observation_id": "obs-prior",
                "timestamp": "2026-12-01T05:00:00Z",
                "document_id": "algo.pdf",
                "concept": "动态规划",
                "question_type": "choice",
                "difficulty": "medium",
                "passed": False,
                "score": 0.0,
            },
            # Future observation AFTER dec-1 (T=20) -> MUST NOT appear in dec-1 prior_state, ONLY in next_outcome!
            {
                "observation_id": "obs-after",
                "timestamp": "2026-12-01T20:00:00Z",
                "document_id": "algo.pdf",
                "concept": "动态规划",
                "question_type": "choice",
                "difficulty": "medium",
                "passed": True,
                "score": 1.0,
            },
            # Duplicate obs-after MUST NOT inflate prior counts
            {
                "observation_id": "obs-after",
                "timestamp": "2026-12-01T20:00:00Z",
                "document_id": "algo.pdf",
                "concept": "动态规划",
                "question_type": "choice",
                "difficulty": "medium",
                "passed": True,
                "score": 1.0,
            },
            # Different document same concept at T=25 -> MUST NOT match dec-2!
            {
                "observation_id": "obs-other-doc",
                "timestamp": "2026-12-01T25:00:00Z",
                "document_id": "other.pdf",
                "concept": "递归基",
                "question_type": "short_answer",
                "difficulty": "hard",
                "passed": False,
                "score": 0.0,
            },
        ]

        replay = ls.replay_learning_strategy(decisions, observations)
        self.assertTrue(replay["observe_only"])
        self.assertEqual(replay["rule_version"], ls.STRATEGY_RULE_VERSION)
        self.assertIn("因果", replay["causal_claim_disclaimer"])
        # Deduplicated to 2 unique decisions
        self.assertEqual(len(replay["items"]), 2)

        d1 = replay["items"][0]
        self.assertEqual(d1["decision_id"], "dec-1")
        # Only T=05 observation visible before T=10 (ZERO future leakage of T=20!)
        self.assertEqual(d1["prior_state"]["prior_observations"], 1)
        self.assertEqual(d1["prior_state"]["last_observation_id"], "obs-prior")
        self.assertEqual(d1["outcome_status"], "passed")
        self.assertEqual(d1["next_outcome"]["observation_id"], "obs-after")
        self.assertTrue(d1["hit_eligible_target"])

        d2 = replay["items"][1]
        self.assertEqual(d2["decision_id"], "dec-2")
        # No subsequent same-doc/same-concept observation -> unknown (NEVER counted as failed!)
        self.assertEqual(d2["outcome_status"], "unknown")
        self.assertIsNone(d2["next_outcome"])
        self.assertFalse(d2["hit_eligible_target"])

        # Overall metrics with denominators
        hit = replay["metrics"]["recommendation_hit_rate"]
        cov = replay["metrics"]["followup_retest_coverage"]
        self.assertEqual((hit["numerator"], hit["denominator"], hit["rate"]), (1, 2, 0.5))
        self.assertEqual((cov["numerator"], cov["denominator"], cov["rate"]), (1, 2, 0.5))

        # Stratified by question_type and difficulty; empty stratum explicitly unknown (None)
        by_type = replay["metrics"]["by_question_type"]
        self.assertEqual(by_type["choice"]["recommendation_hit_rate"]["rate"], 1.0)
        self.assertEqual(by_type["short_answer"]["followup_retest_coverage"]["rate"], 0.0)
        self.assertEqual(by_type["true_false"]["recommendation_hit_rate"]["denominator"], 0)
        self.assertIsNone(by_type["true_false"]["recommendation_hit_rate"]["rate"])
        self.assertEqual(by_type["true_false"]["recommendation_hit_rate"]["status"], "unknown")

        by_diff = replay["metrics"]["by_difficulty"]
        self.assertEqual(by_diff["medium"]["recommendation_hit_rate"]["rate"], 1.0)
        self.assertEqual(by_diff["hard"]["recommendation_hit_rate"]["rate"], 0.0)
        self.assertIsNone(by_diff["easy"]["recommendation_hit_rate"]["rate"])

    def test_empty_trajectory_reports_unknown_rates_with_zero_denominators(self):
        replay = ls.replay_learning_strategy([], [])
        self.assertEqual(replay["metrics"]["recommendation_hit_rate"]["denominator"], 0)
        self.assertIsNone(replay["metrics"]["recommendation_hit_rate"]["rate"])
        self.assertEqual(replay["metrics"]["recommendation_hit_rate"]["status"], "unknown")
        self.assertEqual(replay["metrics"]["followup_retest_coverage"]["denominator"], 0)
        self.assertIsNone(replay["metrics"]["followup_retest_coverage"]["rate"])

    async def test_next_step_plan_prioritizes_due_errors_goals_caps_at_3_honors_skip_and_stage_f_controls(self):
        uid = "u_plan"
        # Seed 2 unresolved errors + 1 due review + 1 explicit learning_goal (4 candidates -> capped at 3!)
        report = GradingReport(
            session_id="sess_plan_1",
            total=2,
            correct=0,
            score=0.0,
            summary="需复习",
            grades=[
                QuestionGrade(
                    index=0,
                    question="Q1",
                    user_answer="X",
                    correct_answer="A",
                    is_correct=False,
                    score=0.0,
                    explanation="e1",
                    knowledge_gap="图遍历BFS",
                ),
                QuestionGrade(
                    index=1,
                    question="Q2",
                    user_answer="Y",
                    correct_answer="B",
                    is_correct=False,
                    score=0.0,
                    explanation="e2",
                    knowledge_gap="最小生成树",
                ),
            ],
        )
        await memory.commit_learning_memory(uid, report, "algo.pdf")
        await srs.update_after_session(
            uid,
            "algo.pdf",
            reviewed_points=[],
            wrong_gaps=["动态规划状态转移", "二分查找边界"],
            today=date.today() - timedelta(days=2),
        )
        await lp.update_declared_preferences(
            uid,
            scope="document",
            document_id="algo.pdf",
            expected_revision=0,
            set_preferences={"learning_goal": "完成图论章节复习"},
        )

        plan = await ls.build_next_step_plan(uid, document_id="algo.pdf")
        self.assertTrue(plan["observe_only"])
        self.assertLessEqual(len(plan["items"]), 3)
        # Priority 1: due reviews come FIRST
        self.assertEqual(plan["items"][0]["kind"], "due_review")
        self.assertEqual(plan["items"][1]["kind"], "due_review")
        for item in plan["items"]:
            self.assertTrue(item["evidence_summary"])
            self.assertTrue(item["cancel_condition"])
            self.assertTrue(item["expires_at"])
            self.assertEqual(item["status"], "ready")

        # Skip item 0 -> MUST NOT resurrect on rebuild!
        skipped_id = plan["items"][0]["item_id"]
        skipped_target = plan["items"][0]["target"]
        await ls.skip_plan_item(uid, item_id=skipped_id, document_id="algo.pdf")
        plan_after_skip = await ls.build_next_step_plan(uid, document_id="algo.pdf")
        self.assertNotIn(skipped_target, [i["target"] for i in plan_after_skip["items"]])
        # Now unresolved error & goal can surface within the 3-item cap
        self.assertLessEqual(len(plan_after_skip["items"]), 3)

        # Ignore a weak point in Stage F -> excluded from next-step plan!
        await lp.update_memory_controls(
            uid,
            expected_revision=0,
            ignore_weak_points=[{"document_id": "algo.pdf", "point": "图遍历BFS"}],
        )
        plan_after_ignore = await ls.build_next_step_plan(uid, document_id="algo.pdf")
        self.assertNotIn("图遍历BFS", [i["target"] for i in plan_after_ignore["items"]])

        # Pause document personalization in Stage F -> plan yields 0 personalized items!
        await lp.update_memory_controls(uid, expected_revision=1, pause_document_id="algo.pdf")
        plan_paused = await ls.build_next_step_plan(uid, document_id="algo.pdf")
        self.assertTrue(plan_paused["personalization_paused"])
        self.assertEqual(plan_paused["items"], [])


if __name__ == "__main__":
    unittest.main()
