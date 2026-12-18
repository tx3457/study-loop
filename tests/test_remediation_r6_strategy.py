"""R6 Problem 9 (Part I) regression tests: real strategy replay & next-step plan wiring."""

from __future__ import annotations

import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.store.memory import InMemoryStore

import agents.adapt_agent as adapt_agent
import routers.adaptive as adaptive_router
import routers.user as user_router
import services.learner_preferences as lp
import services.learning_strategy as ls
import services.memory as memory
import services.memory_persist as memory_persist
import services.srs as srs
import services.wrong_questions as wq
from models.adaptive import AdaptiveTurn, NextStepDecision
from models.adaptive_session import (
    AdaptivePendingSubmit,
    AdaptiveSessionAggregate,
    AdaptiveTurnArtifact,
)
from models.grader import GradingReport, QuestionGrade
from models.quiz import Question
from models.session import QuestionView, QuizSession


def _make_question(text: str = "求复合函数导数", answer: str = "A") -> Question:
    return Question(
        question=text,
        options=["A. 链式法则", "B. 洛必达法则"],
        answer=answer,
        explanation="使用链式法则逐层求导",
        source="chunk-1",
        type="choice",
    )


def _make_report(
    session_id: str,
    *,
    is_correct: bool,
    gap: str | None = None,
    question: str = "求复合函数导数",
) -> GradingReport:
    return GradingReport(
        session_id=session_id,
        total=1,
        correct=1 if is_correct else 0,
        score=1.0 if is_correct else 0.0,
        grades=[
            QuestionGrade(
                index=0,
                question=question,
                user_answer="A" if is_correct else "B",
                correct_answer="A",
                is_correct=is_correct,
                ai_feedback=None if is_correct else "注意内层求导",
                knowledge_gap=None if is_correct else gap,
            )
        ],
    )


class TestRemediationR6Strategy(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.snap_path = str(Path(self.temp_dir.name) / "memory_snapshot.json")
        self.orig_store = memory.store
        memory.store = InMemoryStore()
        self.addCleanup(setattr, memory, "store", self.orig_store)
        self.snap_patch = patch.object(
            memory_persist, "snapshot_path", return_value=self.snap_path
        )
        self.snap_patch.start()
        self.addCleanup(self.snap_patch.stop)

    async def test_real_decision_and_retest_flow_produces_sourced_replay_without_fabrication(
        self,
    ) -> None:
        uid = "r6_user_1"
        doc = "calc.pdf"

        # 1. Real wrong answer at T1
        with patch.object(memory, "_now_iso", return_value="2026-12-10T10:00:00"):
            await memory.commit_learning_memory(
                uid,
                _make_report("sess_wrong_1", is_correct=False, gap="链式法则"),
                doc,
                questions=[_make_question()],
            )

        # 2. Real adapt_reader decision at T2 (strictly after T1) + adapt_writer audit noise
        with patch.object(memory, "_now_iso", return_value="2026-12-10T11:00:00"):
            await adapt_agent._read_profile(
                {
                    "user_id": uid,
                    "document_id": doc,
                    "difficulty": "medium",
                    "type": "choice",
                }
            )
            await memory.append_decision(
                uid,
                {
                    "decision_id": "adapt_writer:sess_wrong_1",
                    "agent": "adapt_writer",
                    "document_id": doc,
                    "session_id": "sess_wrong_1",
                    "rationale": "audit write",
                },
            )

        # Before any follow-up retest: outcome is unknown, hit_eligible_target is never fabricated
        replay_before = await ls.replay_user_learning_strategy(uid, document_id=doc)
        self.assertTrue(replay_before["observe_only"])
        self.assertFalse(replay_before["personalization_paused"])
        self.assertEqual(len(replay_before["items"]), 1)

        item_before = replay_before["items"][0]
        self.assertEqual(item_before["concept"], "链式法则")
        self.assertEqual(item_before["outcome_status"], "unknown")
        self.assertIsNone(item_before["next_outcome"])
        self.assertIsNone(item_before["hit_eligible_target"])
        self.assertEqual(item_before["prior_state"]["prior_observations"], 1)
        self.assertEqual(item_before["prior_state"]["prior_fails"], 1)
        self.assertEqual(
            replay_before["metrics"]["recommendation_hit_rate"]["status"], "unknown"
        )
        self.assertIsNone(replay_before["metrics"]["recommendation_hit_rate"]["rate"])
        self.assertEqual(
            replay_before["metrics"]["recommendation_hit_rate"]["denominator"], 0
        )
        self.assertEqual(
            replay_before["metrics"]["followup_retest_coverage"]["numerator"], 0
        )
        self.assertEqual(
            replay_before["metrics"]["followup_retest_coverage"]["denominator"], 1
        )

        # 3. Real wrong-question repractice passing at T3 (strictly after T2)
        with patch.object(memory, "_now_iso", return_value="2026-12-11T10:00:00"):
            repractice_quiz = await wq.prepare_repractice_session(doc, uid)
            provenance = wq.build_repractice_provenance(repractice_quiz)
            await memory.commit_learning_memory(
                uid,
                _make_report(repractice_quiz.session_id, is_correct=True),
                doc,
                questions=repractice_quiz.questions,
                session_origin="wrong_question",
                question_provenance=provenance,
            )

        replay_after = await ls.replay_user_learning_strategy(uid, document_id=doc)
        self.assertEqual(len(replay_after["items"]), 1)
        item_after = replay_after["items"][0]
        # Prior state still sees ONLY T1 (no future leakage of T3)
        self.assertEqual(item_after["prior_state"]["prior_observations"], 1)
        self.assertEqual(item_after["outcome_status"], "passed")
        self.assertIsNotNone(item_after["next_outcome"])
        self.assertTrue(item_after["next_outcome"]["passed"])
        # Target hit still not fabricated
        self.assertIsNone(item_after["hit_eligible_target"])
        self.assertEqual(
            replay_after["metrics"]["followup_retest_coverage"]["numerator"], 1
        )
        self.assertEqual(
            replay_after["metrics"]["followup_retest_coverage"]["denominator"], 1
        )
        self.assertEqual(
            replay_after["metrics"]["followup_retest_coverage"]["rate"], 1.0
        )
        self.assertEqual(
            replay_after["metrics"]["recommendation_hit_rate"]["status"], "unknown"
        )

    async def test_unmapped_decisions_remain_unknown_and_adaptive_loop_records_context(
        self,
    ) -> None:
        uid = "r6_user_2"
        doc = "linear.pdf"

        # Cold-start decision with no weak points -> concept cannot be reliably mapped
        with patch.object(memory, "_now_iso", return_value="2026-12-10T09:00:00"):
            await adapt_agent._read_profile(
                {
                    "user_id": uid,
                    "document_id": doc,
                    "difficulty": "medium",
                    "type": "choice",
                }
            )

        replay = await ls.replay_user_learning_strategy(uid, document_id=doc)
        self.assertEqual(len(replay["items"]), 1)
        item = replay["items"][0]
        self.assertEqual(item["concept"], "")
        self.assertEqual(item["outcome_status"], "unknown")
        self.assertIsNone(item["next_outcome"])
        self.assertIsNone(item["hit_eligible_target"])
        self.assertEqual(replay["metrics"]["followup_retest_coverage"]["denominator"], 0)
        self.assertEqual(
            replay["metrics"]["followup_retest_coverage"]["status"], "unknown"
        )
        self.assertEqual(replay["input_provenance"]["unmapped_decisions"], 1)

        # Adaptive loop _write_checkpointed_memory records structured metadata
        # and does NOT leak its own session's observation as next_outcome.
        uid_adapt = "r6_user_adaptive"
        decision = NextStepDecision(
            action="remediate",
            topic="积分技巧",
            difficulty="easy",
            difficulty_score=0.25,
            question_type="choice",
            count=1,
            target_weak_points=["分部积分"],
            reason="针对薄弱点分部积分进行巩固",
        )
        q = _make_question(text="使用分部积分求导")
        quiz = QuizSession(
            session_id="adaptive:adapt_1:turn:1",
            document_id=doc,
            user_id=uid_adapt,
            questions=[q],
            user_answers=["B"],
            status="completed",
        )
        artifact = AdaptiveTurnArtifact(
            adaptive_session_id="adapt_1",
            turn=1,
            done=False,
            turn_type="quiz",
            questions=[QuestionView(index=0, question=q.question, options=q.options, type=q.type)],
            decision=decision,
            mastery=0.3,
            trajectory=[
                AdaptiveTurn(
                    turn=1,
                    action="remediate",
                    topic="积分技巧",
                    difficulty_score=0.25,
                    reason=decision.reason,
                )
            ],
        )
        aggregate = AdaptiveSessionAggregate(
            adaptive_session_id="adapt_1",
            user_id=uid_adapt,
            document_id=doc,
            goal="复习积分",
            current_quiz=quiz,
            current_artifact=artifact,
            pending=AdaptivePendingSubmit(
                request_hash="1" * 64,
                turn=1,
                revision=1,
                answers=["B"],
            ),
        )
        fake_record = SimpleNamespace(aggregate=aggregate, revision=1)
        report = _make_report(
            "adaptive:adapt_1:turn:1", is_correct=False, gap="分部积分", question=q.question
        )

        with (
            patch.object(memory, "_now_iso", return_value="2026-12-10T12:00:00"),
            patch.object(
                adaptive_router,
                "_checkpoint",
                AsyncMock(side_effect=lambda rec, _tok, _agg: rec),
            ),
        ):
            await adaptive_router._write_checkpointed_memory(
                aggregate, fake_record, "tok", report
            )

        decisions = await memory.list_bank_events(uid_adapt, "decision_log", limit=10)
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0]["document_id"], doc)
        self.assertEqual(decisions[0]["strategy"], "remediate_error")
        self.assertEqual(decisions[0]["concept"], "分部积分")
        self.assertNotIn("actual_question_concept", decisions[0])

        adapt_replay = await ls.replay_user_learning_strategy(
            uid_adapt, document_id=doc
        )
        self.assertEqual(len(adapt_replay["items"]), 1)
        self.assertEqual(adapt_replay["items"][0]["concept"], "分部积分")
        # Same-session observation MUST NOT leak into next_outcome
        self.assertEqual(adapt_replay["items"][0]["outcome_status"], "unknown")
        self.assertIsNone(adapt_replay["items"][0]["next_outcome"])

    async def test_user_router_next_plan_skip_replay_and_controls_priority(self) -> None:
        uid = "default_user"
        doc = "algo.pdf"

        # Seed 2 unresolved errors + 2 due reviews + 1 explicit goal (5 candidates -> capped at 3)
        with patch.object(memory, "_now_iso", return_value="2026-12-10T10:00:00"):
            report = GradingReport(
                session_id="sess_plan_r6",
                total=2,
                correct=0,
                score=0.0,
                grades=[
                    QuestionGrade(
                        index=0,
                        question="Q1",
                        user_answer="X",
                        correct_answer="A",
                        is_correct=False,
                        ai_feedback="e1",
                        knowledge_gap="图遍历BFS",
                    ),
                    QuestionGrade(
                        index=1,
                        question="Q2",
                        user_answer="Y",
                        correct_answer="B",
                        is_correct=False,
                        ai_feedback="e2",
                        knowledge_gap="最小生成树",
                    ),
                ],
            )
            await memory.commit_learning_memory(uid, report, doc)

        await srs.update_after_session(
            uid,
            doc,
            reviewed_points=[],
            wrong_gaps=["动态规划状态转移", "二分查找边界"],
            today=date.today() - timedelta(days=2),
        )
        await lp.update_declared_preferences(
            uid,
            scope="document",
            document_id=doc,
            expected_revision=0,
            set_preferences={"learning_goal": "完成图论复习"},
        )
        with patch.object(memory, "_now_iso", return_value="2026-12-10T11:00:00"):
            await memory.append_decision(
                uid,
                {
                    "decision_id": "dec_r6_1",
                    "agent": "adapt_reader",
                    "document_id": doc,
                    "strategy": "remediate_error",
                    "concept": "图遍历BFS",
                    "difficulty": "medium",
                    "question_type": "choice",
                    "rationale": "强化图遍历",
                },
            )

        app = FastAPI()
        app.include_router(user_router.router)

        async def _fake_ensure_doc(document_id: str, owner_id: str) -> None:
            if document_id != doc or owner_id != uid:
                raise PermissionError("forbidden")

        with (
            patch.object(user_router, "ensure_document_available", side_effect=_fake_ensure_doc),
            TestClient(app, raise_server_exceptions=False) as client,
        ):
            # Ownership checks
            r_other_user = client.get("/user/other_user/memory/strategy-replay")
            self.assertEqual(r_other_user.status_code, 404)
            r_other_doc = client.get(
                f"/user/{uid}/memory/strategy-replay",
                params={"document_id": "secret.pdf"},
            )
            self.assertEqual(r_other_doc.status_code, 403)

            # Next-step plan capped at 3, prioritized (due_review first)
            r_plan = client.get(
                f"/user/{uid}/memory/next-plan", params={"document_id": doc}
            )
            self.assertEqual(r_plan.status_code, 200)
            plan = r_plan.json()
            self.assertTrue(plan["observe_only"])
            self.assertFalse(plan["personalization_paused"])
            self.assertEqual(len(plan["items"]), 3)
            self.assertEqual(plan["items"][0]["kind"], "due_review")

            # Skip item 0 -> does not resurrect
            skipped = plan["items"][0]
            r_skip = client.post(
                f"/user/{uid}/memory/next-plan/skip",
                json={"item_id": skipped["item_id"], "document_id": doc},
            )
            self.assertEqual(r_skip.status_code, 200)
            plan_after_skip = client.get(
                f"/user/{uid}/memory/next-plan", params={"document_id": doc}
            ).json()
            self.assertNotIn(
                skipped["item_id"], [i["item_id"] for i in plan_after_skip["items"]]
            )

            # Strategy replay endpoint returns real decision
            r_replay = client.get(
                f"/user/{uid}/memory/strategy-replay", params={"document_id": doc}
            )
            self.assertEqual(r_replay.status_code, 200)
            replay_body = r_replay.json()
            self.assertTrue(replay_body["observe_only"])
            self.assertEqual(len(replay_body["items"]), 1)
            self.assertEqual(replay_body["items"][0]["concept"], "图遍历BFS")

            # Stage F ignore takes precedence over both next-plan and strategy-replay
            await lp.update_memory_controls(
                uid,
                expected_revision=0,
                ignore_weak_points=[{"document_id": doc, "point": "图遍历BFS"}],
            )
            plan_after_ignore = client.get(
                f"/user/{uid}/memory/next-plan", params={"document_id": doc}
            ).json()
            self.assertNotIn(
                "图遍历BFS", [i["target"] for i in plan_after_ignore["items"]]
            )
            replay_after_ignore = client.get(
                f"/user/{uid}/memory/strategy-replay", params={"document_id": doc}
            ).json()
            self.assertEqual(replay_after_ignore["items"], [])
            # Raw decision_log is still preserved
            self.assertEqual(
                len(await memory.list_bank_events(uid, "decision_log", limit=10)), 1
            )

            # Stage F pause takes precedence over both doc-scoped and global views
            await lp.update_memory_controls(
                uid, expected_revision=1, pause_document_id=doc
            )
            plan_paused = client.get(
                f"/user/{uid}/memory/next-plan", params={"document_id": doc}
            ).json()
            self.assertTrue(plan_paused["personalization_paused"])
            self.assertEqual(plan_paused["items"], [])

            plan_global = client.get(f"/user/{uid}/memory/next-plan").json()
            self.assertEqual(
                [i for i in plan_global["items"] if i.get("document_id") == doc], []
            )

            replay_paused = client.get(
                f"/user/{uid}/memory/strategy-replay", params={"document_id": doc}
            ).json()
            self.assertTrue(replay_paused["personalization_paused"])
            self.assertEqual(replay_paused["items"], [])

    def test_frontend_strategy_panel_wiring_static_contract(self) -> None:
        root = Path(__file__).resolve().parent.parent
        client_js = (root / "frontend/src/api/client.js").read_text(encoding="utf-8")
        panel_jsx = (
            root / "frontend/src/components/NextStepPlanPanel.jsx"
        ).read_text(encoding="utf-8")
        dashboard_jsx = (root / "frontend/src/pages/Dashboard.jsx").read_text(
            encoding="utf-8"
        )

        self.assertIn("export async function getNextStepPlan", client_js)
        self.assertIn("export async function skipNextStepPlanItem", client_js)
        self.assertIn("export async function getStrategyReplay", client_js)
        self.assertIn("/memory/next-plan", client_js)
        self.assertIn("/memory/next-plan/skip", client_js)
        self.assertIn("/memory/strategy-replay", client_js)

        self.assertIn("getNextStepPlan", panel_jsx)
        self.assertIn("skipNextStepPlanItem", panel_jsx)
        self.assertIn("getStrategyReplay", panel_jsx)
        self.assertIn("personalization_paused", panel_jsx)

        memory_panel = (root / "frontend/src/components/LearningMemoryPanel.jsx").read_text(
            encoding="utf-8"
        )
        self.assertIn("<LearningMemoryPanel", dashboard_jsx)
        self.assertIn("{memoryPanel}", dashboard_jsx)
        self.assertIn("<NextStepPlanPanel", memory_panel)
        self.assertIn("documentId={prefDoc || null}", memory_panel)


if __name__ == "__main__":
    unittest.main()
