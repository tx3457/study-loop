"""Regression tests for R3 remediation: Issues 1 and 7.

Issue 1: Adaptive start, continuation submit, replay, and stale pending decisions
         must respect memory controls (pause, ignore weak point, control read failure)
         without deleting raw history.
Issue 7: Quiz, AdaptAgent, and Agent _generate_quiz must follow consistent priority:
         explicit request > document declared preference > global declared preference > mastery.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from langgraph.store.memory import InMemoryStore

import agents.adapt_agent as adapt_agent
import routers.adaptive as adaptive_router
import services.learner_preferences as lp
import services.memory as memory
import services.memory_persist as memory_persist
import services.session as session_svc
import services.tools as tools
from models.adaptive import AdaptiveTurn, NextStepDecision
from models.adaptive_session import (
    AdaptivePendingSubmit,
    AdaptiveSessionAggregate,
    AdaptiveStartRequest,
    AdaptiveSubmitRequest,
    AdaptiveTurnArtifact,
)
from models.grader import GradingReport, QuestionGrade
from models.quiz import Question, QuizResponse
from models.session import QuestionView, QuizSession, SessionStartRequest
from services.adaptive_sessions import AdaptiveSessionStore


def _make_question(text: str = "什么是链式法则？") -> Question:
    return Question(
        question=text,
        options=["A. 复合函数求导", "B. 常数求导"],
        answer="A",
        explanation="复合函数求导法则",
        source="微积分讲义",
        type="choice",
    )


def _make_quiz_response(q_type: str = "choice") -> QuizResponse:
    q = _make_question()
    q.type = q_type
    return QuizResponse(questions=[q])


def _make_report(
    session_id: str,
    *,
    wrong: bool = True,
    point: str = "链式法则",
) -> GradingReport:
    return GradingReport(
        session_id=session_id,
        total=1,
        correct=0 if wrong else 1,
        score=0.0 if wrong else 1.0,
        summary="批改完成",
        grades=[
            QuestionGrade(
                index=0,
                question="什么是链式法则？",
                user_answer="B" if wrong else "A",
                correct_answer="A",
                is_correct=not wrong,
                ai_feedback="注意复合函数求导" if wrong else "正确",
                knowledge_gap=point if wrong else None,
            )
        ],
    )


class TestRemediationR3Issue1AdaptiveControls(unittest.IsolatedAsyncioTestCase):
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

        self.orig_adaptive_sessions = adaptive_router.adaptive_sessions
        adaptive_router.adaptive_sessions = AdaptiveSessionStore(
            sqlite_path=str(Path(self.temp_dir.name) / "adaptive.sqlite3")
        )
        self.addCleanup(
            setattr,
            adaptive_router,
            "adaptive_sessions",
            self.orig_adaptive_sessions,
        )

    async def _seed_user_history(self, user_id: str = "u_r3", doc_id: str = "A.pdf") -> None:
        await memory.commit_learning_memory(
            user_id,
            _make_report("seed_1", wrong=True, point="链式法则"),
            doc_id,
            questions=[_make_question("什么是链式法则？")],
        )
        await memory.commit_learning_memory(
            user_id,
            _make_report("seed_2", wrong=True, point="分部积分"),
            doc_id,
            questions=[_make_question("什么是分部积分？")],
        )

    async def test_adaptive_start_respects_pause_read_failure_ignore_and_resume(self) -> None:
        u, d = "u_start", "A.pdf"
        await self._seed_user_history(u, d)

        # 1. Pause document personalization
        await lp.update_memory_controls(
            u,
            expected_revision=0,
            pause_document_id=d,
            idempotency_key="r3-pause-1",
        )
        decide_mock = AsyncMock(
            return_value=NextStepDecision(
                action="remediate",
                topic="微积分复习",
                difficulty="medium",
                difficulty_score=0.5,
                count=1,
                target_weak_points=["链式法则"],
                reason="补强",
            )
        )
        gen_mock = AsyncMock(return_value=_make_quiz_response())
        with (
            patch.object(adaptive_router, "decide_next_step", decide_mock),
            patch.object(adaptive_router, "generate_question", gen_mock),
        ):
            agg = await adaptive_router._opening_state(
                AdaptiveStartRequest(user_id=u, document_id=d, goal="复习"),
                "adapt_paused_1",
            )
        self.assertIsNone(decide_mock.await_args.kwargs["mastery"])
        self.assertEqual(decide_mock.await_args.kwargs["weak_points"], [])
        self.assertEqual(gen_mock.await_args.kwargs["weak_points"], [])
        self.assertIsNone(agg.current_artifact.mastery)
        # Raw history remains intact
        self.assertIsNotNone(await memory.get_mastery(u, d))
        self.assertIn("链式法则", await memory.get_weak_points(u, d))

        # 2. Control storage read failure -> fail closed
        decide_mock.reset_mock()
        gen_mock.reset_mock()
        with (
            patch.object(lp, "get_memory_controls", AsyncMock(side_effect=RuntimeError("db down"))),
            patch.object(adaptive_router, "decide_next_step", decide_mock),
            patch.object(adaptive_router, "generate_question", gen_mock),
        ):
            await adaptive_router._opening_state(
                AdaptiveStartRequest(user_id=u, document_id=d, goal="复习"),
                "adapt_fail_1",
            )
        self.assertIsNone(decide_mock.await_args.kwargs["mastery"])
        self.assertEqual(decide_mock.await_args.kwargs["weak_points"], [])
        self.assertEqual(gen_mock.await_args.kwargs["weak_points"], [])

        # 3. Ignore single weak point and resume personalization
        await lp.update_memory_controls(
            u,
            expected_revision=1,
            ignore_weak_points=[{"document_id": d, "point": "链式法则"}],
            resume_document_id=d,
            idempotency_key="r3-resume-ignore-1",
        )
        decide_mock.reset_mock()
        gen_mock.reset_mock()
        decide_mock.return_value = NextStepDecision(
            action="remediate",
            topic="微积分复习",
            difficulty="medium",
            difficulty_score=0.5,
            count=1,
            target_weak_points=["链式法则", "分部积分"],
            reason="补强",
        )
        with (
            patch.object(adaptive_router, "decide_next_step", decide_mock),
            patch.object(adaptive_router, "generate_question", gen_mock),
        ):
            await adaptive_router._opening_state(
                AdaptiveStartRequest(user_id=u, document_id=d, goal="复习"),
                "adapt_ignore_1",
            )
        self.assertIsNotNone(decide_mock.await_args.kwargs["mastery"])
        self.assertNotIn("链式法则", decide_mock.await_args.kwargs["weak_points"])
        self.assertIn("分部积分", decide_mock.await_args.kwargs["weak_points"])
        self.assertNotIn("链式法则", gen_mock.await_args.kwargs["weak_points"])
        self.assertIn("分部积分", gen_mock.await_args.kwargs["weak_points"])
        # Raw history still contains ignored point
        self.assertIn("链式法则", await memory.get_weak_points(u, d))

    async def test_adaptive_submit_respects_pause_ignore_and_read_failure_without_report_or_trajectory_leak(
        self,
    ) -> None:
        u, d = "u_submit", "A.pdf"
        await self._seed_user_history(u, d)

        # Start session BEFORE pausing
        open_decision = NextStepDecision(
            action="remediate",
            topic="微积分",
            difficulty="easy",
            difficulty_score=0.3,
            count=1,
            target_weak_points=["链式法则", "分部积分"],
            reason="开场",
        )
        with (
            patch.object(adaptive_router, "ensure_document_available", AsyncMock()),
            patch.object(adaptive_router, "check_injection", AsyncMock(return_value=(False, ""))),
            patch.object(adaptive_router, "decide_next_step", AsyncMock(return_value=open_decision)),
            patch.object(adaptive_router, "generate_question", AsyncMock(return_value=_make_quiz_response())),
        ):
            started = await adaptive_router.adaptive_start(
                AdaptiveStartRequest(user_id=u, document_id=d, goal="掌握微积分"),
                idempotency_key="start-key-1",
                subject=u,
            )

        # Now pause personalization BEFORE submitting turn 1
        await lp.update_memory_controls(
            u,
            expected_revision=0,
            pause_document_id=d,
            idempotency_key="pause-before-submit",
        )

        next_decision = NextStepDecision(
            action="teach",
            topic="微积分讲解",
            difficulty="medium",
            difficulty_score=0.5,
            count=1,
            target_weak_points=["链式法则"],
            reason="讲解",
        )
        decide_mock = AsyncMock(return_value=next_decision)
        lesson_mock = AsyncMock(return_value="这是一段讲解")
        report_turn1 = _make_report(f"adaptive:{started.adaptive_session_id}:turn:1", wrong=True, point="链式法则")

        async def fake_grade(quiz, checkpoint=None):
            quiz.question_grades = {0: report_turn1.grades[0]}
            quiz.grading_report = report_turn1
            if checkpoint is not None:
                await checkpoint()
            return report_turn1

        with (
            patch.object(adaptive_router, "grade_quiz_session", side_effect=fake_grade),
            patch.object(adaptive_router, "decide_next_step", decide_mock),
            patch.object(adaptive_router, "generate_lesson", lesson_mock),
        ):
            resp = await adaptive_router.adaptive_submit(
                AdaptiveSubmitRequest(
                    adaptive_session_id=started.adaptive_session_id,
                    turn=1,
                    revision=started.revision,
                    answers=["B"],
                ),
                idempotency_key="submit-paused-1",
            )

        # Neither decide_next_step nor generate_lesson may receive restricted sentinel or history
        self.assertIsNone(decide_mock.await_args.kwargs["mastery"])
        self.assertEqual(decide_mock.await_args.kwargs["weak_points"], [])
        self.assertEqual(decide_mock.await_args.kwargs["history"], [])
        self.assertIsNone(decide_mock.await_args.kwargs["last_report"])
        self.assertEqual(lesson_mock.await_args.kwargs["weak_points"], [])
        self.assertIsNone(lesson_mock.await_args.kwargs["last_report"])
        self.assertIsNone(resp.mastery)
        self.assertEqual(resp.turn_type, "teach")

    async def test_adaptive_stale_pending_decision_recomputed_on_pause_ignore_and_read_failure(
        self,
    ) -> None:
        for mode in ("pause", "ignore", "read_failure"):
            with self.subTest(mode=mode):
                u = f"u_pend_{mode}"
                d = "A.pdf"
                await self._seed_user_history(u, d)

                sid = f"adapt_pending_{mode}"
                qid = f"adaptive:{sid}:turn:1"
                q = _make_question()
                report = _make_report(qid, wrong=True, point="链式法则")
                quiz = QuizSession(
                    session_id=qid,
                    document_id=d,
                    user_id=u,
                    questions=[q],
                    user_answers=["B"],
                    status="completed",
                    question_grades={0: report.grades[0]},
                    grading_report=report,
                    profile_written=True,
                    review_schedule_written=True,
                )
                turn1_decision = NextStepDecision(
                    action="continue",
                    topic="微积分",
                    difficulty="medium",
                    difficulty_score=0.5,
                    count=1,
                    target_weak_points=["链式法则"],
                    reason="首轮",
                )
                stale_pending_decision = NextStepDecision(
                    action="remediate",
                    topic="链式法则强化",
                    difficulty="easy",
                    difficulty_score=0.2,
                    count=1,
                    target_weak_points=["链式法则"],
                    reason="旧缓存决策",
                )
                submit_req = AdaptiveSubmitRequest(
                    adaptive_session_id=sid,
                    turn=1,
                    revision=1,
                    answers=["B"],
                )
                idem_key = f"pending-retry-{mode}"
                req_hash = adaptive_router._request_hash(submit_req)
                key_hash = adaptive_router._key_hash(idem_key)

                artifact = AdaptiveTurnArtifact(
                    adaptive_session_id=sid,
                    turn=1,
                    done=False,
                    turn_type="quiz",
                    questions=[QuestionView(index=0, question=q.question, options=q.options, type=q.type)],
                    decision=turn1_decision,
                    mastery=0.2,
                    trajectory=[
                        AdaptiveTurn(
                            turn=1,
                            action="continue",
                            topic="微积分",
                            difficulty_score=0.5,
                            score=0.0,
                            mastery_after=0.2,
                            knowledge_gaps=["链式法则"],
                            reason="首轮",
                        )
                    ],
                )
                aggregate = AdaptiveSessionAggregate(
                    adaptive_session_id=sid,
                    user_id=u,
                    document_id=d,
                    goal="掌握微积分",
                    status="active",
                    current_quiz=quiz,
                    last_report=report,
                    current_artifact=artifact,
                    pending=AdaptivePendingSubmit(
                        key_hash=key_hash,
                        request_hash=req_hash,
                        turn=1,
                        revision=1,
                        answers=["B"],
                        next_decision=stale_pending_decision,
                        mastery=0.2,
                    ),
                )
                await adaptive_router.adaptive_sessions.create(aggregate)

                if mode == "pause":
                    await lp.update_memory_controls(
                        u, expected_revision=0, pause_document_id=d, idempotency_key=f"ctrl-{mode}"
                    )
                elif mode == "ignore":
                    await lp.update_memory_controls(
                        u,
                        expected_revision=0,
                        ignore_weak_points=[{"document_id": d, "point": "链式法则"}],
                        idempotency_key=f"ctrl-{mode}",
                    )

                fresh_decision = NextStepDecision(
                    action="continue",
                    topic="微积分综合",
                    difficulty="medium",
                    difficulty_score=0.5,
                    count=1,
                    target_weak_points=["链式法则", "分部积分"],
                    reason="重新决策",
                )
                decide_mock = AsyncMock(return_value=fresh_decision)
                gen_mock = AsyncMock(return_value=_make_quiz_response())

                patches = [
                    patch.object(adaptive_router, "decide_next_step", decide_mock),
                    patch.object(adaptive_router, "generate_question", gen_mock),
                ]
                if mode == "read_failure":
                    patches.append(
                        patch.object(
                            lp, "get_memory_controls", AsyncMock(side_effect=RuntimeError("boom"))
                        )
                    )

                with patches[0], patches[1]:
                    if mode == "read_failure":
                        with patches[2]:
                            await adaptive_router.adaptive_submit(submit_req, idempotency_key=idem_key)
                    else:
                        await adaptive_router.adaptive_submit(submit_req, idempotency_key=idem_key)

                # Must NOT reuse stale pending decision containing restricted sentinel
                self.assertEqual(decide_mock.await_count, 1)
                self.assertNotIn("链式法则", decide_mock.await_args.kwargs["weak_points"])
                self.assertNotIn("链式法则", gen_mock.await_args.kwargs["weak_points"])
                if mode in ("pause", "read_failure"):
                    self.assertIsNone(decide_mock.await_args.kwargs["mastery"])
                    self.assertEqual(decide_mock.await_args.kwargs["history"], [])
                    self.assertIsNone(decide_mock.await_args.kwargs["last_report"])
                else:
                    # Ignore mode: sentinel scrubbed from history & last_report, active point retained
                    self.assertIn("分部积分", decide_mock.await_args.kwargs["weak_points"])
                    self.assertIn("分部积分", gen_mock.await_args.kwargs["weak_points"])
                    for t in decide_mock.await_args.kwargs["history"]:
                        self.assertNotIn("链式法则", t.knowledge_gaps)
                    lr = decide_mock.await_args.kwargs["last_report"]
                    self.assertIsNotNone(lr)
                    for g in lr.grades:
                        self.assertNotEqual(g.knowledge_gap, "链式法则")


class TestRemediationR3Issue7PreferenceAndDifficultyPriority(unittest.IsolatedAsyncioTestCase):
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

    async def test_quiz_prepare_session_priority_request_gt_declared_gt_mastery(self) -> None:
        u, d = "u_pref_quiz", "A.pdf"
        await lp.update_declared_preferences(
            u,
            scope="global",
            document_id=None,
            expected_revision=0,
            set_preferences={"difficulty": "easy", "question_type": "short_answer"},
        )
        await lp.update_declared_preferences(
            u,
            scope="document",
            document_id=d,
            expected_revision=1,
            set_preferences={"difficulty": "hard", "question_type": "true_false"},
        )
        await memory.update_mastery(u, d, 0.1)

        # 1. Untouched Web defaults (explicit=False): document declared pref wins for BOTH text and numeric score
        gen_mock = AsyncMock(return_value=_make_quiz_response("true_false"))
        with (
            patch.object(session_svc, "_ensure_document_available", AsyncMock()),
            patch.object(session_svc, "generate_question", gen_mock),
        ):
            await session_svc.prepare_session(
                SessionStartRequest(
                    user_id=u,
                    document_id=d,
                    description="test",
                    difficulty="medium",
                    type="choice",
                    difficulty_explicit=False,
                    type_explicit=False,
                )
            )
        self.assertEqual(gen_mock.await_args.args[3], "hard")
        self.assertEqual(gen_mock.await_args.args[4], "true_false")
        self.assertEqual(gen_mock.await_args.kwargs["difficulty_score"], 0.8)

        # 2. Explicitly selected medium/choice (explicit=True): request wins over declared pref and mastery
        gen_mock = AsyncMock(return_value=_make_quiz_response("choice"))
        with (
            patch.object(session_svc, "_ensure_document_available", AsyncMock()),
            patch.object(session_svc, "generate_question", gen_mock),
        ):
            await session_svc.prepare_session(
                SessionStartRequest(
                    user_id=u,
                    document_id=d,
                    description="test",
                    difficulty="medium",
                    type="choice",
                    difficulty_explicit=True,
                    type_explicit=True,
                )
            )
        self.assertEqual(gen_mock.await_args.args[3], "medium")
        self.assertEqual(gen_mock.await_args.args[4], "choice")
        self.assertEqual(gen_mock.await_args.kwargs["difficulty_score"], 0.5)

        # 3. Legacy client passing difficulty/type without explicit flags: preserved as explicit
        gen_mock = AsyncMock(return_value=_make_quiz_response("choice"))
        with (
            patch.object(session_svc, "_ensure_document_available", AsyncMock()),
            patch.object(session_svc, "generate_question", gen_mock),
        ):
            await session_svc.prepare_session(
                SessionStartRequest(
                    user_id=u,
                    document_id=d,
                    description="test",
                    difficulty="medium",
                    type="choice",
                )
            )
        self.assertEqual(gen_mock.await_args.args[3], "medium")
        self.assertEqual(gen_mock.await_args.args[4], "choice")
        self.assertEqual(gen_mock.await_args.kwargs["difficulty_score"], 0.5)

        # 4. No declared preference + untouched defaults -> falls back to mastery (0.1 + 0.15 = 0.25)
        u2 = "u_no_pref"
        await memory.update_mastery(u2, d, 0.1)
        gen_mock = AsyncMock(return_value=_make_quiz_response("choice"))
        with (
            patch.object(session_svc, "_ensure_document_available", AsyncMock()),
            patch.object(session_svc, "generate_question", gen_mock),
        ):
            await session_svc.prepare_session(
                SessionStartRequest(
                    user_id=u2,
                    document_id=d,
                    description="test",
                    difficulty="medium",
                    type="choice",
                    difficulty_explicit=False,
                    type_explicit=False,
                )
            )
        self.assertEqual(gen_mock.await_args.kwargs["difficulty_score"], 0.25)

    async def test_adapt_agent_read_profile_respects_declared_pref_over_mastery(self) -> None:
        u, d = "u_adapt_pref", "A.pdf"
        await lp.update_declared_preferences(
            u,
            scope="document",
            document_id=d,
            expected_revision=0,
            set_preferences={"difficulty": "hard"},
        )
        await memory.update_mastery(u, d, 0.1)

        # Declared preference 'hard' (0.8) must beat mastery 0.1 (0.25)
        res = await adapt_agent._read_profile(
            {"user_id": u, "document_id": d, "difficulty": "medium"}
        )
        self.assertEqual(res["difficulty_score"], 0.8)

        # Explicit request beats declared preference
        res_explicit = await adapt_agent._read_profile(
            {
                "user_id": u,
                "document_id": d,
                "difficulty": "medium",
                "difficulty_explicit": True,
            }
        )
        self.assertEqual(res_explicit["difficulty_score"], 0.5)

        # Without declared preference, mastery drives difficulty_score (0.1 + 0.15 = 0.25)
        u2 = "u_adapt_mastery"
        await memory.update_mastery(u2, d, 0.1)
        res_mastery = await adapt_agent._read_profile(
            {"user_id": u2, "document_id": d, "difficulty": "medium"}
        )
        self.assertEqual(res_mastery["difficulty_score"], 0.25)

    async def test_agent_generate_quiz_tool_uses_declared_preferences_and_explicit_override(self) -> None:
        u, d = "u_tool_pref", "A.pdf"
        await lp.update_declared_preferences(
            u,
            scope="document",
            document_id=d,
            expected_revision=0,
            set_preferences={
                "difficulty": "hard",
                "question_type": "true_false",
                "language": "en",
            },
        )
        await memory.update_mastery(u, d, 0.1)

        # 1. Omitting difficulty & type -> uses declared preference (hard / true_false / 0.8)
        gen_mock = AsyncMock(return_value=_make_quiz_response("true_false"))
        with patch.object(tools, "generate_question", gen_mock):
            await tools._generate_quiz(document_id=d, user_id=u, topic="链式法则", count=1)
        self.assertEqual(gen_mock.await_args.kwargs["difficulty"], "hard")
        self.assertEqual(gen_mock.await_args.kwargs["type"], "true_false")
        self.assertEqual(gen_mock.await_args.kwargs["difficulty_score"], 0.8)
        self.assertEqual(gen_mock.await_args.kwargs.get("preference_hints"), {"language": "en"})

        # 2. Explicitly passing difficulty='medium', type='choice' -> overrides declared preference
        gen_mock = AsyncMock(return_value=_make_quiz_response("choice"))
        with patch.object(tools, "generate_question", gen_mock):
            await tools._generate_quiz(
                document_id=d,
                user_id=u,
                topic="链式法则",
                count=1,
                difficulty="medium",
                type="choice",
            )
        self.assertEqual(gen_mock.await_args.kwargs["difficulty"], "medium")
        self.assertEqual(gen_mock.await_args.kwargs["type"], "choice")
        self.assertEqual(gen_mock.await_args.kwargs["difficulty_score"], 0.5)

        # 3. Omitting difficulty with no declared preference -> mastery drives numeric score (0.25)
        u2 = "u_tool_mastery"
        await memory.update_mastery(u2, d, 0.1)
        gen_mock = AsyncMock(return_value=_make_quiz_response("choice"))
        with patch.object(tools, "generate_question", gen_mock):
            await tools._generate_quiz(document_id=d, user_id=u2, topic="微积分", count=1)
        self.assertEqual(gen_mock.await_args.kwargs["difficulty_score"], 0.25)


if __name__ == "__main__":
    unittest.main()
