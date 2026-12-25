"""
自适应学习闭环测试

两部分:
  1) 大脑(services.adaptive_loop):归一化 / 规则兜底 / 终止判定 / LLM mock / 失败回退
  2) 路由闭环(routers.adaptive):mock 掉出题/批改/画像,验证
     达标终止、转学习路径、多轮推进 三条路径的端到端编排

全程 mock LLM 与 ChromaDB,纯逻辑验证。跑:
  python -m pytest tests/test_adaptive_loop.py -v
"""

import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.adaptive import AdaptiveTurn, NextStepDecision
from models.grader import GradingReport, QuestionGrade
from models.learning_path import LearningPath
from models.quiz import Question, QuizResponse
from models.quiz import QuizConceptTarget
import services.adaptive_loop as brain
import routers.adaptive as rt
import services.memory as memory
import services.memory_persist as memory_persist
import services.srs as srs
from langgraph.store.memory import InMemoryStore
from services.quiz_concepts import verify_quiz_concept_targets
from services.adaptive_sessions import AdaptiveSessionStore
from services.learning_path_store import LearningPathStore


def _report(score: float, gaps: list[str] | None = None) -> GradingReport:
    gaps = gaps or []
    grades = [
        QuestionGrade(
            index=i,
            question=f"q{i}",
            user_answer="a",
            correct_answer="a",
            is_correct=(i >= len(gaps)),
            knowledge_gap=(gaps[i] if i < len(gaps) else None),
        )
        for i in range(2)
    ]
    correct = sum(1 for g in grades if g.is_correct)
    return GradingReport(session_id="s", total=2, correct=correct, score=score, grades=grades)


def _quiz() -> QuizResponse:
    return QuizResponse(
        questions=[
            Question(
                question="Q1",
                options=["A", "B"],
                answer="A",
                explanation="e",
                source="s",
                type="choice",
            ),
            Question(
                question="Q2",
                options=["A", "B"],
                answer="B",
                explanation="e",
                source="s",
                type="choice",
            ),
        ]
    )


def _concept_quiz() -> QuizResponse:
    source = "动态规划通过保存子问题结果，适合解决重叠子问题。"
    quiz = QuizResponse(
        questions=[
            Question(
                question="动态规划适合解决哪类子问题？",
                options=["重叠子问题", "随机子问题"],
                answer="重叠子问题",
                explanation="动态规划保存结果以处理重叠子问题。",
                source=source,
                type="choice",
            )
        ],
        concept_targets=[
            QuizConceptTarget(question_index=0, target_point="动态规划")
        ],
    )
    return verify_quiz_concept_targets(quiz, [source])


def _path(document_id: str = "doc") -> LearningPath:
    return LearningPath.model_validate(
        {
            "document_id": document_id,
            "title": "Sorting path",
            "total_stages": 2,
            "stages": [
                {
                    "stage": 1,
                    "title": "Foundations",
                    "topics": ["merge sort"],
                    "description": "Learn stable sorting.",
                    "estimated_minutes": 20,
                },
                {
                    "stage": 2,
                    "title": "Analysis",
                    "topics": ["complexity"],
                    "description": "Compare time and space complexity.",
                    "estimated_minutes": 25,
                },
            ],
        }
    )


def _fake_client(decision: NextStepDecision | None = None, raises: bool = False):
    """造一个假的 AsyncOpenAI:.beta.chat.completions.parse 返回预设 decision 或抛错。"""

    async def _parse(**kwargs):
        if raises:
            raise RuntimeError("LLM down")
        msg = type("M", (), {"parsed": decision})()
        return type("R", (), {"choices": [type("C", (), {"message": msg})()]})()

    completions = type("Comp", (), {"parse": staticmethod(_parse)})()
    chat = type("Chat", (), {"completions": completions})()
    beta = type("Beta", (), {"chat": chat})()
    return type("Client", (), {"beta": beta})()


# ═══════════════════════════════════════════════════════════════════════════
# 1) 大脑
# ═══════════════════════════════════════════════════════════════════════════
class TestBrain(unittest.IsolatedAsyncioTestCase):
    def test_normalize_clamps_and_defaults(self):
        d = NextStepDecision(
            action="蹦迪",
            difficulty="超难",
            question_type="xxx",
            difficulty_score=9.9,
            count=99,
            topic="  ",
        )
        out = brain._normalize(d, goal="排序算法")
        self.assertEqual(out.action, "continue")  # 非法 action → continue
        self.assertEqual(out.difficulty, "medium")  # 非法 difficulty → medium
        self.assertEqual(out.question_type, "choice")
        self.assertEqual(out.difficulty_score, 1.0)  # clamp 到 [0,1]
        self.assertEqual(out.count, 10)  # clamp 到 [1,10]
        self.assertEqual(out.topic, "排序算法")  # 空 topic → goal

    def test_rule_fallback(self):
        opening = brain._rule_fallback(None, "图论", [])
        self.assertEqual(opening.action, "continue")
        self.assertEqual(opening.difficulty, "medium")

        low = brain._rule_fallback(_report(0.2), "图论", ["最短路", "拓扑排序"])
        self.assertEqual(low.action, "remediate")  # 低分 → 降难度补薄弱点
        self.assertLess(low.difficulty_score, 0.5)
        self.assertEqual(low.target_weak_points, ["最短路", "拓扑排序"])

        high = brain._rule_fallback(_report(0.9), "图论", [])
        self.assertEqual(high.action, "advance")  # 高分 → 升难度
        self.assertGreater(high.difficulty_score, 0.5)

    def test_teach_downgraded_when_disallowed(self):
        # 上一步刚讲过(allow_teach=False)→ teach 降级为 remediate,避免连续只讲不练
        out = brain._normalize(
            NextStepDecision(action="teach", topic="递归"), goal="g", allow_teach=False
        )
        self.assertEqual(out.action, "remediate")
        keep = brain._normalize(
            NextStepDecision(action="teach", topic="递归"), goal="g", allow_teach=True
        )
        self.assertEqual(keep.action, "teach")

    def test_should_terminate_priority(self):
        cont = NextStepDecision(action="continue")
        fin = NextStepDecision(action="finish")
        self.assertEqual(
            brain.should_terminate(mastery=0.1, turn=1, decision=fin),
            (True, "agent_finish"),
        )
        self.assertEqual(
            brain.should_terminate(mastery=0.9, turn=1, decision=cont),
            (False, ""),
        )
        self.assertEqual(
            brain.should_terminate(mastery=0.1, turn=brain.MAX_TURNS, decision=cont),
            (True, "max_turns"),
        )
        self.assertEqual(brain.should_terminate(mastery=0.1, turn=1, decision=cont), (False, ""))

    async def test_decide_with_mock_client(self):
        want = NextStepDecision(
            action="advance",
            topic="动态规划",
            difficulty="hard",
            difficulty_score=0.75,
            reason="上轮满分",
        )
        out = await brain.decide_next_step(
            goal="算法",
            mastery=0.7,
            weak_points=[],
            history=[],
            last_report=_report(1.0),
            client=_fake_client(want),
        )
        self.assertEqual(out.action, "advance")
        self.assertEqual(out.topic, "动态规划")

    async def test_decide_llm_failure_falls_back_to_rule(self):
        out = await brain.decide_next_step(
            goal="算法",
            mastery=0.3,
            weak_points=["递归"],
            history=[],
            last_report=_report(0.0),
            client=_fake_client(raises=True),
        )
        self.assertEqual(out.action, "remediate")  # LLM 挂 → 规则兜底(低分→remediate)
        self.assertIn("兜底", out.reason)

    async def test_decision_prompt_prioritizes_current_grading_over_material_ema(self):
        parsed = NextStepDecision(action="finish", topic="递归")
        response = type(
            "Response",
            (),
            {
                "choices": [
                    type(
                        "Choice",
                        (),
                        {"message": type("Message", (), {"parsed": parsed})()},
                    )()
                ]
            },
        )()
        parse = AsyncMock(return_value=response)
        with patch.object(brain, "llm_parse", parse):
            await brain.decide_next_step(
                goal="递归",
                mastery=0.95,
                weak_points=["旧的材料弱点"],
                history=[],
                last_report=_report(0.0, ["递归出口", "递归出口"]),
            )

        messages = parse.await_args.args[0]
        self.assertIn("仅供参考", messages[1]["content"])
        self.assertIn("本轮已批改", messages[1]["content"])
        self.assertIn("不得以此直接判定已掌握", messages[1]["content"])

    def test_failed_round_finish_gets_one_bounded_targeted_remediation(self):
        report = _report(0.0, ["递归出口", "递归出口"])
        finish = NextStepDecision(
            action="finish",
            topic="递归",
            difficulty="hard",
            difficulty_score=0.9,
            reason="建议收课",
        )
        first = rt._offer_bounded_remediation(
            finish,
            report=report,
            history=[AdaptiveTurn(turn=1, action="continue", topic="递归", difficulty_score=0.5)],
            turn=1,
            paused=False,
        )
        self.assertEqual(first.action, "remediate")
        self.assertEqual(first.target_weak_points, ["递归出口"])
        self.assertEqual(first.difficulty, "easy")

        replay = rt._offer_bounded_remediation(
            finish,
            report=report,
            history=[
                AdaptiveTurn(turn=1, action="continue", topic="递归", difficulty_score=0.5),
                AdaptiveTurn(
                    turn=2,
                    action=first.action,
                    topic=first.topic,
                    difficulty_score=first.difficulty_score,
                    reason=first.reason,
                ),
            ],
            turn=2,
            paused=False,
        )
        self.assertEqual(replay.action, "finish")

    def test_paused_personalization_does_not_derive_remediation_from_report(self):
        finish = NextStepDecision(action="finish", topic="排序", reason="建议收课")
        guarded = rt._offer_bounded_remediation(
            finish,
            report=_report(0.0, ["私有弱点", "私有弱点"]),
            history=[AdaptiveTurn(turn=1, action="continue", topic="排序", difficulty_score=0.5)],
            turn=1,
            paused=True,
        )
        self.assertEqual(guarded.action, "finish")
        self.assertEqual(guarded.target_weak_points, [])


# ═══════════════════════════════════════════════════════════════════════════
# 2) 路由闭环编排
# ═══════════════════════════════════════════════════════════════════════════
class TestAdaptiveRouterLoop(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.store = AdaptiveSessionStore(
            sqlite_path=str(Path(self.tempdir.name) / "adaptive.sqlite3")
        )
        self.path_store = LearningPathStore(
            sqlite_path=str(Path(self.tempdir.name) / "adaptive.sqlite3")
        )
        self.store_patch = patch.object(rt, "adaptive_sessions", self.store)
        self.path_store_patch = patch.object(rt, "learning_path_store", self.path_store)
        self.store_patch.start()
        self.path_store_patch.start()

    def _patches(self, decision_side, mastery_seq=None):
        """统一打桩；mastery_seq 控制每次 get_mastery 返回。"""

        async def commit_memory(*args, after_write=None, on_core_written=None, **kwargs):
            if on_core_written is not None:
                on_core_written()
            if after_write is not None:
                await after_write()

        self._p = [
            patch.object(rt, "ensure_document_available", AsyncMock()),
            patch.object(rt, "check_injection", AsyncMock(return_value=(False, ""))),
            patch.object(rt, "generate_question", AsyncMock(return_value=_quiz())),
            patch.object(rt, "commit_learning_memory", AsyncMock(side_effect=commit_memory)),
            patch.object(rt, "append_decision", AsyncMock()),
            patch.object(rt, "get_weak_points", AsyncMock(return_value=[])),
            patch.object(
                rt,
                "get_mastery",
                AsyncMock(side_effect=mastery_seq) if mastery_seq else AsyncMock(return_value=0.3),
            ),
            patch.object(
                rt,
                "decide_next_step",
                AsyncMock(side_effect=decision_side)
                if isinstance(decision_side, list)
                else AsyncMock(return_value=decision_side),
            ),
        ]
        for p in self._p:
            p.start()

    def tearDown(self):
        for p in getattr(self, "_p", []):
            p.stop()
        self.path_store_patch.stop()
        self.store_patch.stop()
        self.tempdir.cleanup()

    async def test_start_serves_first_quiz(self):
        self._patches(NextStepDecision(action="continue", topic="排序", reason="开场"))
        resp = await rt.adaptive_start(rt.AdaptiveStartRequest(document_id="doc", goal="排序"), subject="default_user")
        self.assertEqual(resp.turn, 1)
        self.assertEqual(len(resp.questions), 2)
        self.assertFalse(resp.done)
        self.assertEqual(len(resp.trajectory), 1)
        record = await self.store.inspect(resp.adaptive_session_id)
        self.assertIsNotNone(record)
        self.assertEqual(
            record.aggregate.current_quiz.session_id,
            f"adaptive:{resp.adaptive_session_id}:turn:1",
        )

    async def test_start_does_not_echo_injection_classifier_reason(self):
        secret = "sk-do-not-echo-this-value"
        with (
            patch.object(rt, "ensure_document_available", AsyncMock()),
            patch.object(
                rt,
                "check_injection",
                AsyncMock(return_value=(True, f"matched input {secret}")),
            ),
            self.assertLogs(rt.logger, level="WARNING") as captured,
            self.assertRaises(rt.HTTPException) as raised,
        ):
            await rt.adaptive_start(rt.AdaptiveStartRequest(document_id="doc", goal="unsafe goal"), subject="default_user")

        self.assertEqual(raised.exception.status_code, 400)
        self.assertNotIn(secret, str(raised.exception.detail))
        self.assertNotIn(secret, " ".join(captured.output))

    async def test_material_mastery_does_not_terminate_goal(self):
        # 材料 EMA 只供展示/难度参考，不能把本轮目标自动标成掌握。
        self._patches(
            NextStepDecision(action="continue", topic="排序", reason="continue"),
            mastery_seq=[0.3, 0.9],
        )
        start = await rt.adaptive_start(rt.AdaptiveStartRequest(document_id="doc", goal="排序"), subject="default_user")
        sid = start.adaptive_session_id
        out = await rt.adaptive_submit(
            rt.AdaptiveSubmitRequest(
                adaptive_session_id=sid,
                turn=start.turn,
                revision=start.revision,
                answers=["A", "B"],
            )
        )
        self.assertFalse(out.done)
        self.assertEqual(out.terminate_reason, "")
        self.assertEqual(out.last_report_score, 1.0)

    async def test_opening_finish_is_replaced_by_diagnostic_quiz(self):
        self._patches(
            NextStepDecision(action="finish", topic="二分查找", reason="材料分数很高"),
            mastery_seq=[1.0],
        )
        start = await rt.adaptive_start(
            rt.AdaptiveStartRequest(document_id="doc", goal="二分查找"),
            subject="default_user",
        )
        self.assertFalse(start.done)
        self.assertEqual(start.turn_type, "quiz")
        self.assertEqual(start.decision.action, "continue")
        self.assertIn("诊断", start.decision.reason)

    async def test_finish_after_teach_is_replaced_by_verification_quiz(self):
        self._patches(
            [
                NextStepDecision(action="teach", topic="递归", reason="先讲解"),
                NextStepDecision(action="finish", topic="递归", reason="讲完了"),
            ],
            mastery_seq=[0.8, 0.8],
        )
        with patch.object(rt, "generate_lesson", AsyncMock(return_value="递归讲解")):
            start = await rt.adaptive_start(
                rt.AdaptiveStartRequest(document_id="doc", goal="递归"),
                subject="default_user",
            )
            out = await rt.adaptive_submit(
                rt.AdaptiveSubmitRequest(
                    adaptive_session_id=start.adaptive_session_id,
                    turn=start.turn,
                    revision=start.revision,
                    answers=[],
                )
            )
        self.assertFalse(out.done)
        self.assertEqual(out.turn_type, "quiz")
        self.assertEqual(out.decision.action, "continue")
        self.assertIn("验证", out.decision.reason)

    async def test_memory_read_denial_persists_across_submit_but_grading_still_writes(self):
        mastery = AsyncMock(return_value=1.0)
        weak_points = AsyncMock(return_value=["不应读取的弱点"])

        async def commit_memory(*args, after_write=None, on_core_written=None, **kwargs):
            if on_core_written is not None:
                on_core_written()
            if after_write is not None:
                await after_write()

        commit = AsyncMock(side_effect=commit_memory)
        with (
            patch.object(rt, "ensure_document_available", AsyncMock()),
            patch.object(rt, "check_injection", AsyncMock(return_value=(False, ""))),
            patch.object(rt, "generate_question", AsyncMock(return_value=_quiz())),
            patch.object(rt, "commit_learning_memory", commit),
            patch.object(rt, "append_decision", AsyncMock()),
            patch.object(rt, "get_mastery", mastery),
            patch.object(rt, "get_weak_points", weak_points),
            patch.object(
                rt,
                "decide_next_step",
                AsyncMock(
                    side_effect=[
                        NextStepDecision(action="continue", topic="排序"),
                        NextStepDecision(action="finish", topic="排序"),
                    ]
                ),
            ),
        ):
            start = await rt.adaptive_start(
                rt.AdaptiveStartRequest(
                    document_id="doc",
                    goal="排序",
                    context_memory_allowed=False,
                ),
                subject="default_user",
            )
            stored = await self.store.inspect(start.adaptive_session_id)
            self.assertIsNotNone(stored)
            self.assertFalse(stored.aggregate.context_memory_allowed)
            out = await rt.adaptive_submit(
                rt.AdaptiveSubmitRequest(
                    adaptive_session_id=start.adaptive_session_id,
                    turn=start.turn,
                    revision=start.revision,
                    answers=["A", "B"],
                )
            )
        self.assertTrue(out.done)
        mastery.assert_not_awaited()
        weak_points.assert_not_awaited()
        commit.assert_awaited_once()

    async def test_verified_concept_survives_reopen_and_real_memory_commit(self):
        original_memory_store = memory.store
        memory.store = InMemoryStore()
        snapshot = patch.object(
            memory_persist,
            "snapshot_path",
            return_value=str(Path(self.tempdir.name) / "memory.json"),
        )
        snapshot.start()
        try:
            with (
                patch.object(rt, "ensure_document_available", AsyncMock()),
                patch.object(rt, "check_injection", AsyncMock(return_value=(False, ""))),
                patch.object(rt, "generate_question", AsyncMock(return_value=_concept_quiz())),
                patch.object(
                    rt,
                    "decide_next_step",
                    AsyncMock(
                        side_effect=[
                            NextStepDecision(action="continue", topic="动态规划", count=1),
                            NextStepDecision(action="finish", topic="动态规划", count=1),
                        ]
                    ),
                ),
                patch.object(memory, "_now_iso", return_value="2026-12-01T09:00:00"),
            ):
                start = await rt.adaptive_start(
                    rt.AdaptiveStartRequest(document_id="doc", goal="动态规划"),
                    subject="default_user",
                )
                peer = AdaptiveSessionStore(
                    sqlite_path=str(Path(self.tempdir.name) / "adaptive.sqlite3")
                )
                reopened = await peer.inspect(start.adaptive_session_id)
                self.assertIsNotNone(reopened)
                self.assertEqual(
                    reopened.aggregate.current_quiz_provenance.question_provenance.entries[0].target_point,
                    "动态规划",
                )
                out = await rt.adaptive_submit(
                    rt.AdaptiveSubmitRequest(
                        adaptive_session_id=start.adaptive_session_id,
                        turn=start.turn,
                        revision=start.revision,
                        answers=["重叠子问题"],
                    )
                )
            self.assertTrue(out.done)
            due = await srs.get_due_review_items(
                "default_user", "doc", today=date(2026, 12, 2)
            )
            self.assertEqual([item["point"] for item in due], ["动态规划"])
        finally:
            snapshot.stop()
            memory.store = original_memory_store

    async def test_switch_to_plan_returns_learning_path(self):
        fake_path = _path()
        self._patches(
            [
                NextStepDecision(action="continue", topic="排序", reason="开场"),
                NextStepDecision(action="switch_to_plan", topic="排序", reason="缺口系统性"),
            ],
            mastery_seq=[0.3, 0.4],
        )
        with patch.object(rt, "generate_learning_path", AsyncMock(return_value=fake_path)):
            start = await rt.adaptive_start(rt.AdaptiveStartRequest(document_id="doc", goal="排序"), subject="default_user")
            out = await rt.adaptive_submit(
                rt.AdaptiveSubmitRequest(
                    adaptive_session_id=start.adaptive_session_id,
                    turn=start.turn,
                    revision=start.revision,
                    answers=["A", "B"],
                )
            )
        self.assertTrue(out.done)
        self.assertEqual(out.terminate_reason, "switch_to_plan")
        self.assertEqual(out.learning_path, fake_path.model_dump(mode="json"))
        self.assertRegex(out.learning_path_id, r"^lp_[0-9a-f]{32}$")

    async def test_continue_advances_turn(self):
        # 低 mastery + continue 决策 → 不终止,turn 推进到 2,再出一轮题
        self._patches(
            NextStepDecision(action="continue", topic="排序", reason="巩固"),
            mastery_seq=[0.3, 0.4],
        )
        start = await rt.adaptive_start(rt.AdaptiveStartRequest(document_id="doc", goal="排序"), subject="default_user")
        out = await rt.adaptive_submit(
            rt.AdaptiveSubmitRequest(
                adaptive_session_id=start.adaptive_session_id,
                turn=start.turn,
                revision=start.revision,
                answers=["A", "B"],
            )
        )
        self.assertFalse(out.done)
        self.assertEqual(out.turn, 2)
        self.assertEqual(out.turn_type, "quiz")
        self.assertEqual(len(out.questions), 2)
        self.assertEqual(len(out.trajectory), 2)
        self.assertEqual(out.trajectory[0].score, 1.0)  # 第1轮得分已回填
        self.assertEqual(len(out.last_report_feedback), 2)  # 逐题反馈已带出(grader 现成内容)

    async def test_teach_turn_serves_lesson_then_quiz(self):
        # 开场 teach(讲解,不出题)→ 学生点继续(answers=[])→ 不批改 → 推进出题验证
        decisions = [
            NextStepDecision(action="teach", topic="递归", reason="没懂,先讲"),
            NextStepDecision(action="continue", topic="递归", reason="讲完出题验证"),
        ]
        self._patches(decisions, mastery_seq=[0.3, 0.3])
        with patch.object(rt, "generate_lesson", AsyncMock(return_value="递归就是函数调用自己……")):
            start = await rt.adaptive_start(rt.AdaptiveStartRequest(document_id="doc", goal="递归"), subject="default_user")
            self.assertEqual(start.turn_type, "teach")
            self.assertTrue(start.lesson)
            self.assertEqual(len(start.questions), 0)  # 讲解轮没有题

            out = await rt.adaptive_submit(
                rt.AdaptiveSubmitRequest(
                    adaptive_session_id=start.adaptive_session_id,
                    turn=start.turn,
                    revision=start.revision,
                    answers=[],
                )
            )
        self.assertFalse(out.done)
        self.assertEqual(out.turn_type, "quiz")  # 讲解后转出题验证
        self.assertEqual(len(out.questions), 2)

    async def test_answer_count_mismatch_400(self):
        self._patches(NextStepDecision(action="continue", topic="排序", reason="x"))
        start = await rt.adaptive_start(rt.AdaptiveStartRequest(document_id="doc", goal="排序"), subject="default_user")
        from fastapi import HTTPException

        with self.assertRaises(HTTPException) as ctx:
            await rt.adaptive_submit(
                rt.AdaptiveSubmitRequest(
                    adaptive_session_id=start.adaptive_session_id,
                    turn=start.turn,
                    revision=start.revision,
                    answers=["A"],
                )
            )
        self.assertEqual(ctx.exception.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
