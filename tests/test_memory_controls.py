"""Stage F2 tests: memory overview, ignore weak point, pause/resume document personalization, and centralized enforcement."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException
from fastapi.testclient import TestClient
from langgraph.store.memory import InMemoryStore

import agents.adapt_agent as adapt_agent
import main
import routers.autonomous as au
import services.learner_preferences as lp
import services.memory as memory
import services.memory_context as mc
import services.memory_persist as memory_persist
import services.session as session_svc
import services.srs as srs
import services.tools as tools
from models.grader import GradingReport, QuestionGrade
from services.autonomous_sessions import AutonomousSessionStore


def _tc(call_id: str, name: str, args: dict):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False)),
    )


def _msg_resp(content: str | None = None, tool_calls: list | None = None):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content=content, tool_calls=tool_calls, refusal=None),
            )
        ],
        usage=None,
    )


class TestMemoryControlsF2(unittest.IsolatedAsyncioTestCase):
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
        self.orig_auto_sessions = au.autonomous_sessions
        au.autonomous_sessions = AutonomousSessionStore(
            sqlite_path=str(Path(self.temp_dir.name) / "auto.sqlite3")
        )
        self.addCleanup(setattr, au, "autonomous_sessions", self.orig_auto_sessions)

    async def _seed_history(self, user_id: str = "u1", document_id: str = "doc1") -> None:
        from datetime import date, timedelta

        report = GradingReport(
            session_id="sess_f2_1",
            total=2,
            correct=0,
            score=0.2,
            summary="需要复习",
            grades=[
                QuestionGrade(
                    index=0,
                    question="什么是递归基？",
                    user_answer="SECRET_RAW_ANSWER_DO_NOT_EXPORT",
                    correct_answer="终止条件",
                    is_correct=False,
                    score=0.0,
                    explanation="缺少终止条件",
                    knowledge_gap="递归基条件",
                ),
                QuestionGrade(
                    index=1,
                    question="什么是时间复杂度？",
                    user_answer="O(1)",
                    correct_answer="O(n)",
                    is_correct=False,
                    score=0.0,
                    explanation="线性扫描",
                    knowledge_gap="时间复杂度分析",
                ),
            ],
        )
        await memory.commit_learning_memory(user_id, report, document_id)
        # Ensure review schedule items are due today for doc1
        await srs.update_after_session(
            user_id,
            document_id,
            reviewed_points=[],
            wrong_gaps=["递归基条件", "时间复杂度分析"],
            today=date.today() - timedelta(days=2),
        )

    async def test_ignore_weak_point_suppresses_recommendations_without_forging_correct_answer_or_deleting_history(self):
        await self._seed_history("u1", "doc1")

        # Ignore single weak point "递归基条件"
        ctrl = await lp.update_memory_controls(
            "u1",
            expected_revision=0,
            ignore_weak_points=[{"document_id": "doc1", "point": "递归基条件"}],
            idempotency_key="ctrl-ignore-001",
        )
        self.assertEqual(ctrl["revision"], 1)
        self.assertTrue(ctrl["learning_data_retained"])

        # Raw history (error_log & session_briefs) MUST remain intact — NOT marked resolved as correct!
        errors = [
            e
            for e in await memory.list_errors("u1", document_id="doc1", limit=50)
            if not e.get("resolved")
        ]
        self.assertTrue(any(e.get("knowledge_gap") == "递归基条件" for e in errors))
        briefs = await memory.get_session_briefs("u1", document_id="doc1")
        self.assertEqual(len(briefs), 1)

        # Ignored point is suppressed across Quiz targeting, SRS due reviews, profile card, and Agent tools
        _, weak_for_quiz = await session_svc.adaptive_generation_params("u1", "doc1", "medium")
        self.assertNotIn("递归基条件", weak_for_quiz)
        self.assertIn("时间复杂度分析", weak_for_quiz)

        due = await srs.get_due_reviews("u1", "doc1")
        self.assertNotIn("递归基条件", due)
        self.assertIn("时间复杂度分析", due)

        card = await mc.build_profile_card("u1", document_id="doc1")
        self.assertNotIn("递归基条件", card)
        self.assertIn("时间复杂度分析", card)

        profile_tool_out = json.loads(await tools._get_user_profile("u1", document_id="doc1"))
        self.assertNotIn("递归基条件", profile_tool_out.get("weak_points", []))
        self.assertIn("时间复杂度分析", profile_tool_out.get("weak_points", []))

        # Memory overview exposes bounded metadata & status="ignored" WITHOUT exporting raw answer text!
        overview = await lp.build_memory_overview("u1", document_id="doc1")
        overview_json = json.dumps(overview, ensure_ascii=False)
        self.assertNotIn("SECRET_RAW_ANSWER_DO_NOT_EXPORT", overview_json)
        by_point = {item["point"]: item for item in overview["weak_points"]}
        self.assertEqual(by_point["递归基条件"]["status"], "ignored")
        self.assertEqual(by_point["时间复杂度分析"]["status"], "active")

        # Restore weak point -> becomes active again
        ctrl2 = await lp.update_memory_controls(
            "u1",
            expected_revision=1,
            restore_weak_points=[{"document_id": "doc1", "point": "递归基条件"}],
        )
        self.assertEqual(ctrl2["revision"], 2)
        _, weak_restored = await session_svc.adaptive_generation_params("u1", "doc1", "medium")
        self.assertIn("递归基条件", weak_restored)

    async def test_pause_document_personalization_applies_centrally_and_invalidates_paused_autonomous_sessions(self):
        await self._seed_history("u1", "doc1")

        # Start and pause an Autonomous session BEFORE pausing personalization (control_revision=0)
        start_client = MagicMock()
        start_client.chat.completions.create = AsyncMock(
            return_value=_msg_resp(tool_calls=[_tc("a1", "ask_user", {"question": "要继续复习吗？"})])
        )
        with patch.object(au, "_client", start_client), patch.object(
            au, "check_injection", AsyncMock(return_value=(False, ""))
        ):
            paused_auto = await au.autonomous_agent(
                au.AutonomousRequest(query="帮我复习", user_id="u1", document_id="doc1"),
                subject="u1",
            )
        self.assertTrue(paused_auto.awaiting_user_input)

        # Pause personalization for doc1
        await lp.update_memory_controls(
            "u1",
            expected_revision=0,
            pause_document_id="doc1",
        )

        # 1. Quiz targeting falls back to neutral difficulty & empty weak points
        diff_score, weak = await session_svc.adaptive_generation_params("u1", "doc1", "medium")
        self.assertEqual(diff_score, 0.5)
        self.assertEqual(weak, [])

        # 2. Adapt agent suppresses personalized mastery/weak_points
        adapt_res = await adapt_agent._read_profile({"user_id": "u1", "document_id": "doc1", "difficulty": "medium"})
        self.assertEqual(adapt_res["difficulty_score"], 0.5)
        self.assertEqual(adapt_res["weak_points"], [])

        # 3. Profile card & returning context suppress personalized doc1 items
        card = await mc.build_profile_card("u1", document_id="doc1")
        self.assertNotIn("递归基条件", card)
        self.assertNotIn("时间复杂度分析", card)
        returning = await mc.build_returning_context("u1", "doc1")
        self.assertFalse(returning["is_returning"])

        # 4. Due reviews suppressed for doc1
        self.assertEqual(await srs.get_due_reviews("u1", "doc1"), [])
        self.assertEqual(await srs.get_due_review_items("u1", "doc1"), [])

        # 5. Agent profile tool suppresses doc1 personalization
        proj = json.loads(await tools._get_user_profile("u1", document_id="doc1"))
        self.assertTrue(proj.get("personalization_paused"))
        self.assertEqual(proj.get("weak_points"), [])
        self.assertIsNone(proj.get("mastery"))

        # 6. Resuming the stale paused Autonomous session MUST fail closed with HTTP 410!
        with patch.object(au, "check_injection", AsyncMock(return_value=(False, ""))), patch.object(
            au, "ensure_document_available", AsyncMock()
        ):
            with self.assertRaises(HTTPException) as exc:
                await au.continue_autonomous(
                    au.ContinueRequest(conversation_id=paused_auto.conversation_id, user_reply="继续"),
                    subject="u1",
                )
        self.assertEqual(exc.exception.status_code, 410)

        # 7. Raw learning history is still retained!
        self.assertEqual(len(await memory.get_session_briefs("u1", document_id="doc1")), 1)

        # 8. Resume personalization restores recommendations
        await lp.update_memory_controls("u1", expected_revision=1, resume_document_id="doc1")
        _, weak_after = await session_svc.adaptive_generation_params("u1", "doc1", "medium")
        self.assertIn("递归基条件", weak_after)

    async def test_storage_read_failure_disables_controlled_recommendations_never_falls_back_to_full_profile(self):
        await self._seed_history("u1", "doc1")
        with patch.object(lp, "get_memory_controls", AsyncMock(side_effect=RuntimeError("store down"))):
            # Quiz still works with neutral defaults, zero controlled weak points
            diff_score, weak = await session_svc.adaptive_generation_params("u1", "doc1", "medium")
            self.assertEqual(diff_score, 0.5)
            self.assertEqual(weak, [])

            # Profile card returns empty (does NOT leak uncontrolled profile)
            self.assertEqual(await mc.build_profile_card("u1", document_id="doc1"), "")

            # Due reviews return empty
            self.assertEqual(await srs.get_due_reviews("u1", "doc1"), [])

            # Agent profile tool disables personalization instead of dumping raw profile
            proj = json.loads(await tools._get_user_profile("u1", document_id="doc1"))
            self.assertEqual(proj.get("weak_points"), [])

    def test_http_memory_overview_and_controls_endpoints(self):
        with (
            patch.object(main, "_load_memory_snapshot", AsyncMock()),
            patch.object(main, "_save_memory_snapshot", AsyncMock()),
            patch.object(main, "_connect_mcp_live_servers", AsyncMock()),
            patch.object(main, "_cleanup_mcp_live_servers", AsyncMock()),
            patch("routers.user.ensure_document_available", AsyncMock()),
        ):
            with TestClient(main.app, raise_server_exceptions=False) as client:
                r_get = client.get("/user/default_user/memory", params={"document_id": "doc1"})
                self.assertEqual(r_get.status_code, 200)
                body = r_get.json()
                self.assertTrue(body["learning_data_retained"])
                self.assertFalse(body["personalization_paused"])

                r_put = client.put(
                    "/user/default_user/memory/controls",
                    json={"expected_revision": 0, "pause_document_id": "doc1"},
                    headers={"Idempotency-Key": "http-ctrl-key-01"},
                )
                self.assertEqual(r_put.status_code, 200)
                self.assertTrue(r_put.json()["learning_data_retained"])
                self.assertEqual(r_put.json()["revision"], 1)

                r_get2 = client.get("/user/default_user/memory", params={"document_id": "doc1"})
                self.assertTrue(r_get2.json()["personalization_paused"])

    async def test_cross_doc_same_name_long_prefix_and_global_ignore_restore_isolation(self):
        import services.learning_strategy as strategy

        uid = "u_r2_iso"
        doc_a, doc_b = "doc_a.pdf", "doc_b.pdf"
        prefix = "线性代数特征值分解与正交对角化在对称矩阵谱定理中的严格证明及边界条件讨论" * 6
        long_1 = f"{prefix}_PART_1"
        long_2 = f"{prefix}_PART_2"

        for sid, doc, pts in (
            ("s_a1", doc_a, ["链式法则", long_1, long_2]),
            ("s_b1", doc_b, ["链式法则"]),
        ):
            report = GradingReport(
                session_id=sid,
                total=len(pts),
                correct=0,
                score=0.0,
                summary="需要复习",
                grades=[
                    QuestionGrade(
                        index=idx,
                        question=f"Q-{sid}-{idx}",
                        user_answer="错",
                        correct_answer="对",
                        is_correct=False,
                        score=0.0,
                        explanation="解析",
                        knowledge_gap=pt,
                    )
                    for idx, pt in enumerate(pts)
                ],
            )
            await memory.commit_learning_memory(uid, report, doc)

        from datetime import date, timedelta

        past = date.today() - timedelta(days=2)
        await srs.update_after_session(uid, doc_a, [], ["链式法则", long_1, long_2], today=past)
        await srs.update_after_session(uid, doc_b, [], ["链式法则"], today=past)

        # Global overview keeps doc_a and doc_b separate and separates display from exact action_ref
        global_ov = await lp.build_memory_overview(uid, document_id=None)
        same_rows = [r for r in global_ov["weak_points"] if r["point"] == "链式法则"]
        self.assertEqual({r["document_id"] for r in same_rows}, {doc_a, doc_b})
        row_a = next(r for r in same_rows if r["document_id"] == doc_a)

        ov_a = await lp.build_memory_overview(uid, document_id=doc_a)
        long_rows = [r for r in ov_a["weak_points"] if r["point"] == prefix[:200]]
        self.assertEqual(len(long_rows), 2)
        self.assertNotEqual(long_rows[0]["point_id"], long_rows[1]["point_id"])
        row_long_1 = next(r for r in long_rows if r["action_ref"].get("point") == long_1)

        # Ignoring doc_a's "链式法则" and long_1 must NOT change doc_b's quiz, due reviews, or plan
        ctrl1 = await lp.update_memory_controls(
            uid,
            expected_revision=0,
            ignore_weak_points=[row_a["action_ref"], row_long_1["action_ref"]],
            idempotency_key="r2-iso-ignore-a",
        )
        _, quiz_a = await session_svc.adaptive_generation_params(uid, doc_a, "medium")
        _, quiz_b = await session_svc.adaptive_generation_params(uid, doc_b, "medium")
        self.assertNotIn("链式法则", quiz_a)
        self.assertNotIn(long_1, quiz_a)
        self.assertIn(long_2, quiz_a)
        self.assertIn("链式法则", quiz_b)
        self.assertNotIn("链式法则", await srs.get_due_reviews(uid, doc_a))
        self.assertIn("链式法则", await srs.get_due_reviews(uid, doc_b))
        plan_b = await strategy.build_next_step_plan(uid, document_id=doc_b)
        self.assertIn("链式法则", [i["target"] for i in plan_b["items"]])

        # Global ignore -> doc_a overview preserves source doc_a while action_ref uses document_id=None
        ctrl2 = await lp.update_memory_controls(
            uid,
            expected_revision=ctrl1["revision"],
            restore_weak_points=[row_a["action_ref"]],
            ignore_weak_points=[{"document_id": None, "point": "链式法则"}],
            idempotency_key="r2-iso-global-ignore",
        )
        ov_a_glob = await lp.build_memory_overview(uid, document_id=doc_a)
        chain_a = next(r for r in ov_a_glob["weak_points"] if r["point"] == "链式法则")
        self.assertEqual(chain_a["source_document_id"], doc_a)
        self.assertEqual(chain_a["ignore_scope"], "global")
        self.assertIsNone(chain_a["ignore_document_id"])
        self.assertIsNone(chain_a["action_ref"]["document_id"])

        await lp.update_memory_controls(
            uid,
            expected_revision=ctrl2["revision"],
            restore_weak_points=[chain_a["action_ref"]],
            idempotency_key="r2-iso-global-restore",
        )
        self.assertIn("链式法则", (await session_svc.adaptive_generation_params(uid, doc_a, "medium"))[1])
        self.assertIn("链式法则", (await session_svc.adaptive_generation_params(uid, doc_b, "medium"))[1])


if __name__ == "__main__":
    unittest.main()
