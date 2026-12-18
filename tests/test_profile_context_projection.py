"""Stage A tests: document-scoped learner profile projection, scope state machine, and planning safety."""

from __future__ import annotations

import asyncio
import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException
from langgraph.store.memory import InMemoryStore

import routers.autonomous as au
import routers.chat as chat_router
import routers.user as user_router
import services.memory as memory
import services.tools as tools
from models.chat import ToolChatRequest
from models.grader import GradingReport, QuestionGrade
from models.quiz import Question
from services.autonomous_sessions import AutonomousSessionStore
from services.autonomous_snapshot import (
    current_registry_sha256,
    session_from_payload,
)
from services.context_control import (
    PROFILE_MAX_UTF8_BYTES,
    PROFILE_MODEL_VIEW_VERSION,
    project_learner_profile,
    serialize_tool_json,
    utf8_byte_len,
)
from services.idempotency import ReceiptLease
from services.memory_persist import load_snapshot, save_snapshot
from services.tool_registry import tool_registry
from services.tool_scope import RequestToolScope
from services.vectorstore import NotFoundError


def _report(session_id: str, *, wrong: bool = False, point: str = "链式法则") -> GradingReport:
    return GradingReport(
        session_id=session_id,
        total=1,
        correct=0 if wrong else 1,
        score=0.0 if wrong else 1.0,
        grades=[
            QuestionGrade(
                index=0,
                question=f"q-{session_id}",
                user_answer="0" if wrong else "1",
                correct_answer="1",
                is_correct=not wrong,
                knowledge_gap=point if wrong else None,
            )
        ],
    )


def _question(qtype: str = "choice", source: str = "chunk-1") -> Question:
    return Question(
        question="q",
        answer="1",
        explanation="exp",
        options=["0", "1"] if qtype in {"choice", "true_false"} else None,
        source=source,
        type=qtype,
    )


def _tool_call(call_id: str, name: str, arguments: dict | str):
    args_str = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=args_str),
    )


def _assistant_msg(content: str | None = None, tool_calls: list | None = None):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=tool_calls)
            )
        ]
    )


def _capturing_client(responses: list):
    captured_requests: list[list[dict]] = []
    idx = 0

    async def create(*_args, **kwargs):
        nonlocal idx
        captured_requests.append(copy.deepcopy(kwargs.get("messages", [])))
        resp = responses[idx]
        idx += 1
        return resp

    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=create)
    return client, captured_requests


def _receipt_lease(key: str = "stage-a-receipt-key") -> ReceiptLease:
    return ReceiptLease(
        key=key,
        owner_token="owner-stage-a",
        recovery_token="recover-stage-a",
        expires_at=9_999_999_999.0,
    )


class TestProjectLearnerProfilePure(unittest.TestCase):
    def test_empty_and_invalid_profiles(self):
        self.assertIsNone(project_learner_profile(None, document_id="doc-a"))
        err = project_learner_profile("not-a-dict", document_id="doc-a")
        self.assertEqual(err["error"], "invalid_profile")

    def test_global_mastery_computes_mean_before_top3_and_excludes_invalid_values(self):
        raw = {
            "user_id": "u1",
            "topic_mastery": {
                "doc1": 1.0,
                "doc2": 0.8,
                "doc3": 0.6,
                "doc4": 0.2,
                "doc5": 0.4,
                "bad_bool": True,
                "bad_nan": math.nan,
                "bad_inf": math.inf,
                "bad_neg": -0.1,
                "bad_high": 1.5,
                "last_updated": "2026-12-13",
                "_score_events": {"doc1": {}},
            },
            "total_sessions": 9,
            "average_correct_rate": 0.6123,
            "preferences": {
                "preferred_difficulty": "hard",
                "preferred_type": "invalid_type",
                "needs_explanation": "not_a_bool",
                "profile_card": "SECRET_CARD",
                "learning_signals": {
                    "doc1": {"kind": "inferred", "recommended_difficulty": "easy"},
                },
                "extra_nested": {"foo": "bar"},
            },
        }
        snapshot = copy.deepcopy(raw)
        view = project_learner_profile(
            raw,
            document_id=None,
            scoped_weak_points=[
                {"point": "doc-only-gap", "document_id": "doc1"},
                {"point": "legacy-gap", "document_id": None},
            ],
        )
        # Input must remain untouched
        self.assertEqual(raw, snapshot)
        # Mean of (1.0, 0.8, 0.6, 0.2, 0.4) = 0.6 (before slicing to top 3)
        self.assertEqual(view["mastery"], 0.6)
        self.assertEqual(view["mastery_scope"], "all_topics")
        self.assertEqual(list(view["topic_mastery"].keys()), ["doc1", "doc2", "doc3"])
        self.assertEqual(view["omitted_counts"]["topic_mastery"], 2)
        self.assertTrue(view["truncated"])
        self.assertEqual(view["statistics_scope"], "global")
        # Global view only includes legacy unscoped weak points
        self.assertEqual(view["weak_points"], ["legacy-gap"])
        self.assertEqual(view["weak_point_sources"], ["legacy"])
        # Preferences: validated legacy with provenance=unknown; no doc inferred signals or card
        self.assertEqual(
            view["preferences"],
            {"legacy": {"preferred_difficulty": "hard", "provenance": "unknown"}},
        )
        self.assertEqual(view["model_view_version"], PROFILE_MODEL_VIEW_VERSION)

    def test_document_view_distinguishes_legacy_and_document_weak_points_and_caps_count_and_chars(self):
        points = [
            {"point": f"doc-point-{i}-" + ("中" * 180), "document_id": "doc-a"}
            for i in range(12)
        ] + [
            {"point": "legacy-point", "document_id": None},
            {"point": "other-doc-point", "document_id": "doc-b"},
            {"point": "resolved-doc-point", "document_id": "doc-a", "status": "resolved"},
        ]
        view = project_learner_profile(
            {"user_id": "u", "topic_mastery": {"doc-a": 0.5, "doc-b": 0.9}},
            document_id="doc-a",
            scoped_weak_points=points,
        )
        self.assertEqual(len(view["weak_points"]), 10)
        self.assertTrue(all(len(p) <= 160 for p in view["weak_points"]))
        self.assertEqual(view["weak_point_sources"], ["document"] * 10)
        self.assertTrue(view["truncated"])
        self.assertEqual(view["omitted_counts"]["weak_points"], 3)
        self.assertEqual(view["omitted_counts"]["weak_point_chars"], 10)
        self.assertNotIn("other-doc-point", serialize_tool_json(view))
        self.assertNotIn("resolved-doc-point", serialize_tool_json(view))

        small = project_learner_profile(
            {"user_id": "u", "topic_mastery": {"doc-a": 0.5}},
            document_id="doc-a",
            scoped_weak_points=[
                {"point": "current-gap", "document_id": "doc-a"},
                {"point": "legacy-gap", "document_id": None},
            ],
        )
        self.assertEqual(small["weak_points"], ["current-gap", "legacy-gap"])
        self.assertEqual(small["weak_point_sources"], ["document", "legacy"])

    def test_multibyte_chinese_emoji_quotes_stay_valid_json_and_under_budget(self):
        heavy_points = [
            {"point": f'"{i}"😀汉字\\' + ("🚀微积分\"\\" * 30), "document_id": "doc-a"}
            for i in range(10)
        ]
        profile = {
            "user_id": "learner-emoji",
            "topic_mastery": {"doc-a": 0.55},
            "total_sessions": 3,
            "average_correct_rate": 0.55,
            "preferences": {
                "preferred_difficulty": "medium",
                "learning_signals": {
                    "doc-a": {
                        "kind": "inferred",
                        "recommended_difficulty": "hard",
                        "strongest_type": "choice",
                        "needs_explanation": True,
                    }
                },
            },
        }
        # Tight budget triggers progressive shrinking without cutting JSON
        shrunk = project_learner_profile(
            profile,
            document_id="doc-a",
            scoped_weak_points=heavy_points,
            max_bytes=600,
        )
        serialized = serialize_tool_json(shrunk)
        self.assertLessEqual(utf8_byte_len(serialized), 600)
        self.assertEqual(json.loads(serialized), shrunk)
        self.assertTrue(shrunk["truncated"])
        self.assertEqual(shrunk["user_id"], "learner-emoji")
        self.assertEqual(shrunk["mastery"], 0.55)
        self.assertEqual(shrunk["mastery_scope"], "doc-a")

        # Absurdly tight budget where even minimal view cannot fit -> structured error, never cut JSON
        too_small = project_learner_profile(
            profile,
            document_id="doc-a",
            scoped_weak_points=heavy_points,
            max_bytes=120,
        )
        err_serialized = serialize_tool_json(too_small)
        self.assertLessEqual(utf8_byte_len(err_serialized), 120)
        self.assertIn("error", json.loads(err_serialized))


class TestProfileContextProjectionEndToEnd(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.snapshot_path = str(Path(self.temp_dir.name) / "memory.json")
        self.session_db_path = str(Path(self.temp_dir.name) / "sessions.sqlite3")

        self.store_patch = patch.object(memory, "store", InMemoryStore())
        self.store_patch.start()
        self.addCleanup(self.store_patch.stop)

        self.snap_patch = patch.object(
            memory,
            "persist_memory_snapshot",
            AsyncMock(side_effect=lambda *, strict=False: save_snapshot(self.snapshot_path)),
        )
        self.snap_patch.start()
        self.addCleanup(self.snap_patch.stop)

        self.original_session_store = au.autonomous_sessions
        self.session_store = AutonomousSessionStore(sqlite_path=self.session_db_path)
        au.autonomous_sessions = self.session_store
        self.addCleanup(setattr, au, "autonomous_sessions", self.original_session_store)

        self.user_a = "learner-a"
        self.user_b = "learner-b"
        self.doc_a = "calculus.md"
        self.doc_b = "biology.md"
        self.sentinel_doc_b_point = "SENTINEL_BIO_CELL_MEMBRANE_GAP"
        self.sentinel_doc_b_source = "SENTINEL_BIO_SESSION_ID_999"
        self.sentinel_user_b_point = "SENTINEL_OTHER_USER_CALC_GAP"

    async def _seed_two_docs_and_other_user(self):
        await memory.commit_learning_memory(
            self.user_a,
            _report("calc-sess-1", wrong=True, point="链式法则"),
            self.doc_a,
            questions=[_question("choice")],
        )
        await memory.commit_learning_memory(
            self.user_a,
            _report("calc-sess-2", wrong=False),
            self.doc_a,
            questions=[_question("choice")],
        )
        await memory.commit_learning_memory(
            self.user_a,
            _report(self.sentinel_doc_b_source, wrong=True, point=self.sentinel_doc_b_point),
            self.doc_b,
            questions=[_question("short_answer")],
        )
        await memory.commit_learning_memory(
            self.user_a,
            _report("bio-sess-2", wrong=True, point=self.sentinel_doc_b_point),
            self.doc_b,
            questions=[_question("short_answer")],
        )
        await memory.commit_learning_memory(
            self.user_b,
            _report("other-user-calc-1", wrong=True, point=self.sentinel_user_b_point),
            self.doc_a,
            questions=[_question("choice")],
        )
        self.assertTrue(save_snapshot(self.snapshot_path))
        self.assertGreater(load_snapshot(self.snapshot_path), 0)

    async def test_two_round_bound_autonomous_never_leaks_other_doc_or_other_user(self):
        await self._seed_two_docs_and_other_user()
        responses = [
            _assistant_msg(tool_calls=[
                _tool_call("c-prof", "get_user_profile", {"user_id": self.user_a}),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("c-plan", "plan_next_step", {"last_result": {}}),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call(
                    "c-fin",
                    "finalize",
                    {"final_answer": "优先复习链式法则", "reason": "已基于微积分画像规划"},
                ),
            ]),
        ]
        client, captured = _capturing_client(responses)
        with patch.object(au, "_client", client), patch.object(
            au, "check_injection", AsyncMock(return_value=(False, ""))
        ):
            out = await au.autonomous_agent(
                au.AutonomousRequest(
                    query="帮我规划下一步",
                    user_id=self.user_a,
                    document_id=self.doc_a,
                ),
                subject=self.user_a,
            )

        self.assertEqual(out.tools_called, ["get_user_profile", "plan_next_step"])
        round2_dump = json.dumps(captured[1], ensure_ascii=False)
        self.assertIn("链式法则", round2_dump)
        self.assertNotIn(self.sentinel_doc_b_point, round2_dump)
        self.assertNotIn(self.sentinel_doc_b_source, round2_dump)
        self.assertNotIn(self.sentinel_user_b_point, round2_dump)
        self.assertNotIn("profile_card", round2_dump)
        self.assertNotIn("learning_signals", round2_dump)
        self.assertNotIn(self.doc_b, round2_dump)

        round3_dump = json.dumps(captured[2], ensure_ascii=False)
        self.assertNotIn(self.sentinel_doc_b_point, round3_dump)
        self.assertNotIn(self.sentinel_user_b_point, round3_dump)

        plan_tool_msg = next(
            m for m in captured[2]
            if m.get("role") == "tool" and m.get("tool_call_id") == "c-plan"
        )
        plan_payload = json.loads(plan_tool_msg["content"])
        self.assertEqual(plan_payload["focus"], ["链式法则"])
        self.assertIn("链式法则", plan_payload["recommendation"])
        self.assertNotIn(self.sentinel_doc_b_point, plan_payload["recommendation"])

        plan_step = next(s for s in out.steps if s.tool_name == "plan_next_step")
        self.assertEqual(plan_step.tool_args["profile"]["mastery_scope"], self.doc_a)
        self.assertNotIn(self.sentinel_doc_b_point, json.dumps(plan_step.tool_args, ensure_ascii=False))

    async def test_bound_request_omitted_doc_uses_server_doc_and_rejects_mismatched_or_invalid_doc(self):
        await self._seed_two_docs_and_other_user()
        profile_tool = tool_registry.get("get_user_profile")
        self.assertIsNotNone(profile_tool)

        for bad_arg in (self.doc_b, "", None, 123, ["calculus.md"], {"id": "calculus.md"}):
            with self.subTest(bad_document_id=bad_arg):
                spy_handler = AsyncMock(wraps=profile_tool.handler)
                responses = [
                    _assistant_msg(tool_calls=[
                        _tool_call(
                            "c-bad",
                            "get_user_profile",
                            {"user_id": self.user_a, "document_id": bad_arg},
                        ),
                    ]),
                    _assistant_msg(tool_calls=[
                        _tool_call("c-fin", "finalize", {"final_answer": "已拒绝", "reason": "done"}),
                    ]),
                ]
                client, _ = _capturing_client(responses)
                with patch.object(au, "_client", client), patch.object(
                    au, "check_injection", AsyncMock(return_value=(False, ""))
                ), patch.object(profile_tool, "handler", new=spy_handler):
                    out = await au.autonomous_agent(
                        au.AutonomousRequest(
                            query="查画像",
                            user_id=self.user_a,
                            document_id=self.doc_a,
                        ),
                        subject=self.user_a,
                    )
                spy_handler.assert_not_awaited()
                self.assertEqual(out.tools_called, [])
                self.assertIsNotNone(out.steps[0].blocked_reason)

    async def test_bound_doc_without_mastery_returns_null_and_planner_diagnoses_without_zero_fallback(self):
        await memory.commit_learning_memory(
            self.user_a,
            _report("bio-only-1", wrong=True, point=self.sentinel_doc_b_point),
            self.doc_b,
            questions=[_question("short_answer")],
        )
        responses = [
            _assistant_msg(tool_calls=[
                _tool_call("c-prof", "get_user_profile", {"user_id": self.user_a}),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("c-plan", "plan_next_step", {"last_result": {}}),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("c-fin", "finalize", {"final_answer": "先做诊断", "reason": "无微积分记录"}),
            ]),
        ]
        client, captured = _capturing_client(responses)
        with patch.object(au, "_client", client), patch.object(
            au, "check_injection", AsyncMock(return_value=(False, ""))
        ):
            await au.autonomous_agent(
                au.AutonomousRequest(
                    query="规划微积分",
                    user_id=self.user_a,
                    document_id=self.doc_a,
                ),
                subject=self.user_a,
            )

        prof_msg = next(
            m for m in captured[1]
            if m.get("role") == "tool" and m.get("tool_call_id") == "c-prof"
        )
        prof_data = json.loads(prof_msg["content"])
        self.assertIsNone(prof_data["mastery"])
        self.assertEqual(prof_data["mastery_scope"], self.doc_a)
        self.assertEqual(prof_data["topic_mastery"], {})
        self.assertEqual(prof_data["weak_points"], [])
        self.assertEqual(prof_data["statistics_scope"], "global")

        plan_msg = next(
            m for m in captured[2]
            if m.get("role") == "tool" and m.get("tool_call_id") == "c-plan"
        )
        plan_data = json.loads(plan_msg["content"])
        self.assertEqual(plan_data["action"], "diagnose")
        self.assertIsNone(plan_data["based_on_score"])
        self.assertNotIn(self.sentinel_doc_b_point, json.dumps(plan_data, ensure_ascii=False))

    async def test_unbound_chat_keeps_rejecting_explicit_document_and_global_omits_doc_cards(self):
        await self._seed_two_docs_and_other_user()
        lease = _receipt_lease("unbound-chat-scope-key")
        responses = [
            _assistant_msg(tool_calls=[
                _tool_call("c-doc", "get_user_profile", {"user_id": self.user_a, "document_id": self.doc_a}),
                _tool_call("c-glob", "get_user_profile", {"user_id": self.user_a}),
            ]),
            _assistant_msg(content="已获取全局统计"),
        ]
        client, captured = _capturing_client(responses)
        with patch.object(chat_router, "_client", client), patch.object(
            chat_router, "check_injection", AsyncMock(return_value=(False, ""))
        ), patch.object(
            chat_router.request_idempotency, "renew", AsyncMock(return_value=lease)
        ), patch.object(
            chat_router.request_idempotency, "mark_effect_started", AsyncMock()
        ):
            out = await chat_router._execute_chat_with_tools(
                ToolChatRequest(message="看看总体情况", user_id=self.user_a, document_id=None),
                run_id="chat-unbound-test",
                idempotency_lease=lease,
            )

        self.assertEqual(out.tools_called, ["get_user_profile"])
        doc_msg = next(m for m in captured[1] if m.get("tool_call_id") == "c-doc")
        self.assertIn("document_scope_unbound", doc_msg["content"])
        glob_msg = next(m for m in captured[1] if m.get("tool_call_id") == "c-glob")
        glob_data = json.loads(glob_msg["content"])
        self.assertEqual(glob_data["mastery_scope"], "all_topics")
        self.assertEqual(glob_data["statistics_scope"], "global")
        self.assertNotIn(self.sentinel_doc_b_point, glob_msg["content"])
        self.assertNotIn("profile_card", glob_msg["content"])
        self.assertNotIn("learning_signals", glob_msg["content"])

    async def test_dynamic_autonomous_selection_locks_after_auth_rejects_switch_and_fills_omitted(self):
        await self._seed_two_docs_and_other_user()

        async def verify_doc(doc_id: str, *, owner_id: str) -> None:
            if owner_id == self.user_a and doc_id == self.doc_a:
                return
            raise NotFoundError(f"forbidden: {doc_id}")

        responses = [
            # Round 1: unauthorized doc fails verification and does NOT lock
            _assistant_msg(tool_calls=[
                _tool_call("c1", "get_user_profile", {"user_id": self.user_a, "document_id": "forbidden.md"}),
            ]),
            # Round 2: authorized doc_a locks scope to document(doc_a)
            _assistant_msg(tool_calls=[
                _tool_call("c2", "get_user_profile", {"user_id": self.user_a, "document_id": self.doc_a}),
            ]),
            # Round 3: omitted document_id inherits locked doc_a (not global!)
            _assistant_msg(tool_calls=[
                _tool_call("c3", "get_user_profile", {"user_id": self.user_a}),
            ]),
            # Round 4: attempting to switch to doc_b is rejected
            _assistant_msg(tool_calls=[
                _tool_call("c4", "get_user_profile", {"user_id": self.user_a, "document_id": self.doc_b}),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("c5", "finalize", {"final_answer": "完成", "reason": "ok"}),
            ]),
        ]
        client, captured = _capturing_client(responses)
        with patch.object(au, "_client", client), patch.object(
            au, "check_injection", AsyncMock(return_value=(False, ""))
        ), patch.object(au, "ensure_document_available", side_effect=verify_doc):
            out = await au.autonomous_agent(
                au.AutonomousRequest(query="动态选文档", user_id=self.user_a, document_id=None),
                subject=self.user_a,
            )

        self.assertEqual(out.steps[0].blocked_reason, "memory_document_unavailable")
        self.assertIsNone(out.steps[1].blocked_reason)
        self.assertIsNone(out.steps[2].blocked_reason)
        self.assertEqual(out.steps[2].tool_args.get("document_id"), self.doc_a)
        self.assertEqual(out.steps[3].blocked_reason, "document_scope_mismatch")

        c3_msg = next(m for m in captured[3] if m.get("tool_call_id") == "c3")
        c3_data = json.loads(c3_msg["content"])
        self.assertEqual(c3_data["mastery_scope"], self.doc_a)
        self.assertNotIn(self.sentinel_doc_b_point, c3_msg["content"])

    async def test_same_batch_conflicting_documents_and_global_ambiguity_are_rejected_without_locking(self):
        await self._seed_two_docs_and_other_user()
        verify = AsyncMock()
        responses = [
            # Round 1: same-batch A + B -> both rejected, verify not called, scope stays undecided
            _assistant_msg(tool_calls=[
                _tool_call("ab-1", "get_user_profile", {"user_id": self.user_a, "document_id": self.doc_a}),
                _tool_call("ab-2", "get_user_profile", {"user_id": self.user_a, "document_id": self.doc_b}),
            ]),
            # Round 2: same-batch global + A -> both rejected, scope stays undecided
            _assistant_msg(tool_calls=[
                _tool_call("ga-1", "get_user_profile", {"user_id": self.user_a}),
                _tool_call("ga-2", "get_user_profile", {"user_id": self.user_a, "document_id": self.doc_a}),
            ]),
            # Round 3: clean single doc_a now succeeds
            _assistant_msg(tool_calls=[
                _tool_call("ok-1", "get_user_profile", {"user_id": self.user_a, "document_id": self.doc_a}),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("fin", "finalize", {"final_answer": "完成", "reason": "ok"}),
            ]),
        ]
        client, _ = _capturing_client(responses)
        with patch.object(au, "_client", client), patch.object(
            au, "check_injection", AsyncMock(return_value=(False, ""))
        ), patch.object(au, "ensure_document_available", verify):
            out = await au.autonomous_agent(
                au.AutonomousRequest(query="冲突测试", user_id=self.user_a, document_id=None),
                subject=self.user_a,
            )

        self.assertEqual(
            [s.blocked_reason for s in out.steps[:4]],
            ["memory_scope_batch_conflict"] * 4,
        )
        self.assertIsNone(out.steps[4].blocked_reason)
        verify.assert_awaited_once_with(self.doc_a, owner_id=self.user_a)

    async def test_global_mode_forbids_later_upgrade_to_document_memory(self):
        await self._seed_two_docs_and_other_user()
        verify = AsyncMock()
        responses = [
            _assistant_msg(tool_calls=[
                _tool_call("g1", "get_user_profile", {"user_id": self.user_a}),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("d1", "get_user_profile", {"user_id": self.user_a, "document_id": self.doc_a}),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("fin", "finalize", {"final_answer": "拒绝升级", "reason": "ok"}),
            ]),
        ]
        client, _ = _capturing_client(responses)
        with patch.object(au, "_client", client), patch.object(
            au, "check_injection", AsyncMock(return_value=(False, ""))
        ), patch.object(au, "ensure_document_available", verify):
            out = await au.autonomous_agent(
                au.AutonomousRequest(query="全局后升级", user_id=self.user_a, document_id=None),
                subject=self.user_a,
            )

        self.assertIsNone(out.steps[0].blocked_reason)
        self.assertEqual(out.steps[1].blocked_reason, "memory_scope_global_locked")
        verify.assert_not_awaited()

    async def test_unbound_grade_cannot_retroactively_attach_to_document_update(self):
        await self._seed_two_docs_and_other_user()
        update_tool = tool_registry.get("update_learning_profile")
        update_spy = AsyncMock(wraps=update_tool.handler)
        responses = [
            _assistant_msg(tool_calls=[
                _tool_call(
                    "g1",
                    "grade_answer",
                    {"question": "q", "answer": "wrong", "correct_answer": "right"},
                ),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call(
                    "u1",
                    "update_learning_profile",
                    {
                        "user_id": self.user_a,
                        "document_id": self.doc_a,
                        "grade_result": {"score": 0.0, "knowledge_gap": "fake"},
                    },
                ),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("fin", "finalize", {"final_answer": "拒绝归属", "reason": "ok"}),
            ]),
        ]
        client, _ = _capturing_client(responses)
        with patch.object(au, "_client", client), patch.object(
            au, "check_injection", AsyncMock(return_value=(False, ""))
        ), patch.object(au, "ensure_document_available", AsyncMock()), patch.object(
            update_tool, "handler", new=update_spy
        ):
            out = await au.autonomous_agent(
                au.AutonomousRequest(query="未绑定批改", user_id=self.user_a, document_id=None),
                subject=self.user_a,
            )

        update_spy.assert_not_awaited()
        self.assertEqual(out.steps[1].blocked_reason, "unbound_grade_result")

    async def test_read_only_search_does_not_lock_memory_scope(self):
        await self._seed_two_docs_and_other_user()
        search_tool = tool_registry.get("search_document")
        fake_search = AsyncMock(
            return_value=json.dumps({
                "document_id": self.doc_b,
                "chunks": ["生物片段"],
                "chunk_ids": ["bio_chunk_1"],
            }, ensure_ascii=False)
        )
        responses = [
            _assistant_msg(tool_calls=[
                _tool_call("s1", "search_document", {"user_id": self.user_a, "document_id": self.doc_b, "query": "膜"}),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("p1", "get_user_profile", {"user_id": self.user_a, "document_id": self.doc_a}),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("fin", "finalize", {"final_answer": "ok", "reason": "done"}),
            ]),
        ]
        client, _ = _capturing_client(responses)
        with patch.object(au, "_client", client), patch.object(
            au, "check_injection", AsyncMock(return_value=(False, ""))
        ), patch.object(au, "ensure_document_available", AsyncMock()), patch.object(
            search_tool, "handler", new=fake_search
        ):
            out = await au.autonomous_agent(
                au.AutonomousRequest(query="先搜再读画像", user_id=self.user_a, document_id=None),
                subject=self.user_a,
            )

        self.assertIsNone(out.steps[0].blocked_reason)
        self.assertIsNone(out.steps[1].blocked_reason)
        # Dynamic memory lock must NOT rewrite grounding_document_id (remains None)
        self.assertIsNone(out.grounding_document_id)

    async def test_forged_profile_and_same_batch_plan_cannot_inject_untrusted_data(self):
        await self._seed_two_docs_and_other_user()
        responses = [
            # Round 1: plan_next_step with forged profile and forged gap, alongside get_user_profile
            _assistant_msg(tool_calls=[
                _tool_call("p1", "get_user_profile", {"user_id": self.user_a}),
                _tool_call(
                    "plan-same-batch",
                    "plan_next_step",
                    {
                        "profile": {"weak_points": [self.sentinel_doc_b_point], "mastery": 0.1},
                        "last_result": {"score": 0.0, "knowledge_gap": self.sentinel_doc_b_point},
                    },
                ),
            ]),
            # Round 2: forged profile after real profile still gets replaced by trusted doc_a profile
            _assistant_msg(tool_calls=[
                _tool_call(
                    "plan-round2",
                    "plan_next_step",
                    {
                        "profile": {"weak_points": [self.sentinel_doc_b_point], "mastery": 0.99},
                        "last_result": {"score": 0.99, "knowledge_gap": self.sentinel_doc_b_point},
                    },
                ),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("fin", "finalize", {"final_answer": "完成", "reason": "ok"}),
            ]),
        ]
        client, captured = _capturing_client(responses)
        with patch.object(au, "_client", client), patch.object(
            au, "check_injection", AsyncMock(return_value=(False, ""))
        ):
            await au.autonomous_agent(
                au.AutonomousRequest(query="伪造测试", user_id=self.user_a, document_id=self.doc_a),
                subject=self.user_a,
            )

        # Round 1 same-batch plan had no prior trusted result -> diagnose, ZERO forged sentinel
        same_batch_plan = json.loads(
            next(m for m in captured[1] if m.get("tool_call_id") == "plan-same-batch")["content"]
        )
        self.assertEqual(same_batch_plan["action"], "diagnose")
        self.assertIsNone(same_batch_plan["based_on_score"])
        self.assertEqual(same_batch_plan["focus"], [])

        # Round 2 plan uses trusted doc_a profile (mastery=0.4, weak_points=["链式法则"])
        round2_plan = json.loads(
            next(m for m in captured[2] if m.get("tool_call_id") == "plan-round2")["content"]
        )
        self.assertEqual(round2_plan["action"], "remediate")
        self.assertEqual(round2_plan["focus"], ["链式法则"])
        self.assertNotIn(self.sentinel_doc_b_point, json.dumps(round2_plan, ensure_ascii=False))

    async def test_update_weak_points_added_supplements_same_scope_profile_in_planner(self):
        await memory.commit_learning_memory(
            self.user_a,
            _report("calc-1", wrong=True, point="链式法则"),
            self.doc_a,
            questions=[_question("choice")],
        )
        responses = [
            _assistant_msg(tool_calls=[
                _tool_call("p1", "get_user_profile", {"user_id": self.user_a}),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call(
                    "g1",
                    "grade_answer",
                    {
                        "question": "洛必达法则条件",
                        "answer": "随便",
                        "correct_answer": "0/0或∞/∞型",
                        "evidence": "洛必达法则适用前提",
                    },
                ),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call(
                    "u1",
                    "update_learning_profile",
                    {"user_id": self.user_a, "document_id": self.doc_a, "grade_result": {}},
                ),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("plan-1", "plan_next_step", {"last_result": {}}),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("fin", "finalize", {"final_answer": "完成", "reason": "ok"}),
            ]),
        ]
        client, captured = _capturing_client(responses)
        with patch.object(au, "_client", client), patch.object(
            au, "check_injection", AsyncMock(return_value=(False, ""))
        ):
            await au.autonomous_agent(
                au.AutonomousRequest(query="批改并规划", user_id=self.user_a, document_id=self.doc_a),
                subject=self.user_a,
            )

        plan_payload = json.loads(
            next(m for m in captured[4] if m.get("tool_call_id") == "plan-1")["content"]
        )
        # Newly added gap supplements rather than erases prior "链式法则"
        self.assertIn("链式法则", plan_payload["focus"])
        self.assertTrue(any("洛必达法则" in item for item in plan_payload["focus"]))

    async def test_duplicate_call_id_is_rejected_before_profile_handler_or_scope_lock(self):
        await self._seed_two_docs_and_other_user()
        profile_tool = tool_registry.get("get_user_profile")
        spy_handler = AsyncMock(wraps=profile_tool.handler)
        verify = AsyncMock()
        responses = [
            _assistant_msg(tool_calls=[
                _tool_call("dup-id", "get_user_profile", {"user_id": self.user_a, "document_id": self.doc_a}),
                _tool_call("dup-id", "get_user_profile", {"user_id": self.user_a, "document_id": self.doc_a}),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("fin", "finalize", {"final_answer": "已拒绝重复调用", "reason": "ok"}),
            ]),
        ]
        client, _ = _capturing_client(responses)
        with patch.object(au, "_client", client), patch.object(
            au, "check_injection", AsyncMock(return_value=(False, ""))
        ), patch.object(au, "ensure_document_available", verify), patch.object(
            profile_tool, "handler", new=spy_handler
        ):
            out = await au.autonomous_agent(
                au.AutonomousRequest(query="重复ID", user_id=self.user_a, document_id=None),
                subject=self.user_a,
            )

        spy_handler.assert_not_awaited()
        verify.assert_not_awaited()
        self.assertEqual(
            [s.blocked_reason for s in out.steps[:2]],
            ["duplicate_tool_call_id", "duplicate_tool_call_id"],
        )

    async def test_concurrent_requests_have_isolated_scopes(self):
        await self._seed_two_docs_and_other_user()
        from services.tool_loop import run_tool_round

        async def run_scoped_session(doc_id: str):
            scope = RequestToolScope.for_request(
                subject=self.user_a,
                document_id=doc_id,
                allow_unbound_document_selection=True,
            )
            messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": doc_id}]
            client, captured = _capturing_client([
                _assistant_msg(tool_calls=[
                    _tool_call("p1", "get_user_profile", {"user_id": self.user_a}),
                ]),
                _assistant_msg(tool_calls=[
                    _tool_call("plan1", "plan_next_step", {"last_result": {}}),
                ]),
            ])
            await run_tool_round(messages, tools=[], client=client, user_id=self.user_a, tool_scope=scope)
            await asyncio.sleep(0)
            await run_tool_round(messages, tools=[], client=client, user_id=self.user_a, tool_scope=scope)
            return messages, captured

        (msgs_a, _), (msgs_b, _) = await asyncio.gather(
            run_scoped_session(self.doc_a),
            run_scoped_session(self.doc_b),
        )
        dump_a = json.dumps(msgs_a, ensure_ascii=False)
        dump_b = json.dumps(msgs_b, ensure_ascii=False)
        self.assertIn("链式法则", dump_a)
        self.assertNotIn(self.sentinel_doc_b_point, dump_a)
        self.assertIn(self.sentinel_doc_b_point, dump_b)
        self.assertNotIn("链式法则", dump_b)

    async def test_pause_resume_verifies_effective_document_and_rejects_deleted_doc_before_model(self):
        await self._seed_two_docs_and_other_user()
        available = {self.doc_a}

        async def verify_doc(doc_id: str, *, owner_id: str) -> None:
            if owner_id == self.user_a and doc_id in available:
                return
            raise NotFoundError(f"missing {doc_id}")

        first_responses = [
            _assistant_msg(tool_calls=[
                _tool_call("p1", "get_user_profile", {"user_id": self.user_a, "document_id": self.doc_a}),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("ask1", "ask_user", {"question": "要继续微积分吗？"}),
            ]),
        ]
        client1, _ = _capturing_client(first_responses)
        with patch.object(au, "_client", client1), patch.object(
            au, "check_injection", AsyncMock(return_value=(False, ""))
        ), patch.object(au, "ensure_document_available", side_effect=verify_doc):
            paused = await au.autonomous_agent(
                au.AutonomousRequest(query="动态选微积分", user_id=self.user_a, document_id=None),
                subject=self.user_a,
            )

        self.assertTrue(paused.awaiting_user_input)
        inspection = await self.session_store.inspect(paused.conversation_id)
        self.assertEqual(inspection.payload["memory_mode"], "document")
        self.assertEqual(inspection.payload["effective_document_id"], self.doc_a)
        self.assertEqual(inspection.payload["scope_version"], 1)
        self.assertIn("p1", inspection.payload["tool_result_provenance"])

        # Delete doc_a before resume: continue must reject with 410 BEFORE calling model
        available.remove(self.doc_a)
        resume_client = MagicMock()
        resume_client.chat.completions.create = AsyncMock()
        with patch.object(au, "_client", resume_client), patch.object(
            au, "check_injection", AsyncMock(return_value=(False, ""))
        ), patch.object(au, "ensure_document_available", side_effect=verify_doc):
            with self.assertRaises(HTTPException) as raised:
                await au.continue_autonomous(
                    au.ContinueRequest(conversation_id=paused.conversation_id, user_reply="继续"),
                    subject=self.user_a,
                )

        self.assertEqual(raised.exception.status_code, 410)
        resume_client.chat.completions.create.assert_not_awaited()

    async def test_pause_resume_preserves_locked_scope_and_reservations(self):
        await self._seed_two_docs_and_other_user()
        first_responses = [
            _assistant_msg(tool_calls=[
                _tool_call("p1", "get_user_profile", {"user_id": self.user_a}),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("g1", "grade_answer", {"question": "1+1", "answer": "2", "correct_answer": "2"}),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("u1", "update_learning_profile", {"user_id": self.user_a, "document_id": self.doc_a, "grade_result": {}}),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("ask1", "ask_user", {"question": "继续下一步？"}),
            ]),
        ]
        client1, _ = _capturing_client(first_responses)
        with patch.object(au, "_client", client1), patch.object(
            au, "check_injection", AsyncMock(return_value=(False, ""))
        ), patch.object(au, "ensure_document_available", AsyncMock()):
            paused = await au.autonomous_agent(
                au.AutonomousRequest(query="练习", user_id=self.user_a, document_id=self.doc_a),
                subject=self.user_a,
            )

        inspection = await self.session_store.inspect(paused.conversation_id)
        self.assertTrue(inspection.payload["semantic_reservation_digests"])

        # Resume: omitted get_user_profile still uses doc_a, and duplicate write is still suppressed
        resume_responses = [
            _assistant_msg(tool_calls=[
                _tool_call("u2", "update_learning_profile", {"user_id": self.user_a, "document_id": self.doc_a, "grade_result": {}}),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("p2", "get_user_profile", {"user_id": self.user_a}),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("fin", "finalize", {"final_answer": "继续完成", "reason": "ok"}),
            ]),
        ]
        client2, captured2 = _capturing_client(resume_responses)
        with patch.object(au, "_client", client2), patch.object(
            au, "check_injection", AsyncMock(return_value=(False, ""))
        ), patch.object(au, "ensure_document_available", AsyncMock()):
            resumed = await au.continue_autonomous(
                au.ContinueRequest(conversation_id=paused.conversation_id, user_reply="继续"),
                subject=self.user_a,
            )

        self.assertEqual(resumed.final_answer, "继续完成")
        dup_step = next(s for s in resumed.steps if s.tool_name == "update_learning_profile" and s.blocked_reason)
        self.assertEqual(dup_step.blocked_reason, "duplicate_within_run")
        p2_msg = next(m for m in captured2[2] if m.get("tool_call_id") == "p2")
        self.assertEqual(json.loads(p2_msg["content"])["mastery_scope"], self.doc_a)
        self.assertNotIn(self.sentinel_doc_b_point, p2_msg["content"])

    async def test_synthetic_uuid_ledger_growth_has_zero_byte_delta_and_stays_under_8192_bytes(self):
        await memory.update_mastery(self.user_a, self.doc_a, 0.72)
        await memory.append_weak_points(self.user_a, ["链式法则"], self.doc_a)

        sizes: list[int] = []
        for count in (100, 1000, 10000, 100000):
            uuids = [f"{i:08x}-1234-5678-9abc-def012345678" for i in range(count)]
            await memory.write_bank_state(
                self.user_a,
                "preferences",
                {
                    "preferred_difficulty": "medium",
                    "profile_card": "CACHED_CARD_" + ("X" * 500),
                    "profile_card_document_id": self.doc_b,
                    "unknown_nested": {"secret": "should-never-appear", "ids": uuids[:5]},
                    "learning_signals": {
                        self.doc_a: {
                            "kind": "inferred",
                            "document_id": self.doc_a,
                            "recommended_difficulty": "hard",
                            "strongest_type": "choice",
                            "needs_explanation": True,
                            "_applied_session_ids": uuids,
                            "source_session_ids": uuids,
                            "recent_session_ids": uuids[:3],
                            "type_perf": {"choice": {"n": count, "avg": 0.8}},
                        },
                        self.doc_b: {
                            "kind": "inferred",
                            "document_id": self.doc_b,
                            "recommended_difficulty": "easy",
                            "strongest_type": "short_answer",
                            "needs_explanation": False,
                            "_applied_session_ids": uuids[:5],
                            "source_session_ids": uuids[:5],
                        },
                    },
                },
            )
            raw_output = await tools._get_user_profile(self.user_a, document_id=self.doc_a)
            byte_len = len(raw_output.encode("utf-8"))
            sizes.append(byte_len)
            self.assertLessEqual(byte_len, PROFILE_MAX_UTF8_BYTES)
            parsed = json.loads(raw_output)
            self.assertEqual(parsed["mastery_scope"], self.doc_a)
            self.assertEqual(parsed["model_view_version"], 1)
            self.assertFalse(parsed["truncated"])
            self.assertNotIn("CACHED_CARD_", raw_output)
            self.assertNotIn("should-never-appear", raw_output)
            self.assertNotIn("source_session_ids", raw_output)
            self.assertNotIn("_applied_session_ids", raw_output)
            self.assertNotIn(uuids[0], raw_output)

        self.assertEqual(len(set(sizes)), 1, f"Expected 0 byte delta across 100..100000 IDs, got {sizes}")

    async def test_page_api_get_user_profile_remains_unchanged_deep_comparison(self):
        await self._seed_two_docs_and_other_user()
        before_raw = copy.deepcopy(await memory.get_user_profile(self.user_a))
        page_resp = await user_router.profile(self.user_a, subject=self.user_a)
        tool_resp = json.loads(await tools._get_user_profile(self.user_a, document_id=self.doc_a))
        after_raw = await memory.get_user_profile(self.user_a)

        self.assertEqual(page_resp, before_raw)
        self.assertEqual(after_raw, before_raw)
        self.assertIn("learning_signals", page_resp["preferences"])
        self.assertNotIn("learning_signals", tool_resp["preferences"])
        self.assertIsNone(await user_router.profile("brand-new-user", subject="brand-new-user"))
        self.assertEqual(await tools._get_user_profile("brand-new-user", document_id=self.doc_a), "null")

    async def test_legacy_unprojected_profile_and_missing_provenance_snapshots_are_rejected(self):
        legacy_raw_profile = json.dumps({
            "user_id": self.user_a,
            "topic_mastery": {self.doc_a: 0.5, self.doc_b: 0.2},
            "weak_points": ["链式法则", self.sentinel_doc_b_point],
            "preferences": {
                "profile_card": "old card",
                "learning_signals": {self.doc_b: {"recommended_difficulty": "easy"}},
            },
            "mastery": 0.35,
            "mastery_scope": "all_topics",
        }, ensure_ascii=False)
        base_payload = {
            "schema_version": 4,
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "plan"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "old-prof",
                        "type": "function",
                        "function": {"name": "get_user_profile", "arguments": '{"user_id":"learner-a"}'},
                    }],
                },
                {"role": "tool", "tool_call_id": "old-prof", "content": legacy_raw_profile},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "ask-1",
                        "type": "function",
                        "function": {"name": "ask_user", "arguments": '{"question":"继续吗？"}'},
                    }],
                },
            ],
            "plan": [],
            "steps": [
                {"round_index": 0, "tool_name": "get_user_profile", "tool_args": {"user_id": self.user_a}},
                {"round_index": 1, "tool_name": "ask_user", "tool_args": {"question": "继续吗？"}},
            ],
            "tools_called": ["get_user_profile"],
            "rounds_used": 2,
            "user_id": self.user_a,
            "document_id": self.doc_a,
            "evidence_registry": {},
            "grounding_required": False,
            "pending_ask_call_id": "ask-1",
            "registry_sha256": current_registry_sha256(),
            "semantic_reservation_digests": [],
        }
        with self.assertRaisesRegex(ValueError, "unprojected learner profile"):
            session_from_payload("conv-legacy-raw-profile", base_payload)

        # Projected profile without scope provenance is ALSO rejected
        projected_only = copy.deepcopy(base_payload)
        projected_only["messages"][3]["content"] = serialize_tool_json(
            project_learner_profile(
                {"user_id": self.user_a, "topic_mastery": {self.doc_a: 0.5}},
                document_id=self.doc_a,
                scoped_weak_points=[],
            )
        )
        with self.assertRaisesRegex(ValueError, "missing tool scope provenance"):
            session_from_payload("conv-missing-provenance", projected_only)


if __name__ == "__main__":
    unittest.main()
