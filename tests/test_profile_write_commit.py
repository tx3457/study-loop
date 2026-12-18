"""Stage B1 tests: single-question profile writes must never confirm success on failed local persistence."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient
from langgraph.store.memory import InMemoryStore

import main
import routers.autonomous as au
import routers.chat as chat_router
import services.memory as memory
import services.tool_registry as registry_module
import services.tools as tools
from models.chat import ToolChatRequest
from services.autonomous_sessions import AutonomousSessionStore
from services.idempotency import IdempotencyConflictError, IdempotencyStore
from services.tool_registry import SideEffectAmbiguousError, tool_registry
from services.tool_scope import (
    TrustedToolGradeContext,
    canonical_grade_digest,
    trusted_tool_grade_context,
)
from services.vectorstore import DEFAULT_DOCUMENT_OWNER


def _trusted_ctx(
    user_id: str,
    document_id: str,
    grade_result: dict,
    *,
    event_id: str,
    observed_at: str = "2026-12-10T10:00:00",
) -> TrustedToolGradeContext:
    return TrustedToolGradeContext(
        event_id=event_id,
        subject=user_id,
        document_id=document_id,
        logical_session_id="ls_b1_test",
        grade_call_id="g1",
        grade_digest=canonical_grade_digest(grade_result),
        observed_at=observed_at,
    )


def _tool_call(call_id: str, name: str, arguments: dict):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(
            name=name,
            arguments=json.dumps(arguments, ensure_ascii=False),
        ),
    )


def _assistant_msg(content: str | None = None, tool_calls: list | None = None):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=tool_calls)
            )
        ]
    )


def _mock_client(responses: list):
    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=responses)
    return client


class TestProfileWriteCommit(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.store_patch = patch.object(memory, "store", InMemoryStore())
        self.store_patch.start()
        self.addCleanup(self.store_patch.stop)

        self.original_audit = list(tool_registry._audit_log)
        self.addCleanup(self._restore_audit)

        self.original_session_store = au.autonomous_sessions
        au.autonomous_sessions = AutonomousSessionStore(
            sqlite_path=str(Path(self.temp_dir.name) / "sessions.sqlite3")
        )
        self.addCleanup(setattr, au, "autonomous_sessions", self.original_session_store)

    def _restore_audit(self):
        tool_registry._audit_log[:] = self.original_audit

    async def test_handler_raises_when_local_snapshot_returns_false(self):
        grade = {"score": 0.5, "knowledge_gap": "导数"}
        ctx = _trusted_ctx("u-local-false", "doc-1", grade, event_id="tge_b1_local_false")
        with patch.object(memory, "DATABASE_URL", None), patch.object(
            tools, "persist_memory_snapshot", AsyncMock(return_value=False)
        ) as persist:
            with trusted_tool_grade_context(ctx), self.assertRaisesRegex(
                RuntimeError, "snapshot was not persisted"
            ):
                await tools._update_learning_profile("u-local-false", "doc-1", grade)
        persist.assert_awaited_once_with()

    async def test_handler_propagates_persist_exception_and_cancellation(self):
        grade = {"score": 0.5}
        with patch.object(memory, "DATABASE_URL", None), patch.object(
            tools, "persist_memory_snapshot", AsyncMock(side_effect=OSError("disk full"))
        ):
            with trusted_tool_grade_context(
                _trusted_ctx("u-local-err", "doc-1", grade, event_id="tge_b1_local_err")
            ), self.assertRaises(OSError):
                await tools._update_learning_profile("u-local-err", "doc-1", grade)

        with patch.object(memory, "DATABASE_URL", None), patch.object(
            tools, "persist_memory_snapshot", AsyncMock(side_effect=asyncio.CancelledError)
        ):
            with trusted_tool_grade_context(
                _trusted_ctx("u-local-cancel", "doc-1", grade, event_id="tge_b1_local_cancel")
            ), self.assertRaises(asyncio.CancelledError):
                await tools._update_learning_profile("u-local-cancel", "doc-1", grade)

    async def test_handler_succeeds_in_postgres_mode_when_local_snapshot_is_noop_false(self):
        grade = {"score": 0.8, "knowledge_gap": "积分"}
        ctx = _trusted_ctx("u-pg", "doc-1", grade, event_id="tge_b1_pg")

        def run_unlocked(_user_id, _dsn, fn):
            return fn()

        with patch.object(memory, "DATABASE_URL", "postgresql://test-only"), patch.object(
            memory, "_run_with_postgres_session_archive_lock", side_effect=run_unlocked
        ), patch.object(
            tools, "persist_memory_snapshot", AsyncMock(return_value=False)
        ) as persist:
            with trusted_tool_grade_context(ctx):
                raw = await tools._update_learning_profile("u-pg", "doc-1", grade)

        data = json.loads(raw)
        self.assertEqual(data["mastery"], 0.8)
        self.assertEqual(data["weak_points_added"], ["积分"])
        self.assertEqual(data["event_id"], "tge_b1_pg")
        self.assertEqual(await memory.get_mastery("u-pg", "doc-1"), 0.8)
        self.assertEqual(await memory.get_weak_points("u-pg", "doc-1"), ["积分"])
        persist.assert_awaited_once_with()

    async def test_registry_turns_local_snapshot_false_into_ambiguous_with_zero_retries(self):
        run_id = "b1-registry-ambiguous"
        grade = {"question": "q1", "score": 0.4, "knowledge_gap": "链式法则"}
        ctx = _trusted_ctx("u", "doc-1", grade, event_id="tge_b1_reg_ambiguous")
        real_update_mastery = memory._update_mastery_sync
        mastery_spy = MagicMock(side_effect=real_update_mastery)
        try:
            with patch.object(memory, "DATABASE_URL", None), patch.object(
                memory, "_update_mastery_sync", mastery_spy
            ), patch.object(
                tools, "persist_memory_snapshot", AsyncMock(return_value=False)
            ):
                with self.assertRaises(SideEffectAmbiguousError):
                    await tool_registry.invoke(
                        "update_learning_profile",
                        {
                            "user_id": "u",
                            "document_id": "doc-1",
                            "grade_result": grade,
                        },
                        run_id=run_id,
                        user_id="u",
                        execution_context=ctx,
                    )

            # Non-idempotent write must NEVER be automatically retried
            self.assertEqual(mastery_spy.call_count, 1)
            self.assertTrue(tool_registry.has_effect_attempt(run_id))
            records = tool_registry.get_audit(run_id=run_id, tool_name="update_learning_profile")
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].status, "ambiguous")
            self.assertEqual(records[0].retry_attempts, 1)
        finally:
            tool_registry.clear_run_policy_state(run_id)

    async def test_chat_and_autonomous_outer_boundaries_return_409_and_block_same_receipt_retry(self):
        receipt_store = IdempotencyStore(
            sqlite_path=str(Path(self.temp_dir.name) / "receipts.sqlite3")
        )
        mastery_calls = []
        real_update_mastery = memory._update_mastery_sync

        def record_mastery(user_id, doc_id, score, **kwargs):
            mastery_calls.append((user_id, doc_id, score))
            return real_update_mastery(user_id, doc_id, score, **kwargs)

        # 1. /chat/tools outer boundary (direct endpoint + receipt)
        chat_key = "b1-chat-persist-fail-key"
        chat_client = _mock_client([
            _assistant_msg(tool_calls=[
                _tool_call(
                    "g1",
                    "grade_answer",
                    {"question": "q1", "answer": "2", "correct_answer": "2"},
                )
            ]),
            _assistant_msg(tool_calls=[
                _tool_call(
                    "w1",
                    "update_learning_profile",
                    {
                        "user_id": "u",
                        "document_id": "doc-1",
                        "grade_result": {},
                    },
                )
            ]),
            _assistant_msg(content="不应到达成功回复"),
        ])
        with patch.object(memory, "DATABASE_URL", None), patch.object(
            chat_router, "_client", chat_client
        ), patch.object(
            chat_router, "check_injection", AsyncMock(return_value=(False, ""))
        ), patch.object(
            chat_router, "request_idempotency", receipt_store
        ), patch.object(
            registry_module, "request_idempotency", receipt_store
        ), patch.object(
            memory, "_update_mastery_sync", side_effect=record_mastery
        ), patch.object(
            tools, "persist_memory_snapshot", AsyncMock(return_value=False)
        ):
            req = ToolChatRequest(message="记录成绩", user_id="u", document_id="doc-1")
            with self.assertRaises(SideEffectAmbiguousError):
                await chat_router.chat_with_tools(req, idempotency_key=chat_key, subject="u")
            with self.assertRaises(IdempotencyConflictError) as retry_exc:
                await chat_router.chat_with_tools(req, idempotency_key=chat_key, subject="u")

        self.assertEqual(retry_exc.exception.reason, "ambiguous")
        self.assertEqual(len(mastery_calls), 1)
        self.assertEqual(chat_client.chat.completions.create.await_count, 2)

        # 2. /agent/autonomous HTTP boundary via TestClient (409 side_effect_ambiguous, retry 409 idempotency_conflict)
        auto_key = "b1-auto-persist-fail-key"
        auto_client = _mock_client([
            _assistant_msg(tool_calls=[
                _tool_call(
                    "g1",
                    "grade_answer",
                    {"question": "1+1", "answer": "2", "correct_answer": "2"},
                )
            ]),
            _assistant_msg(tool_calls=[
                _tool_call(
                    "w1",
                    "update_learning_profile",
                    {"user_id": DEFAULT_DOCUMENT_OWNER, "document_id": "doc-1", "grade_result": {}},
                )
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("f1", "finalize", {"final_answer": "不应发布", "reason": "ok"})
            ]),
        ])
        with patch.object(memory, "DATABASE_URL", None), patch.object(
            au, "_client", auto_client
        ), patch.object(
            au, "check_injection", AsyncMock(return_value=(False, ""))
        ), patch.object(
            au, "request_idempotency", receipt_store
        ), patch.object(
            registry_module, "request_idempotency", receipt_store
        ), patch.object(
            memory, "_update_mastery_sync", side_effect=record_mastery
        ), patch.object(
            tools, "persist_memory_snapshot", AsyncMock(return_value=False)
        ), patch.object(
            main, "_load_memory_snapshot", AsyncMock()
        ), patch.object(
            main, "_save_memory_snapshot", AsyncMock()
        ), patch.object(
            main, "_connect_mcp_live_servers", AsyncMock()
        ), patch.object(
            main, "_cleanup_mcp_live_servers", AsyncMock()
        ):
            with TestClient(main.app) as http_client:
                first_resp = http_client.post(
                    "/agent/autonomous",
                    json={"query": "批改并保存", "user_id": DEFAULT_DOCUMENT_OWNER, "document_id": "doc-1"},
                    headers={"Idempotency-Key": auto_key},
                )
                second_resp = http_client.post(
                    "/agent/autonomous",
                    json={"query": "批改并保存", "user_id": DEFAULT_DOCUMENT_OWNER, "document_id": "doc-1"},
                    headers={"Idempotency-Key": auto_key},
                )

        self.assertEqual(first_resp.status_code, 409)
        self.assertEqual(first_resp.json()["code"], "side_effect_ambiguous")
        self.assertEqual(second_resp.status_code, 409)
        self.assertEqual(second_resp.json()["code"], "idempotency_conflict")
        self.assertEqual(second_resp.json()["reason"], "ambiguous")
        self.assertEqual(len(mastery_calls), 2)

    async def test_cancellation_after_memory_write_propagates_through_router_without_success(self):
        receipt_store = IdempotencyStore(
            sqlite_path=str(Path(self.temp_dir.name) / "cancel-receipts.sqlite3")
        )
        key = "b1-cancel-after-write-key"
        client = _mock_client([
            _assistant_msg(tool_calls=[
                _tool_call(
                    "g1",
                    "grade_answer",
                    {"question": "q1", "answer": "a", "correct_answer": "a"},
                )
            ]),
            _assistant_msg(tool_calls=[
                _tool_call(
                    "w1",
                    "update_learning_profile",
                    {
                        "user_id": "u",
                        "document_id": "doc-1",
                        "grade_result": {},
                    },
                )
            ]),
        ])
        with patch.object(memory, "DATABASE_URL", None), patch.object(
            chat_router, "_client", client
        ), patch.object(
            chat_router, "check_injection", AsyncMock(return_value=(False, ""))
        ), patch.object(
            chat_router, "request_idempotency", receipt_store
        ), patch.object(
            registry_module, "request_idempotency", receipt_store
        ), patch.object(
            tools, "persist_memory_snapshot", AsyncMock(side_effect=asyncio.CancelledError)
        ):
            req = ToolChatRequest(message="记录成绩", user_id="u", document_id="doc-1")
            with self.assertRaises(asyncio.CancelledError):
                await chat_router.chat_with_tools(req, idempotency_key=key, subject="u")
            with self.assertRaises(IdempotencyConflictError) as retry_exc:
                await chat_router.chat_with_tools(req, idempotency_key=key, subject="u")

        self.assertEqual(retry_exc.exception.reason, "ambiguous")

    async def test_different_questions_same_score_still_write_separately_when_persist_succeeds(self):
        run_id = "b1-two-questions-same-score"
        grade1 = {
            "question": "题目一",
            "user_answer": "A",
            "correct_answer": "A",
            "score": 1.0,
        }
        grade2 = {
            "question": "题目二",
            "user_answer": "B",
            "correct_answer": "B",
            "score": 1.0,
        }
        try:
            with patch.object(memory, "DATABASE_URL", None), patch.object(
                tools, "persist_memory_snapshot", AsyncMock(return_value=True)
            ) as persist:
                r1 = await tool_registry.invoke(
                    "update_learning_profile",
                    {
                        "user_id": "u-sep",
                        "document_id": "doc-1",
                        "grade_result": grade1,
                    },
                    run_id=run_id,
                    user_id="u-sep",
                    execution_context=_trusted_ctx(
                        "u-sep", "doc-1", grade1, event_id="tge_b1_sep_1"
                    ),
                )
                r2 = await tool_registry.invoke(
                    "update_learning_profile",
                    {
                        "user_id": "u-sep",
                        "document_id": "doc-1",
                        "grade_result": grade2,
                    },
                    run_id=run_id,
                    user_id="u-sep",
                    execution_context=_trusted_ctx(
                        "u-sep", "doc-1", grade2, event_id="tge_b1_sep_2"
                    ),
                )

            self.assertEqual(json.loads(r1)["mastery"], 1.0)
            self.assertEqual(json.loads(r2)["mastery"], 1.0)
            self.assertEqual(persist.await_count, 2)
        finally:
            tool_registry.clear_run_policy_state(run_id)


if __name__ == "__main__":
    unittest.main()
