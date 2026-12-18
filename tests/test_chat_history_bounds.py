"""Stage E2 contract tests for /chat/history: durability, bounds, replay, summary isolation, and HTTP codes."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

import main
import routers.chat as chat
import services.compression as comp
import services.llm as llm
from models.chat import HistoryRequest
from services.chat_history import ChatHistoryStore


class TestChatHistoryEndpointE2(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.db_path = str(Path(self.temp_dir.name) / "chat_history.sqlite3")
        self.original_store = chat.chat_history_store
        chat.chat_history_store = ChatHistoryStore(sqlite_path=self.db_path)
        self.addCleanup(setattr, chat, "chat_history_store", self.original_store)

    async def test_accumulates_durably_preserves_string_response_and_replays_idempotency_key(self):
        fake_llm = AsyncMock(side_effect=["第一答", "第二答"])
        with patch.object(chat, "chat_history", fake_llm):
            r1 = await chat.llm_service_history(
                HistoryRequest(conversation_id="conv-durable", message="第一问"),
                idempotency_key="chat-idem-00001",
                subject="alice",
            )
            # Exact same key + same body replays persisted reply without calling model again
            r1_replay = await chat.llm_service_history(
                HistoryRequest(conversation_id="conv-durable", message="第一问"),
                idempotency_key="chat-idem-00001",
                subject="alice",
            )
            r2 = await chat.llm_service_history(
                HistoryRequest(conversation_id="conv-durable", message="第二问"),
                idempotency_key="chat-idem-00002",
                subject="alice",
            )

        self.assertIsInstance(r1, str)
        self.assertEqual(r1, "第一答")
        self.assertEqual(r1_replay, "第一答")
        self.assertEqual(r2, "第二答")
        self.assertEqual(fake_llm.await_count, 2)

        # Persisted raw turns survive store recreation
        restarted = ChatHistoryStore(sqlite_path=self.db_path)
        raw = await restarted.read_raw("alice", "conv-durable")
        self.assertEqual(raw.total_turns, 2)
        self.assertEqual([t.user_message for t in raw.turns], ["第一问", "第二问"])
        self.assertEqual([t.assistant_message for t in raw.turns], ["第一答", "第二答"])

    async def test_model_failure_and_cancellation_leave_zero_orphan_turns(self):
        with patch.object(chat, "chat_history", AsyncMock(side_effect=RuntimeError("boom"))):
            with self.assertRaises(RuntimeError):
                await chat.llm_service_history(
                    HistoryRequest(conversation_id="conv-err", message="失败问"),
                    idempotency_key="chat-fail-00001",
                    subject="alice",
                )

        with patch.object(chat, "chat_history", AsyncMock(side_effect=asyncio.CancelledError())):
            with self.assertRaises(asyncio.CancelledError):
                await chat.llm_service_history(
                    HistoryRequest(conversation_id="conv-err", message="取消问"),
                    idempotency_key="chat-cancel-001",
                    subject="alice",
                )

        raw = await chat.chat_history_store.read_raw("alice", "conv-err")
        self.assertEqual(raw.total_turns, 0)

    async def test_summary_failure_keeps_committed_raw_turns_and_returns_reply(self):
        with (
            patch.object(chat, "chat_history", AsyncMock(side_effect=["a1", "a2", "a3"])),
            patch.object(chat, "COMPRESS_THRESHOLD", 2),
            patch.object(comp, "summarize_chat_prefix", AsyncMock(side_effect=RuntimeError("sum failed"))),
        ):
            r1 = await chat.llm_service_history(
                HistoryRequest(conversation_id="conv-sumfail", message="q1"),
                subject="alice",
            )
            r2 = await chat.llm_service_history(
                HistoryRequest(conversation_id="conv-sumfail", message="q2"),
                subject="alice",
            )
            r3 = await chat.llm_service_history(
                HistoryRequest(conversation_id="conv-sumfail", message="q3"),
                subject="alice",
            )

        self.assertEqual((r1, r2, r3), ("a1", "a2", "a3"))
        raw = await chat.chat_history_store.read_raw("alice", "conv-sumfail")
        self.assertEqual(raw.total_turns, 3)

    async def test_pre_model_summary_runs_at_most_once_and_excludes_uncommitted_current_message(self):
        # Seed 2 large committed turns so raw history + new question exceeds 8k input hard budget
        for idx in (1, 2):
            with patch.object(chat, "chat_history", AsyncMock(return_value="旧回答" * 400)):
                await chat.llm_service_history(
                    HistoryRequest(conversation_id="conv-pre", message=f"旧问题{idx} " + ("背景" * 400)),
                    subject="alice",
                )

        captured_summary_turns: list[int] = []
        captured_main_messages: list[list[dict]] = []

        async def fake_summarize(turns, **kwargs):
            captured_summary_turns.append(len(turns))
            # Ensure uncommitted turn 3 is NOT included in summary input!
            for t in turns:
                self.assertNotIn("本次最新问题", t.user_message)
            from services.chat_history import compute_raw_prefix_digest

            return (
                comp.CompressionResult(summary="前两轮精炼摘要", key_points=["核心要点"]),
                turns[-1].turn_index,
                compute_raw_prefix_digest(turns),
            )

        async def fake_main(messages, **kwargs):
            captured_main_messages.append(messages)
            return "新回答"

        enforce_env = {
            "CONTEXT_CONTROL_MODE": "enforce",
            "LLM_API_KEY": "sk-test",
            "LLM_BASE_URL": "https://provider.test/v1",
            "LLM_MODEL": "m-8k",
            "LLM_CONTEXT_WINDOW_TOKENS": "8192",
        }
        with (
            patch.dict("os.environ", enforce_env),
            patch.object(llm, "model", "m-8k"),
            patch.object(comp, "summarize_chat_prefix", side_effect=fake_summarize),
            patch.object(chat, "chat_history", side_effect=fake_main),
        ):
            reply = await chat.llm_service_history(
                HistoryRequest(conversation_id="conv-pre", message="本次最新问题：请继续"),
                subject="alice",
            )

        self.assertEqual(reply, "新回答")
        self.assertEqual(len(captured_summary_turns), 1)  # At most 1 summary call per request!
        self.assertEqual(captured_summary_turns[0], 2)
        sent = captured_main_messages[0]
        self.assertEqual(sent[0]["role"], "user")
        self.assertIn("前两轮精炼摘要", sent[0]["content"])
        self.assertEqual(sent[-1], {"role": "user", "content": "本次最新问题：请继续"})

    def test_http_validation_bounds_idempotency_errors_and_413(self):
        with (
            patch.object(main, "_load_memory_snapshot", AsyncMock()),
            patch.object(main, "_save_memory_snapshot", AsyncMock()),
            patch.object(main, "_connect_mcp_live_servers", AsyncMock()),
            patch.object(main, "_cleanup_mcp_live_servers", AsyncMock()),
        ):
            with TestClient(main.app, raise_server_exceptions=False) as http_client:
                # 1. Message > 16000 chars -> 422
                r_long = http_client.post(
                    "/chat/history",
                    json={"conversation_id": "c1", "message": "a" * 16001},
                )
                self.assertEqual(r_long.status_code, 422)

                # 2. conversation_id > 128 chars or empty -> 422
                r_bad_cid = http_client.post(
                    "/chat/history",
                    json={"conversation_id": "x" * 129, "message": "hi"},
                )
                self.assertEqual(r_bad_cid.status_code, 422)

                # 3. Malformed Idempotency-Key -> 400 invalid_idempotency_key
                r_bad_key = http_client.post(
                    "/chat/history",
                    json={"conversation_id": "c1", "message": "hi"},
                    headers={"Idempotency-Key": "short"},
                )
                self.assertEqual(r_bad_key.status_code, 400)
                self.assertEqual(r_bad_key.json()["code"], "invalid_idempotency_key")

                # 4. Same Idempotency-Key with different body -> 409 idempotency_conflict
                with patch.object(chat, "chat_history", AsyncMock(return_value="ok")):
                    r_ok = http_client.post(
                        "/chat/history",
                        json={"conversation_id": "c-http", "message": "body A"},
                        headers={"Idempotency-Key": "http-chat-key-01"},
                    )
                    self.assertEqual(r_ok.status_code, 200)
                    self.assertEqual(r_ok.json(), "ok")

                    r_conflict = http_client.post(
                        "/chat/history",
                        json={"conversation_id": "c-http", "message": "body B"},
                        headers={"Idempotency-Key": "http-chat-key-01"},
                    )
                    self.assertEqual(r_conflict.status_code, 409)
                    self.assertEqual(r_conflict.json()["code"], "idempotency_conflict")

                # 5. Single oversized message under enforce budget -> 413 context_budget_exceeded, 0 provider calls
                fake_client = MagicMock()
                fake_client.chat.completions.create = AsyncMock()
                small_env = {
                    "CONTEXT_CONTROL_MODE": "enforce",
                    "LLM_API_KEY": "sk-test",
                    "LLM_BASE_URL": "https://provider.test/v1",
                    "LLM_MODEL": "m-8k",
                    "LLM_CONTEXT_WINDOW_TOKENS": "8192",
                }
                with (
                    patch.dict("os.environ", small_env),
                    patch.object(llm, "model", "m-8k"),
                    patch.object(llm, "_client", fake_client),
                ):
                    r_413 = http_client.post(
                        "/chat/history",
                        json={"conversation_id": "c-413", "message": "超长单条消息" * 1000},
                    )
                self.assertEqual(r_413.status_code, 413)
                self.assertEqual(r_413.json()["code"], "context_budget_exceeded")
                fake_client.chat.completions.create.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
