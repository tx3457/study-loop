"""Stage E2 contract tests for /chat/history: durability, bounds, replay, summary isolation, and HTTP codes."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

import main
import routers.chat as chat
import services.compression as comp
import services.llm as llm
from models.chat import HistoryRequest
from services.chat_history import ChatHistoryConflictError, ChatHistoryStore
from services.vectorstore import DEFAULT_DOCUMENT_OWNER


class _ManualClock:
    def __init__(self, start: float = 1_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _completion(
    content: object = "有效回答",
    *,
    finish_reason: str | None = "stop",
    refusal: str | None = None,
):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(
                    content=content,
                    refusal=refusal,
                    tool_calls=None,
                ),
            )
        ],
        usage=SimpleNamespace(prompt_tokens=30, completion_tokens=10, total_tokens=40),
    )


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

    def test_invalid_model_outputs_rejected_across_off_shadow_enforce_and_same_key_recovers(self):
        mode_envs = {
            "off": {
                "CONTEXT_CONTROL_MODE": "off",
                "LLM_API_KEY": "sk-test",
                "LLM_BASE_URL": "https://provider.test/v1",
                "LLM_MODEL": "m-32k",
            },
            "shadow": {
                "CONTEXT_CONTROL_MODE": "shadow",
                "LLM_API_KEY": "sk-test",
                "LLM_BASE_URL": "https://provider.test/v1",
                "LLM_MODEL": "m-32k",
                "LLM_CONTEXT_WINDOW_TOKENS": "32768",
            },
            "enforce": {
                "CONTEXT_CONTROL_MODE": "enforce",
                "LLM_API_KEY": "sk-test",
                "LLM_BASE_URL": "https://provider.test/v1",
                "LLM_MODEL": "m-32k",
                "LLM_CONTEXT_WINDOW_TOKENS": "32768",
            },
        }
        invalid_cases = [
            ("none", _completion(None), None, 2),
            ("empty", _completion(""), None, 2),
            ("whitespace", _completion("   \n\t  "), None, 2),
            ("truncated", _completion("半截输出", finish_reason="length"), "model_output_truncated", 1),
            ("refusal", _completion(None, refusal="拒绝回答"), None, 1),
            ("content_filter", _completion(None, finish_reason="content_filter"), None, 1),
        ]

        with (
            patch.object(main, "_load_memory_snapshot", AsyncMock()),
            patch.object(main, "_save_memory_snapshot", AsyncMock()),
            patch.object(main, "_connect_mcp_live_servers", AsyncMock()),
            patch.object(main, "_cleanup_mcp_live_servers", AsyncMock()),
        ):
            with TestClient(main.app, raise_server_exceptions=False) as http_client:
                for mode, env in mode_envs.items():
                    for case_name, bad_payload, expected_code, expected_calls in invalid_cases:
                        with self.subTest(mode=mode, case=case_name):
                            conv_id = f"conv-{mode}-{case_name}"
                            idem_key = f"r6-{mode}-{case_name}-0001"

                            bad_client = MagicMock()
                            bad_client.base_url = "https://provider.test/v1"
                            bad_client.chat.completions.create = AsyncMock(
                                return_value=bad_payload
                            )
                            with (
                                patch.dict("os.environ", env),
                                patch.object(llm, "model", "m-32k"),
                                patch.object(llm, "_client", bad_client),
                            ):
                                r_bad = http_client.post(
                                    "/chat/history",
                                    json={"conversation_id": conv_id, "message": "请解释链式法则"},
                                    headers={"Idempotency-Key": idem_key},
                                )
                            self.assertEqual(r_bad.status_code, 503)
                            if expected_code is not None:
                                self.assertEqual(r_bad.json()["code"], expected_code)
                            self.assertEqual(
                                bad_client.chat.completions.create.await_count,
                                expected_calls,
                            )
                            raw_after_bad = asyncio.run(
                                chat.chat_history_store.read_raw(
                                    DEFAULT_DOCUMENT_OWNER, conv_id
                                )
                            )
                            self.assertEqual(raw_after_bad.total_turns, 0)

                            # Once provider recovers, retrying the exact same Idempotency-Key
                            # succeeds, preserves original text verbatim, and replays cleanly.
                            expected_reply = f"  [{mode}:{case_name}] 完整回答\n第二行  "
                            ok_client = MagicMock()
                            ok_client.base_url = "https://provider.test/v1"
                            ok_client.chat.completions.create = AsyncMock(
                                return_value=_completion(expected_reply)
                            )
                            with (
                                patch.dict("os.environ", env),
                                patch.object(llm, "model", "m-32k"),
                                patch.object(llm, "_client", ok_client),
                            ):
                                r_ok = http_client.post(
                                    "/chat/history",
                                    json={"conversation_id": conv_id, "message": "请解释链式法则"},
                                    headers={"Idempotency-Key": idem_key},
                                )
                                r_replay = http_client.post(
                                    "/chat/history",
                                    json={"conversation_id": conv_id, "message": "请解释链式法则"},
                                    headers={"Idempotency-Key": idem_key},
                                )
                            self.assertEqual(r_ok.status_code, 200)
                            self.assertEqual(r_ok.json(), expected_reply)
                            self.assertEqual(r_replay.status_code, 200)
                            self.assertEqual(r_replay.json(), expected_reply)
                            self.assertEqual(
                                ok_client.chat.completions.create.await_count, 1
                            )
                            raw_after_ok = asyncio.run(
                                chat.chat_history_store.read_raw(
                                    DEFAULT_DOCUMENT_OWNER, conv_id
                                )
                            )
                            self.assertEqual(raw_after_ok.total_turns, 1)
                            self.assertEqual(
                                raw_after_ok.turns[0].assistant_message, expected_reply
                            )

    def test_router_pre_commit_guard_rejects_empty_or_blank_even_when_chat_history_patched(self):
        with (
            patch.object(main, "_load_memory_snapshot", AsyncMock()),
            patch.object(main, "_save_memory_snapshot", AsyncMock()),
            patch.object(main, "_connect_mcp_live_servers", AsyncMock()),
            patch.object(main, "_cleanup_mcp_live_servers", AsyncMock()),
        ):
            with TestClient(main.app, raise_server_exceptions=False) as http_client:
                conv_id = "conv-router-guard"
                idem_key = "r6-router-guard-001"
                for bad_value in (None, "", "   \n\t "):
                    with patch.object(chat, "chat_history", AsyncMock(return_value=bad_value)):
                        resp = http_client.post(
                            "/chat/history",
                            json={"conversation_id": conv_id, "message": "hello"},
                            headers={"Idempotency-Key": idem_key},
                        )
                    self.assertEqual(resp.status_code, 503)

                raw_bad = asyncio.run(
                    chat.chat_history_store.read_raw(DEFAULT_DOCUMENT_OWNER, conv_id)
                )
                self.assertEqual(raw_bad.total_turns, 0)

                preserved = "  保留原文前后空白\n第二行  "
                ok_mock = AsyncMock(return_value=preserved)
                with patch.object(chat, "chat_history", ok_mock):
                    r_ok = http_client.post(
                        "/chat/history",
                        json={"conversation_id": conv_id, "message": "hello"},
                        headers={"Idempotency-Key": idem_key},
                    )
                    r_replay = http_client.post(
                        "/chat/history",
                        json={"conversation_id": conv_id, "message": "hello"},
                        headers={"Idempotency-Key": idem_key},
                    )
                self.assertEqual(r_ok.status_code, 200)
                self.assertEqual(r_ok.json(), preserved)
                self.assertEqual(r_replay.status_code, 200)
                self.assertEqual(r_replay.json(), preserved)
                self.assertEqual(ok_mock.await_count, 1)

    async def test_slow_summary_storage_and_generation_renews_lease_commits_once_and_replays(self):
        clock = _ManualClock(1_000.0)
        store = ChatHistoryStore(
            sqlite_path=str(Path(self.temp_dir.name) / "slow_lease.sqlite3"),
            lease_seconds=120.0,
            clock=clock,
        )
        chat.chat_history_store = store

        # Seed 2 large committed turns so the 3rd request triggers pre-model summary under enforce.
        for idx in (1, 2):
            with patch.object(chat, "chat_history", AsyncMock(return_value="旧回答" * 400)):
                await chat.llm_service_history(
                    HistoryRequest(
                        conversation_id="conv-slow-lease",
                        message=f"旧问题{idx} " + ("背景" * 400),
                    ),
                    subject="alice",
                )

        clock.now = 2_000.0
        renew_calls = 0
        orig_renew = store.renew_turn

        async def spy_renew(claim):
            nonlocal renew_calls
            renew_calls += 1
            return await orig_renew(claim)

        orig_put_cp = store.put_summary_checkpoint

        async def slow_put_cp(**kwargs):
            clock.advance(1.5)
            return await orig_put_cp(**kwargs)

        async def slow_summarize(turns, **kwargs):
            clock.advance(59.5)
            from services.chat_history import advance_prefix_chain_digest

            return (
                comp.CompressionResult(summary="慢摘要结果", key_points=["关键点"]),
                turns[-1].turn_index,
                advance_prefix_chain_digest(None, turns),
            )

        main_calls = 0

        async def slow_main(messages, **kwargs):
            nonlocal main_calls
            main_calls += 1
            clock.advance(59.5)
            return "慢链路完整回答"

        enforce_env = {
            "CONTEXT_CONTROL_MODE": "enforce",
            "LLM_API_KEY": "sk-test",
            "LLM_BASE_URL": "https://provider.test/v1",
            "LLM_MODEL": "m-8k",
            "LLM_CONTEXT_WINDOW_TOKENS": "8192",
        }
        before_tasks = set(asyncio.all_tasks())
        with (
            patch.dict("os.environ", enforce_env),
            patch.object(llm, "model", "m-8k"),
            patch.object(store, "renew_turn", side_effect=spy_renew),
            patch.object(store, "put_summary_checkpoint", side_effect=slow_put_cp),
            patch.object(comp, "summarize_chat_prefix", side_effect=slow_summarize),
            patch.object(chat, "chat_history", side_effect=slow_main),
        ):
            # 59.5s summary + 1.5s storage + 59.5s generation = 120.5s > 120s initial lease.
            reply = await chat.llm_service_history(
                HistoryRequest(conversation_id="conv-slow-lease", message="最新慢问题"),
                idempotency_key="slow-lease-key-01",
                subject="alice",
            )
            replay = await chat.llm_service_history(
                HistoryRequest(conversation_id="conv-slow-lease", message="最新慢问题"),
                idempotency_key="slow-lease-key-01",
                subject="alice",
            )

        self.assertEqual(set(asyncio.all_tasks()), before_tasks)
        self.assertEqual(reply, "慢链路完整回答")
        self.assertEqual(replay, "慢链路完整回答")
        self.assertEqual(main_calls, 1)
        self.assertGreaterEqual(renew_calls, 1)
        self.assertGreater(clock.now, 2_120.0)
        raw = await store.read_raw("alice", "conv-slow-lease")
        self.assertEqual(raw.total_turns, 3)
        self.assertEqual(raw.turns[-1].user_message, "最新慢问题")
        self.assertEqual(raw.turns[-1].assistant_message, "慢链路完整回答")

    async def test_background_lease_renewal_keeps_single_slow_generation_alive_with_no_leaked_tasks(self):
        store = ChatHistoryStore(
            sqlite_path=str(Path(self.temp_dir.name) / "bg_renew.sqlite3"),
            lease_seconds=0.30,
        )
        chat.chat_history_store = store
        renew_calls = 0
        orig_renew = store.renew_turn

        async def spy_renew(claim):
            nonlocal renew_calls
            renew_calls += 1
            return await orig_renew(claim)

        async def slow_reply(messages, **kwargs):
            await asyncio.sleep(0.35)
            return "后台续租成功"

        before_tasks = set(asyncio.all_tasks())
        with (
            patch.object(store, "renew_turn", side_effect=spy_renew),
            patch.object(chat, "chat_history", side_effect=slow_reply),
        ):
            reply = await chat.llm_service_history(
                HistoryRequest(conversation_id="conv-bg-renew", message="慢生成"),
                idempotency_key="bg-renew-key-0001",
                subject="alice",
            )

        self.assertEqual(set(asyncio.all_tasks()), before_tasks)
        self.assertEqual(reply, "后台续租成功")
        self.assertGreaterEqual(renew_calls, 2)
        raw = await store.read_raw("alice", "conv-bg-renew")
        self.assertEqual(raw.total_turns, 1)

    async def test_lease_renewal_failure_aborts_stale_owner_and_preserves_takeover_and_expiry(self):
        clock = _ManualClock(1_000.0)
        store = ChatHistoryStore(
            sqlite_path=str(Path(self.temp_dir.name) / "stale_owner.sqlite3"),
            lease_seconds=0.09,
            clock=clock,
        )
        chat.chat_history_store = store

        in_model = asyncio.Event()
        never_done = asyncio.Event()
        allow_heartbeat_renew = asyncio.Event()
        model_cancelled = False
        renew_calls = 0
        orig_renew = store.renew_turn
        complete_spy = AsyncMock(wraps=store.complete_turn)

        async def gated_renew(claim):
            nonlocal renew_calls
            renew_calls += 1
            if renew_calls >= 2:
                await allow_heartbeat_renew.wait()
            return await orig_renew(claim)

        async def stalled_old_model(messages, **kwargs):
            nonlocal model_cancelled
            in_model.set()
            try:
                await never_done.wait()
                return "旧持有者迟到答案"
            except asyncio.CancelledError:
                model_cancelled = True
                raise

        before_tasks = set(asyncio.all_tasks())
        with (
            patch.object(store, "renew_turn", side_effect=gated_renew),
            patch.object(store, "complete_turn", complete_spy),
            patch.object(chat, "chat_history", side_effect=stalled_old_model),
        ):
            old_task = asyncio.create_task(
                chat.llm_service_history(
                    HistoryRequest(conversation_id="conv-takeover", message="旧问题"),
                    idempotency_key="stale-old-key-001",
                    subject="alice",
                )
            )
            await asyncio.wait_for(in_model.wait(), timeout=2.0)

            # Advance past lease and let a new owner take over the conversation before renewal runs.
            clock.advance(1.0)
            from services.chat_history import chat_request_digest

            new_dec = await store.claim_turn(
                "alice",
                "conv-takeover",
                "fresh-new-key-002",
                chat_request_digest("alice", "conv-takeover", "新问题"),
            )
            assert new_dec.claim is not None
            allow_heartbeat_renew.set()

            # Background renewal detects ownership loss, cancels old generation, and never commits.
            with self.assertRaises(ChatHistoryConflictError) as exc_info:
                await asyncio.wait_for(old_task, timeout=2.0)

        self.assertEqual(exc_info.exception.code, "conversation_busy")
        self.assertTrue(model_cancelled)
        complete_spy.assert_not_awaited()
        self.assertEqual(set(asyncio.all_tasks()), before_tasks)

        # Old owner's cleanup did not release the new owner's claim; new owner commits cleanly.
        rev = await store.complete_turn(new_dec.claim, "新问题", "新持有者答案")
        self.assertEqual(rev, 1)
        raw = await store.read_raw("alice", "conv-takeover")
        self.assertEqual(raw.total_turns, 1)
        self.assertEqual(raw.turns[0].user_message, "新问题")
        self.assertEqual(raw.turns[0].assistant_message, "新持有者答案")

        # Expiry without takeover is also still rejected before commit.
        exp_clock = _ManualClock(5_000.0)
        exp_store = ChatHistoryStore(
            sqlite_path=str(Path(self.temp_dir.name) / "expiry_only.sqlite3"),
            lease_seconds=120.0,
            clock=exp_clock,
        )
        chat.chat_history_store = exp_store

        async def jump_past_expiry(messages, **kwargs):
            exp_clock.advance(130.0)
            return "过期后的回复"

        with patch.object(chat, "chat_history", side_effect=jump_past_expiry):
            with self.assertRaises(ChatHistoryConflictError) as exp_exc:
                await chat.llm_service_history(
                    HistoryRequest(conversation_id="conv-exp-only", message="过期测试"),
                    idempotency_key="exp-only-key-0001",
                    subject="alice",
                )
        self.assertEqual(exp_exc.exception.code, "lease_expired")
        exp_raw = await exp_store.read_raw("alice", "conv-exp-only")
        self.assertEqual(exp_raw.total_turns, 0)

    async def test_cancellation_and_errors_reclaim_renewal_tasks_and_release_lease(self):
        store = ChatHistoryStore(
            sqlite_path=str(Path(self.temp_dir.name) / "cancel_reclaim.sqlite3"),
            lease_seconds=0.15,
        )
        chat.chat_history_store = store
        before_tasks = set(asyncio.all_tasks())

        entered = asyncio.Event()
        hold = asyncio.Event()

        async def blocked_model(messages, **kwargs):
            entered.set()
            await hold.wait()
            return "不会返回"

        with patch.object(chat, "chat_history", side_effect=blocked_model):
            task = asyncio.create_task(
                chat.llm_service_history(
                    HistoryRequest(conversation_id="conv-cancel", message="将被取消"),
                    idempotency_key="cancel-reclaim-01",
                    subject="alice",
                )
            )
            await asyncio.wait_for(entered.wait(), timeout=2.0)
            await asyncio.sleep(0.06)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=2.0)

        self.assertEqual(set(asyncio.all_tasks()), before_tasks)
        raw_after_cancel = await store.read_raw("alice", "conv-cancel")
        self.assertEqual(raw_after_cancel.total_turns, 0)

        # Error path also reclaims all internal renewal tasks and releases the lease.
        with patch.object(chat, "chat_history", AsyncMock(side_effect=HTTPException(status_code=503, detail="err"))):
            with self.assertRaises(HTTPException):
                await chat.llm_service_history(
                    HistoryRequest(conversation_id="conv-cancel", message="将被取消"),
                    idempotency_key="cancel-reclaim-01",
                    subject="alice",
                )
        self.assertEqual(set(asyncio.all_tasks()), before_tasks)

        # Lease was released cleanly, so retrying the same key succeeds.
        with patch.object(chat, "chat_history", AsyncMock(return_value="取消后重试成功")):
            recovered = await chat.llm_service_history(
                HistoryRequest(conversation_id="conv-cancel", message="将被取消"),
                idempotency_key="cancel-reclaim-01",
                subject="alice",
            )
        self.assertEqual(recovered, "取消后重试成功")
        self.assertEqual(set(asyncio.all_tasks()), before_tasks)


if __name__ == "__main__":
    unittest.main()
