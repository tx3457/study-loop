"""Stage E1 tests: durable ChatHistoryStore (SQLite) concurrency, fencing, replay, restart, and CAS checkpoints."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from services.chat_history import (
    ChatHistoryConflictError,
    ChatHistoryStore,
    ChatSummaryCheckpoint,
    ChatTurnLeaseKeeper,
    chat_request_digest,
    compute_raw_prefix_digest,
)


class TestChatConnection(unittest.TestCase):
    def test_chat_keeps_schema_options_and_timeout_limits(self):
        cases = (
            ("postgresql:///demo?options=-csearch_path%3Dtest_schema", "test_schema"),
            ("postgresql:///demo", "env_schema"),
        )
        for dsn, schema in cases:
            with self.subTest(schema=schema), patch.dict(
                os.environ, {"PGOPTIONS": "-csearch_path=env_schema"}
            ), patch("psycopg.connect") as connect:
                ChatHistoryStore(database_url=dsn)._connect()
                options = connect.call_args.kwargs["options"]
                self.assertIn(f"-csearch_path={schema}", options)
                self.assertEqual(options.count("search_path="), 1)
                self.assertIn("lock_timeout=5000ms", options)
                self.assertIn("statement_timeout=15000ms", options)


class _ManualClock:
    def __init__(self, start: float = 1_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestChatHistoryStoreSQLite(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.db_path = str(Path(self.temp_dir.name) / "chat_history.sqlite3")
        self.clock = _ManualClock()
        self.store = ChatHistoryStore(
            sqlite_path=self.db_path,
            lease_seconds=30.0,
            clock=self.clock,
        )

    async def test_persists_across_restart_and_isolates_same_conversation_id_across_subjects(self):
        d1 = chat_request_digest("alice", "conv-1", "你好 Alice")
        dec1 = await self.store.claim_turn("alice", "conv-1", "key-alice-0001", d1)
        self.assertFalse(dec1.replayed)
        assert dec1.claim is not None
        rev1 = await self.store.complete_turn(dec1.claim, "你好 Alice", "答 Alice")
        self.assertEqual(rev1, 1)

        d2 = chat_request_digest("bob", "conv-1", "你好 Bob")
        dec2 = await self.store.claim_turn("bob", "conv-1", "key-bob-00001", d2)
        self.assertFalse(dec2.replayed)
        assert dec2.claim is not None
        rev2 = await self.store.complete_turn(dec2.claim, "你好 Bob", "答 Bob")
        self.assertEqual(rev2, 1)

        # Simulate process restart with a brand-new store instance pointing to the same SQLite file
        restarted = ChatHistoryStore(sqlite_path=self.db_path, lease_seconds=30.0, clock=self.clock)
        alice_raw = await restarted.read_raw("alice", "conv-1")
        bob_raw = await restarted.read_raw("bob", "conv-1")
        self.assertEqual(alice_raw.raw_revision, 1)
        self.assertEqual(len(alice_raw.turns), 1)
        self.assertEqual(alice_raw.turns[0].user_message, "你好 Alice")
        self.assertEqual(alice_raw.turns[0].assistant_message, "答 Alice")

        self.assertEqual(bob_raw.raw_revision, 1)
        self.assertEqual(len(bob_raw.turns), 1)
        self.assertEqual(bob_raw.turns[0].user_message, "你好 Bob")
        self.assertEqual(bob_raw.turns[0].assistant_message, "答 Bob")

        # Same key + same digest replays exact persisted response after restart
        replay = await restarted.claim_turn("alice", "conv-1", "key-alice-0001", d1)
        self.assertTrue(replay.replayed)
        self.assertEqual(replay.response, "答 Alice")

    async def test_idempotency_conflict_in_progress_and_conversation_busy(self):
        d1 = chat_request_digest("alice", "conv-busy", "第一句")
        d_diff = chat_request_digest("alice", "conv-busy", "改了正文")

        dec = await self.store.claim_turn("alice", "conv-busy", "key-busy-0001", d1)
        assert dec.claim is not None

        # Same key + same digest while pending -> request_in_progress
        with self.assertRaises(ChatHistoryConflictError) as ctx_in_prog:
            await self.store.claim_turn("alice", "conv-busy", "key-busy-0001", d1)
        self.assertEqual(ctx_in_prog.exception.code, "request_in_progress")

        # Same key + different digest while pending -> idempotency_conflict
        with self.assertRaises(ChatHistoryConflictError) as ctx_mismatch:
            await self.store.claim_turn("alice", "conv-busy", "key-busy-0001", d_diff)
        self.assertEqual(ctx_mismatch.exception.code, "idempotency_conflict")

        # Different key on same active conversation -> conversation_busy
        d2 = chat_request_digest("alice", "conv-busy", "并发第二句")
        with self.assertRaises(ChatHistoryConflictError) as ctx_busy:
            await self.store.claim_turn("alice", "conv-busy", "key-busy-0002", d2)
        self.assertEqual(ctx_busy.exception.code, "conversation_busy")

        # Complete turn 1 -> same key different body is still idempotency_conflict
        await self.store.complete_turn(dec.claim, "第一句", "回复一")
        with self.assertRaises(ChatHistoryConflictError) as ctx_post_mismatch:
            await self.store.claim_turn("alice", "conv-busy", "key-busy-0001", d_diff)
        self.assertEqual(ctx_post_mismatch.exception.code, "idempotency_conflict")

        # Zero orphan turns created by any conflict
        raw = await self.store.read_raw("alice", "conv-busy")
        self.assertEqual(raw.total_turns, 1)

    async def test_concurrent_claims_allow_only_one_owner(self):
        async def try_claim(idx: int):
            d = chat_request_digest("alice", "conv-race", f"msg-{idx}")
            try:
                return await self.store.claim_turn("alice", "conv-race", f"key-race-000{idx}", d)
            except ChatHistoryConflictError as exc:
                return exc.code

        results = await asyncio.gather(*(try_claim(i) for i in range(6)))
        winners = [r for r in results if not isinstance(r, str)]
        conflicts = [r for r in results if isinstance(r, str)]
        self.assertEqual(len(winners), 1)
        self.assertEqual(conflicts, ["conversation_busy"] * 5)

    async def test_expired_lease_takeover_fences_stale_owner_on_complete_and_fail(self):
        d1 = chat_request_digest("alice", "conv-lease", "旧请求")
        old_dec = await self.store.claim_turn("alice", "conv-lease", "key-old-00001", d1)
        assert old_dec.claim is not None

        # Advance clock beyond lease -> new caller takes over
        self.clock.advance(45.0)
        d2 = chat_request_digest("alice", "conv-lease", "新请求")
        new_dec = await self.store.claim_turn("alice", "conv-lease", "key-new-00002", d2)
        self.assertFalse(new_dec.replayed)
        assert new_dec.claim is not None

        # Stale owner calling fail_turn MUST NOT release the new owner's lease!
        released = await self.store.fail_turn(old_dec.claim)
        self.assertFalse(released)

        # Stale owner calling complete_turn MUST be fenced out!
        with self.assertRaises(ChatHistoryConflictError):
            await self.store.complete_turn(old_dec.claim, "旧请求", "迟到回复")

        # New owner still completes cleanly
        rev = await self.store.complete_turn(new_dec.claim, "新请求", "正确回复")
        self.assertEqual(rev, 1)
        raw = await self.store.read_raw("alice", "conv-lease")
        self.assertEqual(len(raw.turns), 1)
        self.assertEqual(raw.turns[0].user_message, "新请求")
        self.assertEqual(raw.turns[0].assistant_message, "正确回复")

    async def test_fail_turn_leaves_zero_orphan_messages_and_allows_retry(self):
        d1 = chat_request_digest("alice", "conv-fail", "会失败的问题")
        dec = await self.store.claim_turn("alice", "conv-fail", "key-fail-0001", d1)
        assert dec.claim is not None
        self.assertTrue(await self.store.fail_turn(dec.claim))

        raw = await self.store.read_raw("alice", "conv-fail")
        self.assertEqual(raw.total_turns, 0)

        # Retrying with the exact same key succeeds cleanly
        dec_retry = await self.store.claim_turn("alice", "conv-fail", "key-fail-0001", d1)
        self.assertFalse(dec_retry.replayed)
        assert dec_retry.claim is not None
        await self.store.complete_turn(dec_retry.claim, "会失败的问题", "重试成功")
        raw2 = await self.store.read_raw("alice", "conv-fail")
        self.assertEqual(raw2.total_turns, 1)

    async def test_summary_checkpoint_cas_model_view_alignment_and_corrupt_fallback(self):
        for i in range(1, 5):
            d = chat_request_digest("alice", "conv-sum", f"Q{i}")
            dec = await self.store.claim_turn("alice", "conv-sum", f"key-sum-0000{i}", d)
            assert dec.claim is not None
            await self.store.complete_turn(dec.claim, f"Q{i}", f"A{i}")

        raw = await self.store.read_raw("alice", "conv-sum")
        prefix_digest = compute_raw_prefix_digest(raw.turns[:2])

        # Wrong expected_raw_revision fails CAS
        bad_cas = await self.store.put_summary_checkpoint(
            subject="alice",
            conversation_id="conv-sum",
            expected_raw_revision=99,
            expected_checkpoint_revision=0,
            covered_through_turn=2,
            raw_prefix_digest=prefix_digest,
            checkpoint=ChatSummaryCheckpoint(
                checkpoint_revision=1,
                raw_revision=4,
                covered_through_turn=2,
                raw_prefix_digest=prefix_digest,
                summary="覆盖前两轮的摘要",
                key_points=("结论1", "结论2"),
                rule_version="summary_v2",
                model_id="m-struct",
            ),
        )
        self.assertFalse(bad_cas)

        # Matching CAS succeeds
        ok_cas = await self.store.put_summary_checkpoint(
            subject="alice",
            conversation_id="conv-sum",
            expected_raw_revision=4,
            expected_checkpoint_revision=0,
            covered_through_turn=2,
            raw_prefix_digest=prefix_digest,
            checkpoint=ChatSummaryCheckpoint(
                checkpoint_revision=1,
                raw_revision=4,
                covered_through_turn=2,
                raw_prefix_digest=prefix_digest,
                summary="覆盖前两轮的摘要",
                key_points=("结论1", "结论2"),
                rule_version="summary_v2",
                model_id="m-struct",
            ),
        )
        self.assertTrue(ok_cas)

        view = await self.store.read_model_view("alice", "conv-sum")
        self.assertEqual(view.raw_revision, 4)
        self.assertEqual(view.checkpoint_revision, 1)
        self.assertEqual(view.covered_through_turn, 2)
        self.assertEqual(view.raw_prefix_digest, prefix_digest)
        # Summary MUST be a labeled user message (NEVER system!), followed by uncovered turns 3 & 4 only!
        self.assertEqual(view.messages[0]["role"], "user")
        self.assertIn("历史对话背景摘要", view.messages[0]["content"])
        self.assertNotIn("Q1", [m["content"] for m in view.messages[1:]])
        self.assertNotIn("Q2", [m["content"] for m in view.messages[1:]])
        self.assertEqual(
            view.messages[1:],
            [
                {"role": "user", "content": "Q3"},
                {"role": "assistant", "content": "A3"},
                {"role": "user", "content": "Q4"},
                {"role": "assistant", "content": "A4"},
            ],
        )

        # Corrupt checkpoint in DB -> read_model_view ignores corrupt checkpoint and falls back to raw turns!
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                "UPDATE studyloop_chat_summary_checkpoints SET raw_prefix_digest = 'corrupted' "
                "WHERE subject = 'alice' AND conversation_id = 'conv-sum'"
            )
            conn.commit()
        finally:
            conn.close()

        fallback_view = await self.store.read_model_view("alice", "conv-sum")
        self.assertTrue(fallback_view.corrupt_checkpoint_ignored)
        self.assertEqual(fallback_view.covered_through_turn, 0)
        self.assertEqual(len(fallback_view.uncovered_turns), 4)
        self.assertEqual(len(fallback_view.messages), 8)

    async def test_read_raw_pagination(self):
        for i in range(1, 6):
            d = chat_request_digest("alice", "conv-page", f"M{i}")
            dec = await self.store.claim_turn("alice", "conv-page", f"key-page-000{i}", d)
            assert dec.claim is not None
            await self.store.complete_turn(dec.claim, f"M{i}", f"R{i}")

        p1 = await self.store.read_raw("alice", "conv-page", after_turn=0, limit=2)
        p2 = await self.store.read_raw("alice", "conv-page", after_turn=2, limit=2)
        p3 = await self.store.read_raw("alice", "conv-page", after_turn=4, limit=2)
        self.assertEqual([t.turn_index for t in p1.turns], [1, 2])
        self.assertEqual([t.turn_index for t in p2.turns], [3, 4])
        self.assertEqual([t.turn_index for t in p3.turns], [5])
        self.assertEqual(p1.total_turns, 5)

    async def test_lease_keeper_renews_aborts_on_loss_and_reclaims_tasks(self):
        self.assertEqual(self.store.lease_seconds, 30.0)
        before_tasks = set(asyncio.all_tasks())

        # 1. Background renewal keeps a real-time slow turn alive past initial lease.
        fast_store = ChatHistoryStore(
            sqlite_path=str(Path(self.temp_dir.name) / "keeper_live.sqlite3"),
            lease_seconds=0.30,
        )
        d1 = chat_request_digest("alice", "conv-keeper", "slow")
        dec1 = await fast_store.claim_turn("alice", "conv-keeper", "key-keeper-001", d1)
        assert dec1.claim is not None
        async with ChatTurnLeaseKeeper(fast_store, dec1.claim) as keeper:
            await keeper.run(asyncio.sleep(0.35))
            renew_count = keeper.renew_count
            latest_claim = keeper.claim
        self.assertGreaterEqual(renew_count, 2)
        self.assertEqual(set(asyncio.all_tasks()), before_tasks)
        rev = await fast_store.complete_turn(latest_claim, "slow", "ok")
        self.assertEqual(rev, 1)

        # 2. Takeover causes background renewal to abort in-flight work immediately.
        clock = _ManualClock(100.0)
        takeover_store = ChatHistoryStore(
            sqlite_path=str(Path(self.temp_dir.name) / "keeper_takeover.sqlite3"),
            lease_seconds=0.09,
            clock=clock,
        )
        d_old = chat_request_digest("alice", "conv-take", "old")
        old_claim = (
            await takeover_store.claim_turn("alice", "conv-take", "key-old-0001", d_old)
        ).claim
        assert old_claim is not None

        in_work = asyncio.Event()
        never_done = asyncio.Event()
        allow_renew = asyncio.Event()
        work_cancelled = False
        orig_takeover_renew = takeover_store.renew_turn

        async def gated_renew(claim):
            await allow_renew.wait()
            return await orig_takeover_renew(claim)

        takeover_store.renew_turn = gated_renew  # type: ignore[method-assign]

        async def long_work():
            nonlocal work_cancelled
            in_work.set()
            try:
                await never_done.wait()
            except asyncio.CancelledError:
                work_cancelled = True
                raise

        async def run_old():
            async with ChatTurnLeaseKeeper(takeover_store, old_claim) as keeper:
                return await keeper.run(long_work())

        old_task = asyncio.create_task(run_old())
        await asyncio.wait_for(in_work.wait(), timeout=2.0)
        clock.advance(1.0)
        d_new = chat_request_digest("alice", "conv-take", "new")
        new_claim = (
            await takeover_store.claim_turn("alice", "conv-take", "key-new-0002", d_new)
        ).claim
        assert new_claim is not None
        allow_renew.set()

        with self.assertRaises(ChatHistoryConflictError) as exc_info:
            await asyncio.wait_for(old_task, timeout=2.0)
        self.assertEqual(exc_info.exception.code, "conversation_busy")
        self.assertTrue(work_cancelled)
        self.assertEqual(set(asyncio.all_tasks()), before_tasks)

        # 3. External cancellation of keeper.run reclaims all internal tasks cleanly.
        d_cancel = chat_request_digest("alice", "conv-cancel-k", "cancel")
        cancel_claim = (
            await fast_store.claim_turn("alice", "conv-cancel-k", "key-cancel-001", d_cancel)
        ).claim
        assert cancel_claim is not None
        entered = asyncio.Event()

        async def wait_forever():
            entered.set()
            await asyncio.Event().wait()

        async def run_cancel():
            async with ChatTurnLeaseKeeper(fast_store, cancel_claim) as keeper:
                return await keeper.run(wait_forever())

        cancel_task = asyncio.create_task(run_cancel())
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        cancel_task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(cancel_task, timeout=2.0)
        self.assertEqual(set(asyncio.all_tasks()), before_tasks)


if __name__ == "__main__":
    unittest.main()
