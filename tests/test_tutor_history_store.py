"""Tutor-thread metadata tests for the durable chat history store."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from services.chat_history import (
    ChatHistoryConflictError,
    ChatHistoryStore,
    chat_request_digest,
)


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float = 1.0) -> None:
        self.now += seconds


class TestTutorHistoryStore(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.clock = _Clock()
        self.store = ChatHistoryStore(
            sqlite_path=str(Path(self.temp_dir.name) / "tutor.sqlite3"),
            clock=self.clock,
        )

    async def _complete(
        self,
        subject: str,
        conversation_id: str,
        message: str,
        response: str = "回答",
        *,
        tutor_sources: list[dict] | None = None,
    ) -> str:
        key = f"key-{subject}-{conversation_id}-{int(self.clock.now)}"
        digest = chat_request_digest(subject, conversation_id, message)
        decision = await self.store.claim_turn(subject, conversation_id, key, digest)
        assert decision.claim is not None
        await self.store.complete_turn(
            decision.claim,
            message,
            response,
            tutor_sources=tutor_sources,
        )
        return key

    async def test_scope_is_immutable_and_subject_isolated(self):
        await self.store.bind_tutor_thread("alice", "thread-1", "notes.pdf")
        await self.store.bind_tutor_thread("alice", "thread-1", "notes.pdf")
        await self.store.bind_tutor_thread("bob", "thread-1", None)

        self.assertEqual(
            await self.store.tutor_scope("alice", "thread-1"),
            {"document_id": "notes.pdf"},
        )
        self.assertEqual(
            await self.store.tutor_scope("bob", "thread-1"),
            {"document_id": None},
        )
        self.assertIsNone(await self.store.tutor_scope("carol", "thread-1"))

        with self.assertRaises(ChatHistoryConflictError) as mismatch:
            await self.store.bind_tutor_thread("alice", "thread-1", "other.pdf")
        self.assertEqual(mismatch.exception.code, "tutor_scope_conflict")

        with self.assertRaises(ChatHistoryConflictError) as null_mismatch:
            await self.store.bind_tutor_thread("bob", "thread-1", "notes.pdf")
        self.assertEqual(null_mismatch.exception.code, "tutor_scope_conflict")

    async def test_plain_or_pending_chat_cannot_be_adopted(self):
        await self._complete("alice", "plain", "普通聊天")
        with self.assertRaises(ChatHistoryConflictError) as completed:
            await self.store.bind_tutor_thread("alice", "plain", None)
        self.assertEqual(completed.exception.code, "tutor_scope_conflict")

        digest = chat_request_digest("alice", "pending", "处理中")
        decision = await self.store.claim_turn("alice", "pending", "pending-key", digest)
        assert decision.claim is not None
        with self.assertRaises(ChatHistoryConflictError) as pending:
            await self.store.bind_tutor_thread("alice", "pending", None)
        self.assertEqual(pending.exception.code, "tutor_scope_conflict")
        await self.store.fail_turn(decision.claim)

        # A failed empty conversation has no active lease or committed history.
        await self.store.bind_tutor_thread("alice", "pending", None)
        self.assertEqual(
            await self.store.tutor_scope("alice", "pending"),
            {"document_id": None},
        )

    async def test_lists_only_completed_threads_with_title_order_and_pagination(self):
        await self.store.bind_tutor_thread("alice", "empty", None)
        await self.store.bind_tutor_thread("alice", "old", "old.pdf")
        await self._complete("alice", "old", "  这是较早的第一个问题  ")

        self.clock.advance()
        await self.store.bind_tutor_thread("alice", "new", None)
        long_title = "新" * 80
        await self._complete("alice", "new", long_title)

        self.clock.advance()
        await self._complete("alice", "old", "第二轮不会成为标题")

        await self.store.bind_tutor_thread("bob", "private", None)
        await self._complete("bob", "private", "Bob 的问题")

        listed = await self.store.list_tutor_threads("alice")
        self.assertEqual([item["conversation_id"] for item in listed], ["old", "new"])
        self.assertEqual(listed[0]["title"], "这是较早的第一个问题")
        self.assertEqual(listed[0]["document_id"], "old.pdf")
        self.assertEqual(listed[1]["title"], "新" * 72)
        self.assertIsNone(listed[1]["document_id"])
        self.assertIsInstance(listed[0]["updated_at"], float)
        self.assertEqual(
            set(listed[0]),
            {"conversation_id", "title", "updated_at", "document_id"},
        )

        second = await self.store.list_tutor_threads("alice", limit=1, offset=1)
        self.assertEqual([item["conversation_id"] for item in second], ["new"])
        self.assertEqual(await self.store.list_tutor_threads("carol"), [])

    async def test_tutor_sources_are_atomic_isolated_and_page_by_turn_window(self):
        await self.store.bind_tutor_thread("alice", "sourced", "lesson.pdf")
        first_sources = [
            {"evidence_id": "ev-1", "document_id": "lesson.pdf", "chunk_id": "c1"}
        ]
        first_key = await self._complete(
            "alice",
            "sourced",
            "第一问",
            tutor_sources=first_sources,
        )
        self.clock.advance()
        await self._complete("alice", "sourced", "第二问")
        self.clock.advance()
        third_sources = [{"evidence_id": "ev-3", "url": "https://example.invalid/source"}]
        third_key = await self._complete(
            "alice",
            "sourced",
            "第三问",
            tutor_sources=third_sources,
        )

        self.assertEqual(
            await self.store.tutor_sources("alice", "sourced"),
            {1: first_sources, 3: third_sources},
        )
        self.assertEqual(
            await self.store.tutor_sources("alice", "sourced", after_turn=0, limit=2),
            {1: first_sources},
        )
        self.assertEqual(
            await self.store.tutor_sources("alice", "sourced", after_turn=2, limit=1),
            {3: third_sources},
        )
        self.assertEqual(
            await self.store.tutor_sources(
                "alice", "sourced", request_key=third_key, after_turn=99, limit=1
            ),
            {3: third_sources},
        )
        self.assertEqual(
            await self.store.tutor_sources("alice", "sourced", request_key=first_key),
            {1: first_sources},
        )
        self.assertEqual(await self.store.tutor_sources("bob", "sourced"), {})

        raw = await self.store.read_raw("alice", "sourced")
        self.assertEqual(raw.total_turns, 3)
        self.assertNotIn("evidence_id", raw.turns[0].assistant_message)
        model_view = await self.store.read_model_view("alice", "sourced")
        self.assertNotIn("evidence_id", str(model_view.messages))

    async def test_tutor_sources_require_bound_thread_and_rollback_turn(self):
        message = "普通聊天"
        key = "plain-source-key"
        digest = chat_request_digest("alice", "plain-source", message)
        decision = await self.store.claim_turn("alice", "plain-source", key, digest)
        assert decision.claim is not None
        with self.assertRaises(ChatHistoryConflictError) as conflict:
            await self.store.complete_turn(
                decision.claim,
                message,
                "回答",
                tutor_sources=[{"evidence_id": "should-not-persist"}],
            )
        self.assertEqual(conflict.exception.code, "tutor_scope_conflict")
        self.assertEqual((await self.store.read_raw("alice", "plain-source")).total_turns, 0)
        self.assertEqual(await self.store.tutor_sources("alice", "plain-source"), {})
        await self.store.fail_turn(decision.claim)

    async def test_last_tutor_activity_is_latest_nonempty_committed_turn_for_subject(self):
        self.assertIsNone(await self.store.last_tutor_activity("alice"))

        await self.store.bind_tutor_thread("alice", "tutor-empty", None)
        pending_digest = chat_request_digest("alice", "tutor-empty", "pending")
        pending = await self.store.claim_turn(
            "alice", "tutor-empty", "pending-activity", pending_digest
        )
        assert pending.claim is not None
        self.assertIsNone(await self.store.last_tutor_activity("alice"))
        await self.store.fail_turn(pending.claim)

        await self.store.bind_tutor_thread("alice", "tutor-a", None)
        first_key = await self._complete("alice", "tutor-a", "第一问", "第一答")
        self.assertEqual(await self.store.last_tutor_activity("alice"), 1_000.0)

        self.clock.advance(2)
        replay = await self.store.claim_turn(
            "alice",
            "tutor-a",
            first_key,
            chat_request_digest("alice", "tutor-a", "第一问"),
        )
        self.assertTrue(replay.replayed)
        self.assertEqual(await self.store.last_tutor_activity("alice"), 1_000.0)

        self.clock.advance(7)
        await self.store.bind_tutor_thread("bob", "tutor-b", None)
        await self._complete("bob", "tutor-b", "Bob 问题", "Bob 回答")
        self.assertEqual(await self.store.last_tutor_activity("alice"), 1_000.0)

        self.clock.advance(5)
        await self._complete("alice", "tutor-a", "第二问", "第二答")
        self.assertEqual(await self.store.last_tutor_activity("alice"), 1_014.0)

        self.clock.advance(3)
        await self.store.bind_tutor_thread("alice", "tutor-blank", None)
        await self._complete("alice", "tutor-blank", "   ", "不应计入")
        self.assertEqual(await self.store.last_tutor_activity("alice"), 1_014.0)

        self.clock.advance(3)
        await self._complete("alice", "tutor-blank", "非空问题", "   ")
        self.assertEqual(await self.store.last_tutor_activity("alice"), 1_014.0)

        self.clock.advance(3)
        await self._complete("alice", "plain-chat", "普通聊天", "普通回答")
        self.assertEqual(await self.store.last_tutor_activity("alice"), 1_014.0)


if __name__ == "__main__":
    unittest.main()
