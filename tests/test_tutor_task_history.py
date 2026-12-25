"""Read-only history projection for Tutor threads created only by formal tasks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from services.tutor_tasks import TutorTaskStore


def _request(
    thread_id: str,
    *,
    kind: str = "quiz",
    document_id: str | None = None,
    knowledge_base_id: str | None = None,
) -> dict:
    return {
        "thread_id": thread_id,
        "kind": kind,
        "document_id": document_id,
        "knowledge_base_id": knowledge_base_id,
        "goal": "sensitive question text",
        "count": 3,
        "context_memory_allowed": True,
        "learning_write_policy": "graded_evidence_only",
        "web_enabled": False,
        "goal_id": "goal-private",
        "scope_version": 1,
    }


class TutorTaskHistoryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.now = 1_900_000_000.0
        self.store = TutorTaskStore(
            sqlite_path=str(Path(self.directory.name) / "tasks.sqlite3"),
            clock=lambda: self.now,
        )
        self.key_index = 0

    async def _create(
        self,
        subject: str,
        thread_id: str,
        *,
        kind: str = "quiz",
        document_id: str | None = None,
        knowledge_base_id: str | None = None,
        state: str = "completed",
        expires_at: float | None = None,
    ) -> dict:
        self.key_index += 1
        decision = await self.store.prepare_start(
            subject,
            "create",
            f"history-key-{self.key_index:03d}",
            _request(
                thread_id,
                kind=kind,
                document_id=document_id,
                knowledge_base_id=knowledge_base_id,
            ),
        )
        self.assertIsNotNone(decision.lease)
        return await self.store.bind_engine(
            decision.lease,
            engine_ref=f"engine-{self.key_index}",
            engine_revision=1,
            engine_expires_at=expires_at,
            state=state,
            progress={
                "summary": "private body",
                "question": "private question",
                "score": 1.0,
            },
        )

    async def test_lists_latest_visible_task_per_thread_with_safe_stable_fields(self) -> None:
        old = await self._create(
            "alice", "thread-kb", knowledge_base_id="kb-independent"
        )
        self.now += 1
        newest = await self._create(
            "alice",
            "thread-kb",
            kind="adaptive",
            document_id="lesson.pdf",
            knowledge_base_id="kb-independent",
        )
        self.now += 1
        await self._create("alice", "thread-other", document_id="other.pdf")
        await self._create("bob", "thread-private", document_id="bob.pdf")

        listed = await self.store.list_task_threads("alice")

        self.assertEqual(
            [item["thread_id"] for item in listed],
            ["thread-other", "thread-kb"],
        )
        self.assertEqual(
            listed[1],
            {
                "thread_id": "thread-kb",
                "document_id": "lesson.pdf",
                "knowledge_base_id": "kb-independent",
                "kind": "adaptive",
                "state": "completed",
                "updated_at": newest["updated_at"],
            },
        )
        self.assertNotEqual(listed[1]["updated_at"], old["updated_at"])
        self.assertNotIn("task_id", listed[1])
        self.assertNotIn("progress", listed[1])
        self.assertNotIn("question", str(listed))
        self.assertNotIn("private body", str(listed))
        self.assertEqual(await self.store.list_task_threads("carol"), [])

    async def test_hidden_latest_falls_back_and_elapsed_state_is_projected_read_only(self) -> None:
        visible = await self._create(
            "alice", "thread-return", document_id="original.pdf"
        )
        self.now += 1
        hidden = await self._create(
            "alice",
            "thread-return",
            kind="adaptive",
            document_id="hidden.pdf",
            state="active",
            expires_at=self.now + 1,
        )
        await self.store.hide_task("alice", hidden["task_id"])
        self.now += 2
        elapsed = await self._create(
            "alice",
            "thread-expired",
            state="active",
            expires_at=self.now,
        )

        listed = await self.store.list_task_threads("alice")
        by_thread = {item["thread_id"]: item for item in listed}

        self.assertEqual(by_thread["thread-return"]["document_id"], "original.pdf")
        self.assertEqual(by_thread["thread-return"]["updated_at"], visible["updated_at"])
        self.assertEqual(by_thread["thread-expired"]["state"], "expired")
        self.assertEqual(
            (await self.store.get_task("alice", elapsed["task_id"]))["state"],
            "active",
        )

    async def test_order_tie_break_and_index_pagination_are_deterministic(self) -> None:
        await self._create("alice", "thread-a")
        await self._create("alice", "thread-c")
        await self._create("alice", "thread-b")

        all_threads = await self.store.list_task_threads("alice")
        page_one = await self.store.list_task_threads("alice", limit=1)
        page_two = await self.store.list_task_threads("alice", limit=1, offset=1)

        self.assertEqual(
            [item["thread_id"] for item in all_threads],
            ["thread-c", "thread-b", "thread-a"],
        )
        self.assertEqual(page_one, all_threads[:1])
        self.assertEqual(page_two, all_threads[1:2])

    async def test_history_page_is_resolved_by_one_index_query(self) -> None:
        await self._create("alice", "thread-one")
        await self._create("alice", "thread-two")
        statements: list[str] = []
        original_connect = self.store._connect

        def traced_connect():
            connection = original_connect()
            connection.set_trace_callback(statements.append)
            return connection

        self.store._connect = traced_connect
        listed = await self.store.list_task_threads("alice", limit=1, offset=1)

        selects = [
            statement for statement in statements
            if statement.lstrip().upper().startswith("SELECT")
        ]
        self.assertEqual(len(listed), 1)
        self.assertEqual(len(selects), 1)
        self.assertIn("ROW_NUMBER() OVER", selects[0])
        self.assertNotIn("studyloop_tutor_task_starts", selects[0])

    async def test_validates_history_pagination_without_mutating_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "subject is required"):
            await self.store.list_task_threads("")
        for limit, offset in ((0, 0), (101, 0), (1, -1)):
            with self.subTest(limit=limit, offset=offset):
                with self.assertRaisesRegex(ValueError, "invalid pagination"):
                    await self.store.list_task_threads(
                        "alice", limit=limit, offset=offset
                    )


if __name__ == "__main__":
    unittest.main()
