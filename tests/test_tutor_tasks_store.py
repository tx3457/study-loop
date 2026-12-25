"""T1-T7 contracts for the durable tutor-task index."""

from __future__ import annotations

import asyncio
import tempfile
import threading
import unittest
from pathlib import Path

from services.tutor_tasks import (
    TutorTaskConflictError,
    TutorTaskLeaseLostError,
    TutorTaskStore,
)


def _request(
    *,
    thread_id: str = "thread-a",
    kind: str = "quiz",
    goal: str = "复习动态规划",
) -> dict:
    return {
        "thread_id": thread_id,
        "kind": kind,
        "document_id": "notes.md",
        "knowledge_base_id": None,
        "goal": goal,
        "count": 3,
        "context_memory_allowed": True,
        "learning_write_policy": "graded_evidence_only",
        "web_enabled": False,
        "goal_id": "goal-dp",
        "scope_version": 2,
    }


class TutorTaskStoreTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.now = 1_800_000_000.0
        self.store = TutorTaskStore(
            sqlite_path=str(Path(self.directory.name) / "tasks.sqlite3"),
            lease_seconds=5,
            reconcile_seconds=60,
            clock=lambda: self.now,
        )

    async def _prepare(self, *, key: str = "task-start-key-01", request=None):
        return await self.store.prepare_start(
            "alice",
            "create",
            key,
            request or _request(),
        )

    async def _active_task(self, *, kind: str = "quiz"):
        decision = await self._prepare(request=_request(kind=kind))
        task = await self.store.bind_engine(
            decision.lease,
            engine_ref=f"{kind}-engine-1",
            engine_revision=1,
            engine_expires_at=self.now + 3600,
            state="active",
            progress={"answered": 0, "total": 3},
        )
        return decision, task

    async def test_t1_preview_and_cancel_have_no_index_side_effect(self) -> None:
        self.assertEqual(await self.store.list_tasks("alice"), [])
        self.assertEqual(await self.store.get_task("alice", "missing"), None)

    async def test_t2_same_key_replays_and_competing_key_keeps_one_focus(self) -> None:
        first = await self._prepare()
        replay = await self._prepare()
        self.assertIsNotNone(first.lease)
        self.assertIsNone(replay.lease)
        self.assertTrue(replay.replayed)
        self.assertEqual(first.task["task_id"], replay.task["task_id"])

        with self.assertRaisesRegex(TutorTaskConflictError, "payload_mismatch"):
            await self._prepare(request=_request(goal="换成十道题"))

        competing = await self._prepare(
            key="different-task-key-02",
            request=_request(goal="另一项练习"),
        )
        self.assertIsNone(competing.lease)
        self.assertEqual(competing.reason, "focused_task_exists")
        self.assertEqual(first.task["task_id"], competing.task["task_id"])
        self.assertEqual(len(await self.store.list_tasks("alice")), 1)

        await self.store.bind_engine(
            first.lease,
            engine_ref="quiz-completed",
            engine_revision=1,
            engine_expires_at=self.now + 3600,
            state="completed",
            progress={"answered": 3, "total": 3, "score": 1.0},
        )
        frozen = await self._prepare(
            key="different-task-key-02",
            request=_request(goal="另一项练习"),
        )
        self.assertIsNone(frozen.lease)
        self.assertEqual(frozen.task["task_id"], first.task["task_id"])
        with self.assertRaisesRegex(TutorTaskConflictError, "payload_mismatch"):
            await self._prepare(
                key="different-task-key-02",
                request=_request(goal="篡改后的另一项练习"),
            )

    async def test_t2_concurrent_competing_keys_freeze_the_same_focused_task(self) -> None:
        async def prepare(index):
            return await self.store.prepare_start(
                "alice",
                "create",
                f"competing-key-{index:02d}",
                _request(goal=f"练习 {index}"),
            )

        decisions = await asyncio.gather(*[prepare(index) for index in range(8)])
        self.assertEqual(len({item.task["task_id"] for item in decisions}), 1)
        self.assertEqual(sum(item.lease is not None for item in decisions), 1)
        owner = next(item for item in decisions if item.lease is not None)
        await self.store.bind_engine(
            owner.lease,
            engine_ref="quiz-race-completed",
            engine_revision=1,
            engine_expires_at=self.now + 3600,
            state="completed",
            progress={"answered": 1, "total": 1, "score": 1.0},
        )
        replayed = await asyncio.gather(*[prepare(index) for index in range(8)])
        self.assertEqual(
            {item.task["task_id"] for item in replayed},
            {owner.task["task_id"]},
        )
        self.assertTrue(all(item.lease is None for item in replayed))

    async def test_t2_concurrent_same_key_creates_one_start_lease(self) -> None:
        decisions = await asyncio.gather(*[self._prepare() for _ in range(8)])
        self.assertEqual(len({item.task["task_id"] for item in decisions}), 1)
        self.assertEqual(sum(item.lease is not None for item in decisions), 1)

    async def test_t3_expired_lease_can_only_reconcile_and_stale_worker_is_fenced(self) -> None:
        first = await self._prepare()
        await self.store.mark_start_uncertain(first.lease)
        pending_context = await self.store.get_start_context("alice", first.task["task_id"])
        self.assertEqual(pending_context["start_request"]["goal"], "复习动态规划")
        self.now += 6
        reconcile = await self.store.claim_reconcile("alice", first.task["task_id"])
        self.assertIsNotNone(reconcile)

        with self.assertRaises(TutorTaskLeaseLostError):
            await self.store.bind_engine(
                first.lease,
                engine_ref="late-engine",
                engine_revision=1,
                engine_expires_at=self.now + 60,
                state="active",
                progress={},
            )

        recovered = await self.store.apply_reconcile(
            reconcile,
            {
                "engine_ref": "canonical-engine",
                "engine_revision": 1,
                "engine_expires_at": self.now + 3600,
                "state": "active",
                "progress": {"answered": 0, "total": 3},
            },
        )
        self.assertEqual(recovered["task_id"], first.task["task_id"])
        self.assertEqual(recovered["engine_ref"], "canonical-engine")
        self.assertEqual(
            await self.store.get_start_context("alice", first.task["task_id"]),
            {"start_request": None, "engine_start_key": None},
        )

    async def test_t3_reconcile_deadline_clears_temporary_intent(self) -> None:
        first = await self._prepare()
        await self.store.mark_start_uncertain(first.lease)
        self.now += 61
        with self.assertRaisesRegex(TutorTaskConflictError, "reconcile_window_expired"):
            await self.store.claim_reconcile("alice", first.task["task_id"])
        self.assertEqual(
            await self.store.get_start_context("alice", first.task["task_id"]),
            {"start_request": None, "engine_start_key": None},
        )

    async def test_t4_list_is_read_only_and_identical_reconcile_does_not_reannounce(self) -> None:
        _decision, active = await self._active_task()
        before = await self.store.get_task("alice", active["task_id"])
        listed = await self.store.list_tasks("alice", thread_id="thread-a")
        after = await self.store.get_task("alice", active["task_id"])
        self.assertEqual(listed, [before])
        self.assertEqual(after, before)

        lease = await self.store.claim_reconcile("alice", active["task_id"])
        completed = await self.store.apply_reconcile(
            lease,
            {
                "engine_ref": "quiz-engine-1",
                "engine_revision": 2,
                "engine_expires_at": self.now + 3600,
                "state": "completed",
                "progress": {"answered": 3, "total": 3, "score": 1.0},
            },
        )
        revision = completed["revision"]
        lease = await self.store.claim_reconcile("alice", active["task_id"])
        replay = await self.store.apply_reconcile(
            lease,
            {
                "engine_ref": "quiz-engine-1",
                "engine_revision": 2,
                "engine_expires_at": self.now + 3600,
                "state": "completed",
                "progress": {"answered": 3, "total": 3, "score": 1.0},
            },
        )
        self.assertEqual(replay["revision"], revision)

    async def test_t5_task_projection_never_contains_goal_or_start_request(self) -> None:
        decision, active = await self._active_task()
        self.assertNotIn("goal", decision.task)
        self.assertNotIn("start_request", active)
        self.assertNotIn("engine_start_key", active)
        reopened = TutorTaskStore(sqlite_path=self.store.sqlite_path, clock=lambda: self.now)
        self.assertEqual(await reopened.get_task("alice", active["task_id"]), active)
        self.assertIsNone(await reopened.get_task("bob", active["task_id"]))
        self.assertEqual(
            await reopened.get_start_context("alice", active["task_id"]),
            {"start_request": None, "engine_start_key": None},
        )

        lease = await self.store.claim_reconcile("alice", active["task_id"])
        with self.assertRaisesRegex(ValueError, "invalid task progress"):
            await self.store.apply_reconcile(
                lease,
                {
                    "engine_ref": "quiz-engine-1",
                    "engine_revision": 2,
                    "engine_expires_at": self.now + 3600,
                    "state": "active",
                    "progress": {"citations": [{"title": "x", "secret": "answer"}]},
                },
            )

    async def test_t6_expired_unavailable_and_hidden_tasks_are_distinct(self) -> None:
        _decision, active = await self._active_task()
        lease = await self.store.claim_reconcile("alice", active["task_id"])
        expired = await self.store.apply_reconcile(
            lease,
            {
                "engine_ref": "quiz-engine-1",
                "engine_revision": 1,
                "engine_expires_at": self.now,
                "state": "expired",
                "progress": {"answered": 1, "total": 3},
            },
        )
        self.assertEqual(expired["state"], "expired")
        self.assertEqual(await self.store.list_tasks("alice", active=True), [])
        hidden = await self.store.hide_task("alice", active["task_id"])
        self.assertEqual(hidden["state"], "expired")
        self.assertEqual(await self.store.list_tasks("alice"), [])
        self.assertIsNotNone(await self.store.get_task("alice", active["task_id"]))

    async def test_t6_active_filter_excludes_elapsed_engine_without_mutating_card(self) -> None:
        _decision, active = await self._active_task()
        self.now = active["engine_expires_at"]
        self.assertEqual(await self.store.list_tasks("alice", active=True), [])
        listed = await self.store.list_tasks("alice")
        self.assertEqual(listed[0]["state"], "expired")
        self.assertEqual(await self.store.list_tasks("alice", active=False), listed)
        unchanged = await self.store.get_task("alice", active["task_id"])
        self.assertEqual(unchanged["state"], "active")

    async def test_hidden_task_releases_focus_and_late_event_cannot_take_it_back(self) -> None:
        _decision, old = await self._active_task(kind="adaptive")
        await self.store.hide_task("alice", old["task_id"])
        new = await self._prepare(
            key="new-focus-key-02",
            request=_request(kind="adaptive", goal="新的练习"),
        )
        self.assertIsNotNone(new.lease)
        self.assertNotEqual(new.task["task_id"], old["task_id"])

        advanced = await self.store.advance_engine_ref(
            "alice",
            old["task_id"],
            expected_engine_ref="adaptive-engine-1",
            expected_engine_revision=1,
            engine_ref="adaptive-engine-late",
            engine_revision=2,
            engine_expires_at=self.now + 3600,
            state="active",
            progress={"turn": 2},
        )
        self.assertEqual(advanced["engine_ref"], "adaptive-engine-late")
        contender = await self._prepare(
            key="third-focus-key-03",
            request=_request(kind="adaptive", goal="第三项"),
        )
        self.assertEqual(contender.task["task_id"], new.task["task_id"])

    async def test_terminal_task_cannot_be_reconciled_back_to_active(self) -> None:
        _decision, active = await self._active_task()
        lease = await self.store.claim_reconcile("alice", active["task_id"])
        completed = await self.store.apply_reconcile(
            lease,
            {
                "engine_ref": "quiz-engine-1",
                "engine_revision": 2,
                "engine_expires_at": self.now + 3600,
                "state": "completed",
                "progress": {"answered": 3, "total": 3, "score": 1.0},
            },
        )
        lease = await self.store.claim_reconcile("alice", active["task_id"])
        with self.assertRaisesRegex(TutorTaskConflictError, "terminal_state"):
            await self.store.apply_reconcile(
                lease,
                {
                    "engine_ref": "quiz-engine-1",
                    "engine_revision": 1,
                    "engine_expires_at": self.now + 3600,
                    "state": "active",
                    "progress": {"answered": 2, "total": 3},
                },
            )
        with self.assertRaisesRegex(TutorTaskConflictError, "stale_engine"):
            await self.store.apply_reconcile(
                lease,
                {
                    "engine_ref": "quiz-engine-1",
                    "engine_revision": 1,
                    "engine_expires_at": self.now + 3600,
                    "state": "completed",
                    "progress": {"answered": 2, "total": 3, "score": 0.5},
                },
            )
        self.assertEqual(
            (await self.store.get_task("alice", completed["task_id"]))["state"],
            "completed",
        )

    async def test_sqlite_work_runs_off_the_event_loop(self) -> None:
        entered = threading.Event()
        release = threading.Event()
        original = self.store._get_task_sync

        def blocked(subject, task_id):
            entered.set()
            release.wait(timeout=2)
            return original(subject, task_id)

        self.store._get_task_sync = blocked
        pending = asyncio.create_task(self.store.get_task("alice", "missing"))
        self.assertTrue(await asyncio.to_thread(entered.wait, 1))
        await asyncio.sleep(0)
        self.assertFalse(pending.done())
        release.set()
        self.assertIsNone(await pending)

    async def test_t7_engine_successor_cas_preserves_stable_task_and_rejects_late_response(self) -> None:
        _decision, active = await self._active_task(kind="adaptive")
        advanced = await self.store.advance_engine_ref(
            "alice",
            active["task_id"],
            expected_engine_ref="adaptive-engine-1",
            expected_engine_revision=1,
            engine_ref="adaptive-engine-2",
            engine_revision=2,
            engine_expires_at=self.now + 3600,
            state="awaiting_user",
            progress={"turn": 2, "question": "下一步？"},
        )
        self.assertEqual(advanced["task_id"], active["task_id"])
        self.assertEqual(advanced["engine_ref"], "adaptive-engine-2")

        with self.assertRaisesRegex(TutorTaskConflictError, "stale_engine"):
            await self.store.advance_engine_ref(
                "alice",
                active["task_id"],
                expected_engine_ref="adaptive-engine-1",
                expected_engine_revision=1,
                engine_ref="late-engine",
                engine_revision=2,
                engine_expires_at=self.now + 3600,
                state="active",
                progress={"turn": 1},
            )
        found = await self.store.find_engine("alice", "adaptive", "adaptive-engine-2")
        self.assertEqual(found["task_id"], active["task_id"])
        self.assertIsNone(await self.store.find_engine("bob", "adaptive", "adaptive-engine-2"))


if __name__ == "__main__":
    unittest.main()
