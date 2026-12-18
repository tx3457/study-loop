"""R4 & R9 tests: local snapshot concurrency coordination, coalescing, and error semantics.

Covers:
  - Event-pinned 2-commit interleaving: neither commit fails falsely nor writes partial state.
  - 2, 3, and 4 simultaneous commits all succeed, coalesce redundant full-store writes,
    and reload bit-exact sessions, mastery, weak points, and review schedule from disk.
  - Bounded online wait releases _STORE_LOCK (no deadlock) and avoids busy-waiting.
  - Explicit distinction between mid-commit deferral and real disk I/O errors (no false success).
  - Shutdown timeout preserves baseline snapshot and writes recoverable pending sidecar.
  - PostgreSQL mode retains snapshot no-op semantics.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from langgraph.store.memory import InMemoryStore

import services.memory as memory
import services.memory_persist as memory_persist
import services.srs as srs
from models.grader import GradingReport, QuestionGrade
from models.quiz import Question


def _sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _report(
    session_id: str,
    *,
    wrong: bool = False,
    point: str = "链式法则",
) -> GradingReport:
    return GradingReport(
        session_id=session_id,
        total=1,
        correct=0 if wrong else 1,
        score=0.0 if wrong else 1.0,
        grades=[
            QuestionGrade(
                index=0,
                question=f"题目-{session_id}",
                user_answer="0" if wrong else "1",
                correct_answer="1",
                is_correct=not wrong,
                knowledge_gap=point if wrong else None,
            )
        ],
    )


def _question(source: str = "chunk-1") -> Question:
    return Question(
        question="求复合函数导数",
        answer="1",
        explanation="使用链式法则",
        options=["0", "1"],
        source=source,
        type="choice",
    )


class TestSnapshotConcurrency(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.snap_path = Path(self.temp_dir.name) / "memory_snapshot.json"

        self.store_patch = patch.object(memory, "store", InMemoryStore())
        self.store_patch.start()
        self.addCleanup(self.store_patch.stop)

        self.snap_patch = patch.object(
            memory_persist, "snapshot_path", return_value=str(self.snap_path)
        )
        self.snap_patch.start()
        self.addCleanup(self.snap_patch.stop)

        self.env_patch = patch.dict(
            os.environ,
            {"DATABASE_URL": "", "MEMORY_SNAPSHOT_PATH": str(self.snap_path)},
        )
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)

        memory._reset_memory_commit_lifecycle_for_tests()
        self.addCleanup(memory._reset_memory_commit_lifecycle_for_tests)

    async def test_interleaved_two_commits_wait_for_complete_state_and_never_write_partial(self):
        """Event-pinned interleaving: commit A finishes mutations while commit B is mid-flight.

        Commit A's online persistence waits boundedly without holding _STORE_LOCK,
        never writes a half-written commit B to disk, and once commit B finishes,
        both succeed and reload exact sessions, mastery, and review schedule.
        """
        commit_b_mid_flight = asyncio.Event()
        release_commit_b = asyncio.Event()
        commit_a_reached_persist = asyncio.Event()

        orig_semantic = memory.update_semantic_memory
        orig_ensure = memory.ensure_durable_memory_persistence
        written_snapshots: list[dict] = []
        orig_atomic_write = memory_persist.atomic_write_text

        def recording_atomic_write(target_path: str, content: str, **kwargs):
            if os.path.abspath(target_path) == os.path.abspath(str(self.snap_path)):
                written_snapshots.append(json.loads(content))
            return orig_atomic_write(target_path, content, **kwargs)

        async def pinned_semantic(user_id: str, report: GradingReport, document_id: str):
            if report.session_id == "sess-b":
                commit_b_mid_flight.set()
                # Wait until commit A is actively waiting on snapshot persistence
                # before releasing commit B, proving _STORE_LOCK is not held while waiting.
                await asyncio.wait_for(release_commit_b.wait(), timeout=3.0)
            return await orig_semantic(user_id, report, document_id)

        async def observing_ensure(*args, **kwargs):
            commit_a_reached_persist.set()
            return await orig_ensure(*args, **kwargs)

        async def orchestrate_release():
            await asyncio.wait_for(commit_b_mid_flight.wait(), timeout=2.0)
            await asyncio.wait_for(commit_a_reached_persist.wait(), timeout=2.0)
            # Yield briefly so commit A enters the coordinator wait before B completes.
            await asyncio.sleep(0.02)
            # Direct non-waiting snapshot must still refuse partial state while B is mid-flight.
            direct = await memory_persist.persist_snapshot_detailed(str(self.snap_path))
            self.assertEqual(direct.status, "deferred_mid_commit")
            self.assertEqual(written_snapshots, [])
            release_commit_b.set()

        with (
            patch.object(memory, "update_semantic_memory", pinned_semantic),
            patch.object(memory, "ensure_durable_memory_persistence", observing_ensure),
            patch.object(memory_persist, "atomic_write_text", recording_atomic_write),
        ):
            task_b = asyncio.create_task(
                memory.commit_learning_memory(
                    "user-b",
                    _report("sess-b", wrong=True, point="积分换元"),
                    "B.pdf",
                    questions=[_question()],
                )
            )
            await asyncio.wait_for(commit_b_mid_flight.wait(), timeout=2.0)

            task_a = asyncio.create_task(
                memory.commit_learning_memory(
                    "user-a",
                    _report("sess-a", wrong=True, point="链式法则"),
                    "A.pdf",
                    questions=[_question()],
                )
            )
            releaser = asyncio.create_task(orchestrate_release())
            await asyncio.gather(task_a, task_b, releaser)

        # No snapshot written during the run may contain B's episodic brief without B's mastery/schedule.
        self.assertGreaterEqual(len(written_snapshots), 1)
        for snap in written_snapshots:
            by_ns = {(tuple(item["ns"]), item["key"]): item["value"] for item in snap["items"]}
            has_b_source = (("users", "user-b", "session_sources"), "sess-b") in by_ns
            has_b_mastery = (("users", "user-b", "mastery"), "current") in by_ns
            has_b_review = (("users", "user-b", srs._REVIEW_BANK), "current") in by_ns
            self.assertEqual(has_b_source, has_b_mastery)
            self.assertEqual(has_b_source, has_b_review)

        # Reload from disk into a clean InMemoryStore and verify every item for A and B.
        memory.store = InMemoryStore()
        loaded = memory_persist.load_snapshot(str(self.snap_path))
        self.assertGreater(loaded, 0)

        self.assertEqual(await memory.get_user_session_count("user-a", "A.pdf"), 1)
        self.assertEqual(await memory.get_mastery("user-a", "A.pdf"), 0.0)
        self.assertEqual(await memory.get_weak_points("user-a", "A.pdf"), ["链式法则"])
        review_a = await memory.read_bank_state("user-a", srs._REVIEW_BANK)
        self.assertTrue(review_a and any(v.get("point") == "链式法则" for v in review_a["items"].values()))

        self.assertEqual(await memory.get_user_session_count("user-b", "B.pdf"), 1)
        self.assertEqual(await memory.get_mastery("user-b", "B.pdf"), 0.0)
        self.assertEqual(await memory.get_weak_points("user-b", "B.pdf"), ["积分换元"])
        review_b = await memory.read_bank_state("user-b", srs._REVIEW_BANK)
        self.assertTrue(review_b and any(v.get("point") == "积分换元" for v in review_b["items"].values()))

    async def test_concurrent_2_3_4_commits_coalesce_and_reload_exact_state(self):
        """2, 3, and 4 simultaneous commits all succeed, coalesce writes, and reload identically."""
        for concurrency in (2, 3, 4):
            with self.subTest(concurrency=concurrency):
                await self._check_concurrent_commits(concurrency)

    async def _check_concurrent_commits(self, concurrency):
        memory.store = InMemoryStore()
        snap_file = Path(self.temp_dir.name) / f"concurrent_{concurrency}.json"
        if snap_file.exists():
            snap_file.unlink()

        arrived = 0
        all_in_mutation = asyncio.Event()
        orig_semantic = memory.update_semantic_memory
        write_calls = 0
        orig_atomic_write = memory_persist.atomic_write_text

        async def barrier_semantic(user_id: str, report: GradingReport, document_id: str):
            nonlocal arrived
            arrived += 1
            if arrived == concurrency:
                all_in_mutation.set()
            await asyncio.wait_for(all_in_mutation.wait(), timeout=3.0)
            return await orig_semantic(user_id, report, document_id)

        def counting_write(target_path: str, content: str, **kwargs):
            nonlocal write_calls
            if os.path.abspath(target_path) == os.path.abspath(str(snap_file)):
                write_calls += 1
            return orig_atomic_write(target_path, content, **kwargs)

        with (
            patch.object(memory_persist, "snapshot_path", return_value=str(snap_file)),
            patch.object(memory, "update_semantic_memory", barrier_semantic),
            patch.object(memory_persist, "atomic_write_text", counting_write),
        ):
            await asyncio.gather(
                *(
                    memory.commit_learning_memory(
                        f"u-{concurrency}-{idx}",
                        _report(
                            f"s-{concurrency}-{idx}",
                            wrong=True,
                            point=f"知识点-{idx}",
                        ),
                        f"doc-{idx}.pdf",
                        questions=[_question()],
                    )
                    for idx in range(concurrency)
                )
            )

        # Coalescing reduces full-store writes below the commit fan-out.
        self.assertGreaterEqual(write_calls, 1)
        self.assertLess(write_calls, concurrency)

        # Reload from disk and compare sessions, mastery, weak points, and review schedule.
        memory.store = InMemoryStore()
        self.assertGreater(memory_persist.load_snapshot(str(snap_file)), 0)
        for idx in range(concurrency):
            uid = f"u-{concurrency}-{idx}"
            doc = f"doc-{idx}.pdf"
            self.assertEqual(await memory.get_user_session_count(uid, doc), 1)
            self.assertEqual(await memory.get_mastery(uid, doc), 0.0)
            self.assertEqual(await memory.get_weak_points(uid, doc), [f"知识点-{idx}"])
            schedule = await memory.read_bank_state(uid, srs._REVIEW_BANK)
            self.assertIsNotNone(schedule)
            self.assertTrue(
                any(
                    item.get("point") == f"知识点-{idx}"
                    and item.get("document_id") == doc
                    for item in schedule["items"].values()
                )
            )

    async def test_online_wait_uses_events_without_busy_polling_and_releases_store_lock(self):
        """Waiting for an active commit must not busy-poll sleep or block _STORE_LOCK."""
        hold_token = object()
        memory._mark_memory_commit_mutating(hold_token, True)
        try:
            loop = asyncio.get_running_loop()
            acquired_in_thread = threading.Event()
            release_done = asyncio.Event()

            def touch_store_and_release():
                if memory._STORE_LOCK.acquire(timeout=1.0):
                    try:
                        memory.store.put(
                            ("users", "lock-probe", "mastery"),
                            "current",
                            {"doc.pdf": 0.9},
                        )
                        acquired_in_thread.set()
                    finally:
                        memory._STORE_LOCK.release()
                memory._mark_memory_commit_mutating(hold_token, False)
                loop.call_soon_threadsafe(release_done.set)

            def schedule_worker():
                threading.Thread(target=touch_store_and_release, daemon=True).start()

            loop.call_later(0.03, schedule_worker)

            with (
                patch("asyncio.sleep", side_effect=AssertionError("busy-wait asyncio.sleep forbidden")),
                patch("time.sleep", side_effect=AssertionError("busy-wait time.sleep forbidden")),
            ):
                result = await memory_persist.persist_snapshot_detailed(
                    str(self.snap_path),
                    wait_timeout_seconds=2.0,
                )

            await asyncio.wait_for(release_done.wait(), timeout=2.0)
            self.assertTrue(acquired_in_thread.is_set())
            self.assertTrue(result.persisted)
            # Sanity: the mutation performed while waiting made it into the flushed snapshot.
            memory.store = InMemoryStore()
            memory_persist.load_snapshot(str(self.snap_path))
            self.assertEqual(await memory.get_mastery("lock-probe", "doc.pdf"), 0.9)
        finally:
            memory._mark_memory_commit_mutating(hold_token, False)

    async def test_cancelled_waiter_does_not_block_peer_snapshot_commit(self):
        """Cancelling one waiting snapshot caller leaves peers able to complete durably."""
        hold_token = object()
        memory._mark_memory_commit_mutating(hold_token, True)
        try:
            waiter_a = asyncio.create_task(
                memory_persist.persist_snapshot_detailed(
                    str(self.snap_path),
                    wait_timeout_seconds=5.0,
                )
            )
            waiter_b = asyncio.create_task(
                memory_persist.persist_snapshot_detailed(
                    str(self.snap_path),
                    wait_timeout_seconds=5.0,
                )
            )
            await asyncio.sleep(0.02)
            waiter_a.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await waiter_a

            memory.store.put(("users", "peer-u", "mastery"), "current", {"doc.pdf": 0.75})
            memory._mark_memory_commit_mutating(hold_token, False)

            res_b = await asyncio.wait_for(waiter_b, timeout=2.0)
            self.assertTrue(res_b.persisted)
            memory.store = InMemoryStore()
            memory_persist.load_snapshot(str(self.snap_path))
            self.assertEqual(await memory.get_mastery("peer-u", "doc.pdf"), 0.75)
        finally:
            memory._mark_memory_commit_mutating(hold_token, False)

    async def test_distinguishes_deferred_mid_commit_from_real_io_error_without_false_success(self):
        """Real disk errors return io_error immediately (never deferred, never false success)."""
        # 1. Mid-commit deferral timeout returns deferred_mid_commit and raises SnapshotPersistenceError.
        blocker = object()
        memory._mark_memory_commit_mutating(blocker, True)
        try:
            deferred = await memory_persist.persist_snapshot_detailed(
                str(self.snap_path),
                wait_timeout_seconds=0.03,
            )
            self.assertEqual(deferred.status, "deferred_mid_commit")
            self.assertFalse(deferred.persisted)
            self.assertIsNone(deferred.error)

            with patch.object(memory, "_MEMORY_SNAPSHOT_WAIT_TIMEOUT_SECONDS", 0.03):
                with self.assertRaises(memory_persist.SnapshotPersistenceError) as raised:
                    await memory.ensure_durable_memory_persistence()
            self.assertEqual(raised.exception.reason, "deferred_mid_commit")
        finally:
            memory._mark_memory_commit_mutating(blocker, False)

        # 2. Real disk I/O failure returns io_error immediately (no commit wait) and never claims success.
        with patch.object(
            memory_persist,
            "atomic_write_text",
            side_effect=OSError("disk full"),
        ):
            t0 = time.monotonic()
            io_res = await memory_persist.persist_snapshot_detailed(
                str(self.snap_path),
                wait_timeout_seconds=5.0,
            )
            elapsed = time.monotonic() - t0
            self.assertEqual(io_res.status, "io_error")
            self.assertFalse(io_res.persisted)
            self.assertEqual(io_res.error_type, "OSError")
            self.assertIsInstance(io_res.error, OSError)
            self.assertLess(elapsed, 1.0)

            with self.assertRaises(memory_persist.SnapshotPersistenceError) as raised_io:
                await memory.commit_learning_memory(
                    "io-fail-user",
                    _report("io-fail-sess"),
                    "A.pdf",
                    questions=[_question()],
                )
            self.assertEqual(raised_io.exception.reason, "io_error")
            self.assertIsInstance(raised_io.exception.__cause__, OSError)

    async def test_shutdown_timeout_preserves_baseline_and_pg_mode_remains_noop(self):
        """Shutdown timeout preserves baseline snapshot + pending file; PG mode stays no-op."""
        await memory.commit_learning_memory(
            "base-user",
            _report("base-sess"),
            "A.pdf",
            questions=[_question()],
        )
        baseline_sha = _sha256_file(self.snap_path)

        entered = asyncio.Event()
        allow = asyncio.Event()
        orig_semantic = memory.update_semantic_memory

        async def stuck_semantic(*args, **kwargs):
            entered.set()
            await allow.wait()
            return await orig_semantic(*args, **kwargs)

        try:
            with (
                patch.object(memory, "update_semantic_memory", stuck_semantic),
                patch.object(memory, "_MEMORY_COMMIT_CANCEL_DRAIN_TIMEOUT_SECONDS", 0.01),
            ):
                caller = asyncio.create_task(
                    memory.commit_learning_memory(
                        "stuck-user",
                        _report("stuck-sess", wrong=True),
                        "A.pdf",
                        questions=[_question()],
                    )
                )
                await asyncio.wait_for(entered.wait(), timeout=2.0)
                caller.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await caller

                with self.assertRaises(memory.MemoryShutdownTimeoutError) as timeout_exc:
                    await memory.shutdown_memory_commits(timeout_seconds=0.03)
                self.assertTrue(timeout_exc.exception.snapshot_preserved)
                self.assertEqual(_sha256_file(self.snap_path), baseline_sha)
                pending_file = Path(memory_persist.pending_commits_path(str(self.snap_path)))
                self.assertTrue(pending_file.exists())
        finally:
            with patch.object(memory, "persist_memory_snapshot", AsyncMock(return_value=True)):
                allow.set()
                if memory._BACKGROUND_MEMORY_COMMITS:
                    await asyncio.gather(
                        *list(memory._BACKGROUND_MEMORY_COMMITS),
                        return_exceptions=True,
                    )
            memory._reset_memory_commit_lifecycle_for_tests()

        # PostgreSQL mode: snapshot save is skipped_postgres and ensure_durable succeeds.
        with (
            patch.object(memory, "DATABASE_URL", "postgresql://stub"),
            patch.dict(os.environ, {"DATABASE_URL": "postgresql://stub"}),
        ):
            pg_result = await memory_persist.persist_snapshot_detailed(
                str(self.snap_path),
                wait_timeout_seconds=1.0,
            )
            self.assertEqual(pg_result.status, "skipped_postgres")
            self.assertFalse(pg_result.persisted)
            await memory.ensure_durable_memory_persistence()


if __name__ == "__main__":
    unittest.main()
