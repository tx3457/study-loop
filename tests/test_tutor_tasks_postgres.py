"""PostgreSQL parity checks; enabled only with an explicit disposable test DB."""

from __future__ import annotations

import asyncio
import os
import unittest
import uuid

from services.tutor_tasks import TutorTaskStore


TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")


def _request(thread_id: str) -> dict:
    return {
        "thread_id": thread_id,
        "kind": "quiz",
        "document_id": "synthetic.md",
        "knowledge_base_id": None,
        "goal": "synthetic PostgreSQL parity check",
        "count": 1,
        "context_memory_allowed": False,
        "learning_write_policy": "graded_evidence_only",
        "web_enabled": False,
        "goal_id": None,
        "scope_version": None,
    }


@unittest.skipUnless(TEST_DATABASE_URL, "TEST_DATABASE_URL is not configured")
class TutorTaskPostgresTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_workers_share_one_fenced_start(self) -> None:
        subject = "pg-tutor-" + uuid.uuid4().hex
        thread_id = "thread_" + uuid.uuid4().hex
        key = "key_" + uuid.uuid4().hex
        stores = [TutorTaskStore(database_url=TEST_DATABASE_URL) for _ in range(4)]
        decisions = await asyncio.gather(*[
            store.prepare_start(subject, "create", key, _request(thread_id))
            for store in stores
        ])
        self.assertEqual(len({decision.task["task_id"] for decision in decisions}), 1)
        self.assertEqual(sum(decision.lease is not None for decision in decisions), 1)

    async def test_competing_keys_keep_read_only_receipts_after_focus_completes(self) -> None:
        subject = "pg-tutor-" + uuid.uuid4().hex
        thread_id = "thread_" + uuid.uuid4().hex
        stores = [TutorTaskStore(database_url=TEST_DATABASE_URL) for _ in range(4)]
        keys = ["key_" + uuid.uuid4().hex for _ in stores]
        requests = [
            _request(thread_id) | {"goal": f"competing intent {index}"}
            for index in range(len(stores))
        ]
        decisions = await asyncio.gather(*[
            store.prepare_start(subject, "create", key, request)
            for store, key, request in zip(stores, keys, requests, strict=True)
        ])
        task_ids = {decision.task["task_id"] for decision in decisions}
        self.assertEqual(len(task_ids), 1)
        owner = next(decision for decision in decisions if decision.lease is not None)
        await stores[0].bind_engine(
            owner.lease,
            engine_ref="engine_" + uuid.uuid4().hex,
            engine_revision=1,
            engine_expires_at=2_000_000_000.0,
            state="completed",
            progress={"answered": 1, "total": 1, "score": 1.0},
        )
        replayed = await asyncio.gather(*[
            store.prepare_start(subject, "create", key, request)
            for store, key, request in zip(stores, keys, requests, strict=True)
        ])
        self.assertEqual({item.task["task_id"] for item in replayed}, task_ids)
        self.assertTrue(all(item.lease is None for item in replayed))

    async def test_reopen_preserves_owner_and_engine_boundaries(self) -> None:
        subject = "pg-tutor-" + uuid.uuid4().hex
        thread_id = "thread_" + uuid.uuid4().hex
        store = TutorTaskStore(database_url=TEST_DATABASE_URL)
        decision = await store.prepare_start(
            subject,
            "create",
            "key_" + uuid.uuid4().hex,
            _request(thread_id),
        )
        task = await store.bind_engine(
            decision.lease,
            engine_ref="engine_" + uuid.uuid4().hex,
            engine_revision=1,
            engine_expires_at=2_000_000_000.0,
            state="active",
            progress={"answered": 0, "total": 1},
        )
        reopened = TutorTaskStore(database_url=TEST_DATABASE_URL)
        self.assertEqual(await reopened.get_task(subject, task["task_id"]), task)
        self.assertIsNone(await reopened.get_task("other-owner", task["task_id"]))
        self.assertEqual(
            (await reopened.find_engine(subject, "quiz", task["engine_ref"]))["task_id"],
            task["task_id"],
        )


if __name__ == "__main__":
    unittest.main()
