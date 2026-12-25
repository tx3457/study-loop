import unittest
import uuid
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from routers import learning_backup
from services.auth import require_user_id


def _snapshot(*, text: str = "确认后的私人笔记") -> dict:
    return {
        "version": 1,
        "notes": [
            {
                "id": "note-1",
                "text": text,
                "documentId": None,
                "conversationId": "conversation-1",
                "confirmed": True,
                "createdAt": "2026-12-25T00:00:00.000Z",
                "updatedAt": "2026-12-25T00:01:00.000Z",
            }
        ],
        "courses": [
            {
                "id": "course-1",
                "name": "检索增强生成",
                "goal": "",
                "documentIds": ["notes.md"],
            }
        ],
    }


class TestLearningBackup(unittest.TestCase):
    def setUp(self) -> None:
        self.subject = [f"backup-user-{uuid.uuid4().hex}"]
        app = FastAPI()
        app.include_router(learning_backup.router)
        app.dependency_overrides[require_user_id] = lambda: self.subject[0]
        self.client = TestClient(app, raise_server_exceptions=False)

    def tearDown(self) -> None:
        self.client.close()

    def test_empty_get_put_replay_and_get_round_trip(self):
        self.assertEqual(
            self.client.get("/learning-backup").json(),
            {"revision": 0, "snapshot": None},
        )

        request = {"expected_revision": 0, "snapshot": _snapshot()}
        first = self.client.put("/learning-backup", json=request)
        replay = self.client.put("/learning-backup", json=request)
        fetched = self.client.get("/learning-backup")

        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.json(), {"revision": 1, "snapshot": _snapshot()})
        self.assertEqual(replay.json(), first.json())
        self.assertEqual(fetched.json(), first.json())

    def test_compare_and_swap_rejects_stale_different_content(self):
        first = self.client.put(
            "/learning-backup",
            json={"expected_revision": 0, "snapshot": _snapshot()},
        )
        stale = self.client.put(
            "/learning-backup",
            json={"expected_revision": 0, "snapshot": _snapshot(text="冲突写入")},
        )
        impossible_replay = self.client.put(
            "/learning-backup",
            json={"expected_revision": 99, "snapshot": _snapshot()},
        )

        self.assertEqual(first.status_code, 200)
        self.assertEqual(stale.status_code, 409)
        self.assertEqual(impossible_replay.status_code, 409)
        self.assertNotIn("确认后的私人笔记", stale.text)
        self.assertEqual(self.client.get("/learning-backup").json(), first.json())

    def test_delete_increments_revision_and_same_retry_is_idempotent(self):
        created = self.client.put(
            "/learning-backup",
            json={"expected_revision": 0, "snapshot": _snapshot()},
        ).json()

        deleted = self.client.delete(
            "/learning-backup", params={"expected_revision": created["revision"]}
        )
        replay = self.client.delete(
            "/learning-backup", params={"expected_revision": created["revision"]}
        )

        self.assertEqual(deleted.json(), {"revision": 2, "snapshot": None})
        self.assertEqual(replay.json(), deleted.json())
        self.assertEqual(self.client.get("/learning-backup").json(), deleted.json())

    def test_backup_is_isolated_by_authenticated_subject(self):
        alice = self.subject[0]
        self.client.put(
            "/learning-backup",
            json={"expected_revision": 0, "snapshot": _snapshot()},
        )
        self.subject[0] = f"other-{uuid.uuid4().hex}"

        self.assertEqual(
            self.client.get("/learning-backup").json(),
            {"revision": 0, "snapshot": None},
        )
        self.subject[0] = alice
        self.assertEqual(self.client.get("/learning-backup").json()["revision"], 1)

    def test_strict_schema_rejects_unconfirmed_extra_and_duplicate_ids(self):
        unconfirmed = _snapshot()
        unconfirmed["notes"][0]["confirmed"] = False
        extra = _snapshot()
        extra["notes"][0]["secret"] = "must not be accepted"
        duplicate = _snapshot()
        duplicate["notes"].append(dict(duplicate["notes"][0]))

        for snapshot in (unconfirmed, extra, duplicate):
            with self.subTest(snapshot=snapshot):
                response = self.client.put(
                    "/learning-backup",
                    json={"expected_revision": 0, "snapshot": snapshot},
                )
                self.assertEqual(response.status_code, 422)

    def test_strict_literals_iso_timestamps_and_nonblank_text_are_enforced(self):
        invalid_snapshots = []
        for value in (True, 1.0):
            snapshot = _snapshot()
            snapshot["version"] = value
            invalid_snapshots.append(snapshot)
        confirmed_integer = _snapshot()
        confirmed_integer["notes"][0]["confirmed"] = 1
        invalid_snapshots.append(confirmed_integer)
        for field, value in (
            ("text", "   "),
            ("id", "  "),
            ("createdAt", "not-a-date"),
            ("updatedAt", "2026-12-25T00:01:00"),
        ):
            snapshot = _snapshot()
            snapshot["notes"][0][field] = value
            invalid_snapshots.append(snapshot)

        for snapshot in invalid_snapshots:
            with self.subTest(snapshot=snapshot):
                response = self.client.put(
                    "/learning-backup",
                    json={"expected_revision": 0, "snapshot": snapshot},
                )
                self.assertEqual(response.status_code, 422)

    def test_write_requires_confirmed_durable_persistence_and_retry_reuses_revision(self):
        request = {"expected_revision": 0, "snapshot": _snapshot()}
        ensure = AsyncMock(side_effect=[RuntimeError("disk unavailable"), None])

        with patch.object(learning_backup.memory, "ensure_durable_memory_persistence", ensure):
            failed = self.client.put("/learning-backup", json=request)
            retried = self.client.put("/learning-backup", json=request)

        self.assertEqual(failed.status_code, 500)
        self.assertNotIn("确认后的私人笔记", failed.text)
        self.assertEqual(retried.status_code, 200)
        self.assertEqual(retried.json()["revision"], 1)
        self.assertEqual(ensure.await_count, 2)

    def test_count_and_total_size_limits_are_enforced(self):
        too_many = _snapshot()
        too_many["courses"] = [
            {"id": f"c-{index}", "name": "课程", "goal": "", "documentIds": []}
            for index in range(201)
        ]
        too_large = _snapshot(text="私" * (3_670_016))

        count_response = self.client.put(
            "/learning-backup",
            json={"expected_revision": 0, "snapshot": too_many},
        )
        size_response = self.client.put(
            "/learning-backup",
            json={"expected_revision": 0, "snapshot": too_large},
        )

        self.assertEqual(count_response.status_code, 422)
        self.assertEqual(size_response.status_code, 413)

    def test_delete_cas_conflict_does_not_clear_snapshot(self):
        created = self.client.put(
            "/learning-backup",
            json={"expected_revision": 0, "snapshot": _snapshot()},
        ).json()

        conflict = self.client.delete(
            "/learning-backup", params={"expected_revision": 0}
        )

        self.assertEqual(conflict.status_code, 409)
        self.assertEqual(self.client.get("/learning-backup").json(), created)

    def test_router_is_mounted_on_main_application(self):
        from main import app as main_app

        methods_by_path = {
            (route.path, method)
            for route in main_app.routes
            for method in getattr(route, "methods", set())
        }
        self.assertIn(("/learning-backup", "GET"), methods_by_path)
        self.assertIn(("/learning-backup", "PUT"), methods_by_path)
        self.assertIn(("/learning-backup", "DELETE"), methods_by_path)


if __name__ == "__main__":
    unittest.main()
