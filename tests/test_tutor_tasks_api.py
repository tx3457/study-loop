"""HTTP boundaries for tutor task creation, recovery, and owner isolation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from chromadb.errors import NotFoundError
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import routers.tutor_tasks as task_router
from services.auth import require_user_id
from services.tutor_tasks import TutorTaskStore


def _body(**overrides) -> dict:
    body = {
        "thread_id": "thread_api_01",
        "kind": "quiz",
        "document_id": "notes.md",
        "knowledge_base_id": None,
        "goal": "复习动态规划",
        "count": 3,
        "context_memory_allowed": True,
        "learning_write_policy": "graded_evidence_only",
        "web_enabled": False,
        "goal_id": None,
        "scope_version": None,
    }
    body.update(overrides)
    return body


class TutorTaskApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.store = TutorTaskStore(
            sqlite_path=str(Path(self.directory.name) / "tasks.sqlite3")
        )
        app = FastAPI()
        app.include_router(task_router.router)
        app.dependency_overrides[require_user_id] = lambda: "alice"
        self.client = TestClient(app, raise_server_exceptions=False)
        self.store_patch = patch.object(task_router, "tutor_tasks", self.store)
        self.store_patch.start()

    def tearDown(self) -> None:
        self.client.close()
        self.store_patch.stop()
        self.directory.cleanup()

    @staticmethod
    def _engine_projection(**overrides):
        value = {
            "engine_ref": "quiz-session-1",
            "engine_revision": 1,
            "engine_expires_at": 1_900_000_000.0,
            "state": "active",
            "progress": {"answered": 0, "total": 3},
        }
        value.update(overrides)
        return value

    def test_disable_each_new_launcher_without_disabling_an_existing_receipt(self):
        with (
            patch.object(task_router, "ensure_document_available", new=AsyncMock()),
            patch.object(task_router.chat_history_store, "bind_tutor_thread", new=AsyncMock()),
            patch.object(task_router, "start_task", new=AsyncMock(return_value=self._engine_projection())) as start,
            patch.dict("os.environ", {"TUTOR_ADAPTIVE_ENABLED": "1", "TUTOR_RESEARCH_ENABLED": "0"}),
        ):
            disabled = self.client.get("/tutor/tasks").json()["disabled_kinds"]
            self.assertEqual(disabled, ["autonomous"])
            headers = {"Idempotency-Key": "enabled-adaptive-key"}
            body = _body(kind="adaptive")
            created = self.client.post("/tutor/tasks", json=body, headers=headers)
            self.assertEqual(created.status_code, 200, created.text)
            with patch.dict("os.environ", {"TUTOR_ADAPTIVE_ENABLED": "false", "TUTOR_RESEARCH_ENABLED": "1"}):
                self.assertEqual(self.client.get("/tutor/tasks").json()["disabled_kinds"], ["adaptive"])
                self.assertEqual(self.client.post("/tutor/tasks", json=body, headers=headers).json(), created.json())
                blocked = self.client.post("/tutor/tasks", json=body, headers={"Idempotency-Key": "disabled-new-key"})
                self.assertEqual(blocked.status_code, 409)
            start.assert_awaited_once()

    def test_create_replay_and_list_do_not_repeat_engine_or_reconcile(self) -> None:
        with (
            patch.object(task_router, "ensure_document_available", new=AsyncMock()),
            patch.object(task_router.chat_history_store, "bind_tutor_thread", new=AsyncMock()),
            patch.object(
                task_router, "get_memory_controls_fail_closed",
                new=AsyncMock(return_value=({"revision": 3, "paused_documents": {}}, False)),
            ),
            patch.object(
                task_router, "start_task", new=AsyncMock(return_value=self._engine_projection())
            ) as start,
            patch.object(task_router, "reconcile_task", new=AsyncMock()) as reconcile,
        ):
            created = self.client.post(
                "/tutor/tasks", json=_body(), headers={"Idempotency-Key": "api-create-key-01"}
            )
            replay = self.client.post(
                "/tutor/tasks", json=_body(), headers={"Idempotency-Key": "api-create-key-01"}
            )
            listed = self.client.get("/tutor/tasks", params={"active": "true"})

        self.assertEqual(created.status_code, 200, created.text)
        self.assertEqual(replay.json(), created.json())
        self.assertEqual(listed.json(), {"items": [created.json()]})
        self.assertEqual(start.await_count, 1)
        reconcile.assert_not_awaited()
        self.assertNotIn("goal", created.json())

    def test_request_policy_is_fail_closed_before_any_engine_call(self) -> None:
        invalid = [
            _body(engine_ref="forged"),
            _body(kind="quiz", learning_write_policy="none"),
            _body(kind="adaptive", document_id=None),
            _body(
                kind="autonomous", document_id="notes.md", learning_write_policy="none",
                web_enabled=True,
            ),
            _body(
                kind="autonomous", document_id="notes.md", knowledge_base_id="kb-1",
                learning_write_policy="none",
            ),
            _body(goal_id="goal-only", scope_version=None),
            _body(goal_id=None, scope_version=1),
            _body(goal_id="goal-zero", scope_version=0),
        ]
        with patch.object(task_router, "start_task", new=AsyncMock()) as start:
            responses = [
                self.client.post(
                    "/tutor/tasks",
                    json=body,
                    headers={"Idempotency-Key": f"invalid-policy-{index:02d}"},
                )
                for index, body in enumerate(invalid)
            ]
        self.assertTrue(all(response.status_code in {400, 422} for response in responses))
        start.assert_not_awaited()

    def test_dispatch_4xx_marks_failed_and_releases_thread_focus(self) -> None:
        common = (
            patch.object(task_router, "ensure_document_available", new=AsyncMock()),
            patch.object(task_router.chat_history_store, "bind_tutor_thread", new=AsyncMock()),
            patch.object(
                task_router, "get_memory_controls_fail_closed",
                new=AsyncMock(return_value=({"revision": 1, "paused_documents": {}}, False)),
            ),
        )
        with (
            common[0],
            common[1],
            common[2],
            patch.object(
                task_router,
                "start_task",
                new=AsyncMock(side_effect=HTTPException(409, "scope changed")),
            ),
        ):
            rejected = self.client.post(
                "/tutor/tasks", json=_body(), headers={"Idempotency-Key": "scope-reject-key-01"}
            )
        self.assertEqual(rejected.status_code, 409, rejected.text)
        failed = self.client.get("/tutor/tasks").json()["items"][0]
        self.assertEqual(failed["state"], "failed")

        import asyncio

        self.assertEqual(
            asyncio.run(self.store.get_start_context("alice", failed["task_id"])),
            {"start_request": None, "engine_start_key": None},
        )

        common = (
            patch.object(task_router, "ensure_document_available", new=AsyncMock()),
            patch.object(task_router.chat_history_store, "bind_tutor_thread", new=AsyncMock()),
            patch.object(
                task_router, "get_memory_controls_fail_closed",
                new=AsyncMock(return_value=({"revision": 1, "paused_documents": {}}, False)),
            ),
        )
        with (
            common[0],
            common[1],
            common[2],
            patch.object(
                task_router, "start_task", new=AsyncMock(return_value=self._engine_projection())
            ),
        ):
            retry = self.client.post(
                "/tutor/tasks",
                json=_body(goal="修正范围后重试"),
                headers={"Idempotency-Key": "scope-retry-key-02"},
            )
        self.assertEqual(retry.status_code, 200, retry.text)
        self.assertNotEqual(retry.json()["task_id"], failed["task_id"])

    def test_start_failure_becomes_uncertain_and_reconcile_recovers_without_restart(self) -> None:
        with (
            patch.object(task_router, "ensure_document_available", new=AsyncMock()),
            patch.object(task_router.chat_history_store, "bind_tutor_thread", new=AsyncMock()),
            patch.object(
                task_router, "get_memory_controls_fail_closed",
                new=AsyncMock(return_value=({"revision": 1, "paused_documents": {}}, False)),
            ),
            patch.object(task_router, "start_task", new=AsyncMock(side_effect=TimeoutError)),
        ):
            failed = self.client.post(
                "/tutor/tasks", json=_body(), headers={"Idempotency-Key": "lost-response-key-01"}
            )
        self.assertEqual(failed.status_code, 503, failed.text)
        task = self.client.get("/tutor/tasks").json()["items"][0]
        self.assertEqual(task["state"], "uncertain")

        with (
            patch.object(task_router, "ensure_document_available", new=AsyncMock()),
            patch.object(
                task_router,
                "reconcile_task",
                new=AsyncMock(
                    return_value=self._engine_projection(engine_ref="recovered-session")
                ),
            ) as reconcile,
        ):
            recovered = self.client.post(f"/tutor/tasks/{task['task_id']}/reconcile")
        self.assertEqual(recovered.status_code, 200, recovered.text)
        self.assertEqual(recovered.json()["engine_ref"], "recovered-session")
        reconcile.assert_awaited_once()

    def test_engine_5xx_is_uncertain_but_4xx_remains_failed(self) -> None:
        with (
            patch.object(task_router, "ensure_document_available", new=AsyncMock()),
            patch.object(task_router.chat_history_store, "bind_tutor_thread", new=AsyncMock()),
            patch.object(
                task_router, "get_memory_controls_fail_closed",
                new=AsyncMock(return_value=({"revision": 1, "paused_documents": {}}, False)),
            ),
            patch.object(
                task_router,
                "start_task",
                new=AsyncMock(side_effect=HTTPException(503, "executor unavailable")),
            ),
        ):
            response = self.client.post(
                "/tutor/tasks",
                json=_body(),
                headers={"Idempotency-Key": "engine-http-5xx-key"},
            )
        self.assertEqual(response.status_code, 503, response.text)
        task = self.client.get("/tutor/tasks").json()["items"][0]
        self.assertEqual(task["state"], "uncertain")

        import asyncio

        context = asyncio.run(self.store.get_start_context("alice", task["task_id"]))
        self.assertEqual(context["start_request"]["goal"], "复习动态规划")

    def test_replay_uses_original_request_not_later_memory_controls(self) -> None:
        captured = []

        async def start(_kind, **kwargs):
            captured.append(kwargs["start_request"])
            return self._engine_projection()

        paused_controls = {
            "revision": 7,
            "paused_documents": {"notes.md": {"paused": True}},
        }
        request = _body(context_memory_allowed=True)
        key = {"Idempotency-Key": "frozen-permission-key-01"}
        with (
            patch.object(task_router, "ensure_document_available", new=AsyncMock()),
            patch.object(task_router.chat_history_store, "bind_tutor_thread", new=AsyncMock()),
            patch.object(
                task_router, "get_memory_controls_fail_closed",
                new=AsyncMock(return_value=(paused_controls, False)),
            ),
            patch.object(task_router, "start_task", new=AsyncMock(side_effect=start)) as engine,
        ):
            created = self.client.post("/tutor/tasks", json=request, headers=key)
        self.assertEqual(created.status_code, 200, created.text)
        self.assertFalse(created.json()["context_memory_allowed"])
        self.assertFalse(captured[0]["context_memory_allowed"])

        with (
            patch.object(
                task_router,
                "ensure_document_available",
                new=AsyncMock(side_effect=AssertionError("replay revalidated material")),
            ),
            patch.object(
                task_router,
                "get_memory_controls_fail_closed",
                new=AsyncMock(side_effect=AssertionError("replay reread controls")),
            ),
            patch.object(
                task_router,
                "start_task",
                new=AsyncMock(side_effect=AssertionError("replay restarted engine")),
            ),
        ):
            replay = self.client.post("/tutor/tasks", json=request, headers=key)
        self.assertEqual(replay.status_code, 200, replay.text)
        self.assertEqual(replay.json(), created.json())
        self.assertEqual(engine.await_count, 1)

        changed_original = self.client.post(
            "/tutor/tasks",
            json={**request, "context_memory_allowed": False},
            headers=key,
        )
        self.assertEqual(changed_original.status_code, 409, changed_original.text)

    def test_other_subject_cannot_read_reconcile_or_hide_task(self) -> None:
        async def seed():
            decision = await self.store.prepare_start(
                "alice", "create", "owner-seed-key-01", _body()
            )
            return await self.store.bind_engine(
                decision.lease, **self._engine_projection()
            )

        import asyncio

        task = asyncio.run(seed())
        self.client.app.dependency_overrides[require_user_id] = lambda: "bob"
        with patch.object(task_router, "reconcile_task", new=AsyncMock()) as reconcile:
            self.assertEqual(self.client.get("/tutor/tasks").json(), {"items": []})
            self.assertEqual(
                self.client.post(f"/tutor/tasks/{task['task_id']}/reconcile").status_code,
                404,
            )
            self.assertEqual(
                self.client.post(f"/tutor/tasks/{task['task_id']}/hide").status_code,
                404,
            )
        reconcile.assert_not_awaited()

    def test_reconcile_rechecks_document_before_reading_engine(self) -> None:
        async def seed():
            decision = await self.store.prepare_start(
                "alice", "create", "recheck-seed-key-01", _body()
            )
            return await self.store.bind_engine(decision.lease, **self._engine_projection())

        import asyncio

        task = asyncio.run(seed())
        with (
            patch.object(
                task_router, "ensure_document_available",
                new=AsyncMock(side_effect=NotFoundError("deleted")),
            ),
            patch.object(task_router, "reconcile_task", new=AsyncMock()) as reconcile,
        ):
            response = self.client.post(f"/tutor/tasks/{task['task_id']}/reconcile")
        self.assertEqual(response.status_code, 404, response.text)
        reconcile.assert_not_awaited()

    def test_hide_only_removes_card_and_keeps_engine_authorization(self) -> None:
        async def seed():
            decision = await self.store.prepare_start(
                "alice", "create", "hide-seed-key-01", _body()
            )
            return await self.store.bind_engine(
                decision.lease, **self._engine_projection()
            )

        import asyncio

        task = asyncio.run(seed())
        hidden = self.client.post(f"/tutor/tasks/{task['task_id']}/hide")
        self.assertEqual(hidden.status_code, 200, hidden.text)
        self.assertEqual(hidden.json()["state"], "active")
        self.assertEqual(self.client.get("/tutor/tasks").json(), {"items": []})
        self.assertIsNotNone(
            asyncio.run(self.store.find_engine("alice", "quiz", "quiz-session-1"))
        )

    def test_completed_thread_cannot_silently_switch_knowledge_base_scope(self) -> None:
        first = _body(
            kind="autonomous",
            document_id=None,
            knowledge_base_id="kb-one",
            learning_write_policy="none",
        )
        second = {**first, "knowledge_base_id": "kb-two", "goal": "换一个库"}
        projection = self._engine_projection(
            engine_ref="search-result-1",
            state="completed",
            progress={"summary": "done"},
        )
        with (
            patch.object(task_router.knowledge_client, "get_scope", new=AsyncMock()),
            patch.object(task_router.chat_history_store, "bind_tutor_thread", new=AsyncMock()),
            patch.object(
                task_router, "get_memory_controls_fail_closed",
                new=AsyncMock(return_value=({"revision": 1, "paused_documents": {}}, False)),
            ),
            patch.object(task_router, "start_task", new=AsyncMock(return_value=projection)) as start,
        ):
            created = self.client.post(
                "/tutor/tasks", json=first, headers={"Idempotency-Key": "kb-scope-key-01"}
            )
            switched = self.client.post(
                "/tutor/tasks", json=second, headers={"Idempotency-Key": "kb-scope-key-02"}
            )
        self.assertEqual(created.status_code, 200, created.text)
        self.assertEqual(switched.status_code, 409, switched.text)
        self.assertEqual(start.await_count, 1)


if __name__ == "__main__":
    unittest.main()
