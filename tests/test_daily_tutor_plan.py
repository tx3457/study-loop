"""Integrate actual scheduled items, preferences and today's Web response, offline."""
import asyncio
from unittest.mock import AsyncMock, patch
from datetime import date
from uuid import uuid4

from fastapi.testclient import TestClient

from main import app
from services.auth import require_user_id
from services.srs import update_after_session


def test_daily_plan_connects_saved_goal_to_due_evidence_and_respects_pauses():
    uid = "daily-" + uuid4().hex
    doc = "math.pdf"
    asyncio.run(update_after_session(
        uid, doc, reviewed_points=[], wrong_gaps=["链式法则"], today=date(2025, 1, 1)
    ))
    app.dependency_overrides[require_user_id] = lambda: uid
    try:
        with patch("services.practice.list_documents", AsyncMock(return_value={doc: "v1"})), \
             patch("routers.user.ensure_document_available", AsyncMock()):
            client = TestClient(app)
            page = client.get("/practice/today").json()
            plan = page["learning_plan"]
            due = plan["items"][0]
            assert due["kind"] == "due_review"
            assert due["due_target_id"].startswith("due_")
            assert due["variant_available"] is False  # a schedule alone cannot prove an original question
            assert plan["preference_revision"] == 0
            saved = client.put(
                f"/user/{uid}/memory/preferences",
                json={"scope": "global", "expected_revision": 0,
                      "set_preferences": {"learning_goal": "推导两层网络"}},
                headers={"Idempotency-Key": "goal-test-1"},
            )
            assert saved.status_code == 200, saved.text
            updated = client.get("/practice/today").json()["learning_plan"]
            assert updated["goal"]["target"] == "推导两层网络"
            assert updated["current_goal"] == "推导两层网络"
            assert updated["preference_revision"] == 1
            assert client.put(
                f"/user/{uid}/memory/controls",
                json={"pause_document_id": doc, "expected_revision": 0},
                headers={"Idempotency-Key": "pause-test-1"},
            ).status_code == 200
            after = client.get("/practice/today").json()["learning_plan"]
            assert [i["kind"] for i in after["items"]] == ["learning_goal"]
            with patch("routers.practice.build_next_step_plan", AsyncMock(side_effect=OSError)):
                fallback = client.get("/practice/today").json()
            assert fallback["learning_plan"] is None
            assert fallback["decks"][0]["document_id"] == doc
    finally:
        app.dependency_overrides.pop(require_user_id, None)


def test_today_links_only_the_current_goal_scope_in_an_available_document():
    from services.learning_knowledge import learning_knowledge_service

    uid = "daily-" + uuid4().hex
    doc = "scope.pdf"
    app.dependency_overrides[require_user_id] = lambda: uid
    try:
        with patch("services.practice.list_documents", AsyncMock(return_value={doc: "v1"})) as materials:
            client = TestClient(app)
            saved = client.put(
                f"/user/{uid}/memory/preferences",
                json={"expected_revision": 0, "set_preferences": {"learning_goal": "复习排序"}},
                headers={"Idempotency-Key": "scope-goal-1"},
            )
            assert saved.status_code == 200

            def plan():
                return client.get("/practice/today").json()["learning_plan"]

            unbound = plan()
            assert "scope_version" not in unbound["goal"]
            goal_id = unbound["goal_plan"]["goal_id"]
            asyncio.run(learning_knowledge_service.bind_goal_scope(
                uid, goal_id=goal_id, document_id=doc, expected_revision=0,
                concepts=[{"concept_id": "cid_merge", "label": "归并排序"}],
            ))
            goal = plan()["goal"]
            assert (goal["goal_id"], goal["document_id"], goal["scope_version"]) == (goal_id, doc, 1)
            assert goal["item_id"] == unbound["goal"]["item_id"]
            materials.return_value = {}
            assert plan()["goal"] is None
    finally:
        app.dependency_overrides.pop(require_user_id, None)


def test_goal_plan_is_atomic_versioned_and_never_reused_by_a_new_goal():
    uid = "daily-" + uuid4().hex
    app.dependency_overrides[require_user_id] = lambda: uid
    try:
        with patch("services.practice.list_documents", AsyncMock(return_value={})):
            client = TestClient(app)
            path = f"/user/{uid}/memory/preferences"

            def save(revision, title, key, **extra):
                return client.put(
                    path, headers={"Idempotency-Key": key},
                    json={"expected_revision": revision, "set_preferences": {"learning_goal": title}, **extra},
                )

            def plan():
                return client.get("/practice/today").json()["learning_plan"]

            title = "独立实现检索排序"
            fields = {"deadline": "2099-05-02", "criteria": "两道新题全对", "daily_minutes": 30, "status": "active"}
            for invalid in ({"deadline": "2025-02-29"}, {"daily_minutes": True}, {"status": "passed"},
                            {"criteria": "a" * 161}, {"criteria": "hello\nworld"}):
                assert save(0, title, "bad-goal", goal_plan=fields | invalid).status_code == 422
            first = save(0, title, "create-goal", goal_plan=fields)
            assert first.status_code == 200, first.text
            assert save(0, title, "create-goal", goal_plan=fields).json() == first.json()
            assert save(0, title, "create-goal", goal_plan=fields | {"criteria": "修改"}).status_code == 409
            original = plan()["goal_plan"]
            assert fields.items() <= original.items()
            assert plan()["goal"]["expires_at"] is None
            assert save(1, title, "same-goal").status_code == 200
            assert plan()["goal_plan"] == original
            assert save(2, title, "finish-goal", goal_plan=fields | {"status": "completed"}).status_code == 200
            done = plan()
            assert done["goal"] is None and done["items"] == []
            assert done["goal_plan"]["completed_at"] and done["goal_plan"]["goal_id"] == original["goal_id"]
            assert save(3, title, "reopen-goal", goal_plan=fields | {"deadline": "2000-01-01"}).status_code == 200
            assert plan()["goal_plan"]["status"] == "overdue" and plan()["goal"] is None
            assert save(4, title, "move-goal", goal_plan=fields).status_code == 200
            assert plan()["goal"]["target"] == title
            assert save(5, "练习英语口语", "replace-goal").status_code == 200
            changed = plan()
            assert changed["goal_plan"]["goal_id"] != original["goal_id"]
            assert not changed["goal_plan"]["criteria"] and not changed["goal_plan"]["deadline"]
            assert client.put(path, json={"expected_revision": 6, "unset_keys": ["learning_goal"]}).status_code == 200
            assert plan()["goal_plan"] is None
    finally:
        app.dependency_overrides.pop(require_user_id, None)


def test_daily_filters_before_limits_and_uses_only_committed_tutor_activity():
    from services import memory
    from services.chat_history import chat_history_store
    from datetime import datetime

    uid = "daily-" + uuid4().hex
    doc = "still-here.pdf"
    asyncio.run(update_after_session(uid, "removed.pdf", reviewed_points=[],
                                     wrong_gaps=[f"x{i}" for i in range(25)], today=date(2021, 1, 1)))
    asyncio.run(update_after_session(uid, doc, reviewed_points=[], wrong_gaps=["积分"], today=date(2022, 1, 1)))
    asyncio.run(memory.append_bank_event(uid, "error_log", "still-here", {
        "document_id": doc, "knowledge_gap": "求导", "timestamp": "2020-01-01",
    }))
    app.dependency_overrides[require_user_id] = lambda: uid
    try:
        with patch("services.practice.list_documents", AsyncMock(return_value={doc: "1"})), \
             patch.object(chat_history_store, "last_tutor_activity", AsyncMock(return_value=1800000000), create=True):
            client = TestClient(app)
            result = client.get("/practice/today").json()
            plan = result["learning_plan"]
            assert [item["target"] for item in plan["items"]] == ["积分", "求导"]
            assert plan["items"][0]["original_available"] is False
            assert plan["last_studied"] == datetime.fromtimestamp(1800000000).date().isoformat()
            assert result["answered_today"] == 0
            with patch.object(chat_history_store, "last_tutor_activity", AsyncMock(side_effect=OSError), create=True):
                fallback = client.get("/practice/today").json()["learning_plan"]
                assert [i["item_id"] for i in fallback["items"]] == [i["item_id"] for i in plan["items"]]
    finally:
        app.dependency_overrides.pop(require_user_id, None)


def test_verified_variant_defers_old_error_but_never_hides_a_new_miss():
    from services import memory, srs
    from services.learning_strategy import build_next_step_plan

    async def exercise():
        uid = "daily-" + uuid4().hex
        doc = "search.pdf"
        error = {"document_id": doc, "knowledge_gap": "排序", "timestamp": "2025-01-01T00:00:00"}
        await memory.append_bank_event(uid, "error_log", "wrong1", error)
        day = srs._today().isoformat()
        observation = {
            "document_id": doc, "session_id": "check1", "schedule_key": "test-key", "point": "排序",
            "kind": "concept", "review_date": day, "observed_at": f"{day}T09:00:00",
            "quality": 5, "evidence_kind": "variant", "variant_source_error_id": "wrong1",
            "variant_evidence_id": "v1", "passed": True,
        }
        await srs.apply_session_review_observations(uid, "check1", [observation])
        assert (await build_next_step_plan(uid))["items"] == []
        assert len(await memory.list_errors(uid)) == 1
        await memory.append_bank_event(uid, "error_log", "wrong2", error | {"timestamp": f"{day}T10:00:00"})
        items = (await build_next_step_plan(uid))["items"]
        assert len(items) == 1 and items[0]["kind"] == "unresolved_error"
        assert "1 条" in items[0]["evidence_summary"]

    asyncio.run(exercise())
