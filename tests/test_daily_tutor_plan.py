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
