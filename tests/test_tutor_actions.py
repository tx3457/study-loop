"""Integration tests for the public task commands with isolated local state."""
import asyncio
import time
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from main import app
from models.quiz import Question, QuizResponse, QuizConceptTarget
from routers import autonomous, tutor_tasks
from services.auth import require_user_id
from services.quiz_concepts import verify_quiz_concept_targets
from services.tutor_tasks import tutor_tasks as store


@pytest.fixture
def client():
    uid = 'tasks-' + uuid4().hex
    app.dependency_overrides[require_user_id] = lambda: uid
    try:
        with patch.object(tutor_tasks, 'ensure_document_available', AsyncMock()), \
             patch("routers.tutor_actions.ensure_document_available", AsyncMock()), \
             patch('services.session._ensure_document_available', AsyncMock()):
            yield TestClient(app), uid
    finally:
        app.dependency_overrides.pop(require_user_id, None)


def headers():
    return {"Idempotency-Key": uuid4().hex}


def test_tutor_starts_one_quiz_and_returning_to_chat_does_not_grade(client):
    http, uid = client
    source = "动态规划适用于具有重叠子问题的场景。"
    quiz = QuizResponse(questions=[Question(
        question="动态规划适合解决哪类问题？", type="choice", answer="重叠子问题",
        options=["重叠子问题", "无关问题"], explanation=source, source=source)],
        concept_targets=[QuizConceptTarget(question_index=0, target_point="动态规划")])
    data = dict(thread_id=uuid4().hex, kind="quiz", document_id="algo.pdf", count=1,
                goal="动态规划", context_memory_allowed=False, learning_write_policy="graded_evidence_only")
    key = headers()
    with patch("services.practice.list_documents", AsyncMock(return_value={"algo.pdf": "collection-a"})), \
         patch("services.session.generate_question", AsyncMock(
        return_value=verify_quiz_concept_targets(quiz, [source])
    )) as generate:
        response = http.post("/tutor/tasks", json=data, headers=key)
        assert response.status_code == 200, response.text
        task = response.json()
        replay = http.post("/tutor/tasks", json=data, headers=key)
        assert replay.json() == task
        generate.assert_awaited_once()
    assert source not in response.text
    base = "/tutor/tasks/" + task["task_id"]
    session_url = "/session/" + task["engine_ref"]
    hint = dict(action="hint", question_index=0, revision=task["engine_revision"])
    hint_key = headers()
    first = http.post(base + "/hints", json=hint, headers=hint_key)
    assert first.status_code == 200 and first.json()["hint_status"] == "shown", first.text
    assert first.json()["hint_level"] == 1
    assert first.json()["max_hint_level"] == 3
    assert "重叠子问题" not in first.text
    assert http.post(base + "/hints", json=hint, headers=hint_key).json() == first.json()
    forged = http.post(
        base + "/hints",
        json=hint | {"revision": first.json()["revision"], "hint_level": 3},
        headers=headers(),
    )
    assert forged.status_code == 422
    second = http.post(
        base + "/hints",
        json=hint | {"revision": first.json()["revision"]},
        headers=headers(),
    )
    assert second.status_code == 200 and second.json()["hint_level"] == 2, second.text
    third = http.post(
        base + "/hints",
        json=hint | {"revision": second.json()["revision"]},
        headers=headers(),
    )
    assert third.status_code == 200 and third.json()["hint_level"] == 3, third.text
    restored = http.post(
        base + "/hints",
        json={
            "action": "show",
            "question_index": 0,
            "revision": third.json()["revision"],
        },
        headers=headers(),
    )
    assert restored.status_code == 200, restored.text
    assert restored.json()["hint_level"] == 3
    assert restored.json()["hint"] == third.json()["hint"]
    assert "重叠子问题" not in restored.text and source not in restored.text
    submitted = http.post(session_url + "/answer", json={"answer": "重叠子问题", "question_index": 0}, headers=headers())
    assert submitted.status_code == 200, submitted.text
    with patch("routers.session._persist_objective_memory", AsyncMock(side_effect=AssertionError)):
        reconciled = http.post(base + "/reconcile")
        assert reconciled.status_code == 200, reconciled.text
        result = reconciled.json()
        assert result["state"] == "completed" and result["progress"]["score"] == 1
        assert http.get("/tutor/tasks", params={"active": True}).json()["items"] == []
    from services.learning_evidence import list_learning_evidence
    evidence = asyncio.run(list_learning_evidence(uid, document_id="algo.pdf"))
    assert len(evidence) == 1 and evidence[0]["hint_status"] == "shown"
    assert evidence[0]["concept_target"]["document_version"] == "collection-a"
    from services.learning_knowledge import learning_knowledge_service

    def overview(version):
        with patch("services.practice.list_documents", AsyncMock(return_value={"algo.pdf": version})):
            return asyncio.run(learning_knowledge_service.overview(uid, document_id="algo.pdf"))

    before = overview("collection-a")
    assert before["recent_evidence"][0]["attribution_status"] == "verified"
    assert before["teaching_reviews"][0]["status"] == "unknown"
    after = overview("collection-b")
    assert after["recent_evidence"][0]["attribution_status"] == "historical"
    assert not after["teaching_reviews"]
    assert overview("collection-a")["recent_evidence"] == before["recent_evidence"]


def test_task_handoff_uses_original_command_receipt_and_fences_late_tab(client):
    http, uid = client
    intent = dict(thread_id=uuid4().hex, kind="autonomous", document_id="algo.pdf", count=1,
                  goal="查资料", context_memory_allowed=False, learning_write_policy="none",
                  goal_id=None, scope_version=None, knowledge_base_id=None, web_enabled=False)
    d = asyncio.run(store.prepare_start(uid, "create", uuid4().hex, intent))
    task = asyncio.run(store.bind_engine(
        d.lease, engine_ref="conv_old", engine_revision=1, engine_expires_at=time.time()+120,
        state="awaiting_user", progress={"question":"查询哪一章？"},
    ))
    url = "/tutor/tasks/" + task["task_id"]
    command = {"answer":"第一章", "revision":task["revision"]}
    key = headers()
    followup = autonomous.AutonomousResponse(
        rounds_used=2, awaiting_user_input=True, conversation_id="conv_next", user_question="要对比吗？")
    pause = type('Pause', (), dict(payload={"retrieval_only":True}, expires_at=time.time()+120))()
    with patch.object(autonomous,"continue_autonomous",AsyncMock(return_value=followup)) as resume, \
         patch.object(autonomous.autonomous_sessions, "peek_owned",AsyncMock(return_value=pause)):
        response = http.post(url + "/continue",json=command,headers=key)
        assert response.status_code == 200, response.text
        assert response.json()["engine_ref"] == "conv_next"
        assert http.post(url + "/continue",json=command,headers=key).json() == response.json()
        assert http.post(url + "/continue",json=command,headers=headers()).status_code == 409
        assert http.post(url + "/continue",json=command | {"answer":"第二章"},headers=key).status_code == 409
        resume.assert_awaited_once()
    with patch.object(autonomous, "cancel_autonomous_session", AsyncMock(return_value={"status":"canceled"})):
        ended = http.post(url + "/cancel",json={"revision":response.json()["revision"]})
        assert ended.status_code == 200 and ended.json()["state"] == "cancelled"
