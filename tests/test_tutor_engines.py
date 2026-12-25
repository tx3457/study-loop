"""Exercise the real session stores with a synthetic question, no provider traffic."""
import asyncio
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from fastapi import HTTPException
import pytest

from models.quiz import Question, QuizResponse
from services.quiz_sessions import QuizSessionStore
from services import tutor_engines as engines


def _intent(**kwargs):
    return {
        "thread_id": "thread_test", "document_id": "test.pdf", "count": 1,
        "kind": "quiz", "goal": "排序", "context_memory_allowed": False,
        "learning_write_policy": "graded_evidence_only", "goal_id": None,
        "scope_version": None, "knowledge_base_id": None, "web_enabled": False,
        **kwargs,
    }


def _question():
    return QuizResponse(questions=[Question(
        question="哪种排序算法稳定？", type="choice", answer="归并排序",
        options=["归并排序", "快速排序"], source="归并排序是稳定排序。", explanation="PRIVATE",
    )])


def test_task_quiz_memory_opt_out_and_lost_start_binding(tmp_path):
    async def run():
        subject = "test-" + uuid4().hex
        db = str(tmp_path / "quiz.db")
        args = dict(subject=subject, task_id="task_tutor_012345", engine_start_key="key-123456789",
                    start_request=_intent())
        with (
            patch("routers.session.quiz_sessions", QuizSessionStore(sqlite_path=db)),
            patch("services.session._ensure_document_available", AsyncMock()),
            patch("services.session.resolve_quiz_generation_options", AsyncMock(side_effect=AssertionError)) as profile,
            patch("services.session.generate_question", AsyncMock(return_value=_question())) as generate,
        ):
            created = await engines.start_task("quiz", **args)
            assert created["state"] == "active"
            assert created["progress"]["total"] == 1
            assert "PRIVATE" not in str(created)
            profile.assert_not_awaited()
            assert not generate.await_args.kwargs.get("weak_points")
            generate.assert_awaited_once()
        with (
            patch("routers.session.quiz_sessions", QuizSessionStore(sqlite_path=db)),
            patch("routers.session._persist_objective_memory", AsyncMock(side_effect=AssertionError)),
            patch("routers.session._persist_stage_completion", AsyncMock(side_effect=AssertionError)),
        ):
            recovered = await engines.reconcile_task("quiz", engine_ref=None, **args)
            assert recovered == created
            args.update(engine_start_key=None, start_request=None)
            assert await engines.reconcile_task("quiz", engine_ref=created["engine_ref"], **args) == created
            args["subject"] = "another-learner"
            with pytest.raises(HTTPException) as exc:
                await engines.reconcile_task("quiz", engine_ref=created["engine_ref"], **args)
            assert exc.value.status_code == 404
    asyncio.run(run())


def test_autonomous_search_only_exposes_document_evidence():
    from routers.autonomous import _tutor_retrieval_tools
    schemas, allowed = _tutor_retrieval_tools()
    assert "search_document" in allowed
    assert allowed <= {"search_document", "read_document_context", "find_in_document", "get_document_outline"}
    assert {s["function"]["name"] for s in schemas} == allowed
    assert "include_web" not in str(schemas)


def test_no_unconfirmed_grading_or_web_when_dispatching():
    for intent in [
        _intent(learning_write_policy="none"),
        _intent(kind="autonomous", learning_write_policy="none", web_enabled=True),
        _intent(kind="autonomous", learning_write_policy="graded_evidence_only"),
    ]:
        with pytest.raises(HTTPException):
            asyncio.run(engines.start_task(intent["kind"], subject="owner", task_id="task-1",
                                           engine_start_key="start-001", start_request=intent))


def test_post_start_projection_error_keeps_recovery_material():
    from types import SimpleNamespace

    with (
        patch("routers.autonomous.autonomous_agent", AsyncMock(return_value=SimpleNamespace(
            awaiting_user_input=True, conversation_id="pause-a"))),
        patch("routers.autonomous.autonomous_sessions.peek_owned", AsyncMock(return_value=None)),
    ):
        with pytest.raises(RuntimeError):
            asyncio.run(engines.start_task(
                "autonomous", subject="learner", task_id="task-12345678",
                engine_start_key="start-12345678",
                start_request=_intent(kind="autonomous", learning_write_policy="none"),
            ))


def test_reconcile_follows_committed_successor_past_old_expiry():
    from types import SimpleNamespace

    pauses = [
        SimpleNamespace(state="completed", expires_at=0, outcome={"committed": True}),
        SimpleNamespace(state="paused", expires_at=9999999999, payload={"retrieval_only": True}),
    ]
    response = SimpleNamespace(
        awaiting_user_input=True, conversation_id="next-pause", user_question="第二次追问", rounds_used=2,
    )
    with (
        patch("routers.autonomous.autonomous_sessions.peek_owned", AsyncMock(side_effect=pauses)) as peek,
        patch("routers.autonomous._validate_replayed_response", AsyncMock(return_value=response)),
        patch("routers.autonomous._session_from_payload", return_value=SimpleNamespace(
            user_id="learner", retrieval_only=True)),
        patch("routers.autonomous._paused_response", return_value=response),
    ):
        result = asyncio.run(engines.reconcile_task(
            "autonomous", subject="learner", task_id="task-12345678", engine_ref="old-pause",
        ))
        assert result["engine_ref"] == "next-pause"
        assert result["progress"] == {"question": "第二次追问"}
        assert peek.await_args.args == ("next-pause", "learner")


def test_long_search_result_keeps_a_source_inside_the_index_byte_limit():
    import json
    from types import SimpleNamespace

    citation = SimpleNamespace(title="材料" * 250, snippet="观点" * 170, chunk_id="c" * 512)
    result = engines.search_projection(SimpleNamespace(
        final_answer="🌏" * 4000, source_citations=[citation] * 5,
        awaiting_user_input=False, rounds_used=2, conversation_id=None,
    ), "task-1")
    progress = result["progress"]
    assert progress["citations"][0]["snippet"]
    assert len(json.dumps(progress, ensure_ascii=False).encode()) <= 16_384


def test_hint_review_requires_a_later_independent_new_question():
    from services.learning_knowledge import LearningKnowledgeService

    hint = dict(evidence_id="hint", business_date="2026-12-20", session_id="a", accepted_at=10,
                concept_id="dp", hint_status="shown", attribution_status="verified",
                exposure_status="seen", correct=True, source_kind="quiz")
    later = dict(hint, evidence_id="later", business_date="2026-12-21", session_id="b",
                 accepted_at=20, hint_status="none_recorded", novelty_status="unseen_before")
    service = LearningKnowledgeService()

    def review(rows):
        with patch("services.memory.list_bank_events", AsyncMock(return_value=[])):
            return asyncio.run(service._teaching_reviews("owner", "algo.pdf", rows, 10))[0]

    rows = [hint, dict(later, business_date=hint["business_date"]),
            dict(later, novelty_status="previously_seen"), dict(later, attribution_status="disputed"),
            dict(later, hint_status="unknown"), dict(later, concept_id="sort")]
    assert review(rows)["status"] == "unknown"
    observed = review([*rows, later])
    assert observed["status"] == "observed" and observed["causal_claim"] is False
    assert [r["evidence_id"] for r in observed["observations"]] == ["later"]
