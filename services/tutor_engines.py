"""Adapters from a confirmed tutor action to an existing, authoritative executor.

Task discovery and reconciliation must not invoke handlers which repair grades,
publish paths, claim leases or start another model call.
"""
from __future__ import annotations

import json
import time

from fastapi import HTTPException

from models.adaptive_session import AdaptiveStartRequest
from models.session import SessionStartRequest


def _request(kind, subject, intent):
    if intent["kind"] != kind or intent.get("web_enabled"):
        raise HTTPException(422, "任务类型或检索范围无效")
    doc = intent.get("document_id")
    base = intent.get("knowledge_base_id")
    policy = intent["learning_write_policy"]
    if kind == "autonomous":
        from routers.autonomous import AutonomousRequest

        if policy != "none" or bool(doc) == bool(base):
            raise HTTPException(422, "查资料只允许选择一项来源，不写入成绩")
        return AutonomousRequest(
            user_id=subject, query=intent["goal"], document_id=doc,
            knowledge_base_id=base, grounding_required=True, retrieval_only=True,
        )
    if not doc or base or policy != "graded_evidence_only":
        raise HTTPException(422, "请明确选择正式练习及材料")
    if kind == "quiz":
        return SessionStartRequest(
            document_id=doc, description=intent["goal"], count=intent["count"],
            user_id=subject, type="choice", type_explicit=True,
        )
    if kind == "adaptive":
        return AdaptiveStartRequest(
            document_id=doc, goal=intent["goal"], user_id=subject,
            context_memory_allowed=intent["context_memory_allowed"],
        )
    raise HTTPException(422, "不支持的学习任务")


def _project_record(kind, record, subject, task_id):
    if record is None:
        return None
    aggregate = record.aggregate
    if kind == "quiz":
        session = aggregate.session
        binding = aggregate.learning_evidence
        if session.user_id != subject or not binding or binding.task_id != task_id:
            raise HTTPException(404, "找不到这次练习")
        ref = session.session_id
        progress = {"answered": len(session.user_answers), "total": len(session.questions)}
        completed = session.status == "completed" and session.profile_written
        if completed:
            from services.session import build_result

            progress["score"] = build_result(session).score
        elif session.status == "completed":
            progress["summary"] = "已提交，请打开练习核对批改结果"
    else:
        if aggregate.user_id != subject:
            raise HTTPException(404, "找不到这次辅导")
        ref = aggregate.adaptive_session_id
        artifact = aggregate.current_artifact
        completed = aggregate.status == "completed"
        progress = {"turn": artifact.turn}
        if artifact.last_report_score is not None:
            progress["score"] = artifact.last_report_score
    return {
        "engine_ref": ref, "engine_revision": record.revision,
        "engine_expires_at": record.expires_at,
        "state": "completed" if completed else "expired" if record.expired else "active",
        "progress": progress,
    }


def search_projection(response, fallback_ref, expires_at=None):
    """Keep only the public answer or question and a bounded set of citations."""
    if response.awaiting_user_input:
        progress = {"question": (response.user_question or "")[:1500]}
    else:
        sources = response.source_citations or response.citations
        progress = {
            "summary": response.final_answer[:4000],
            "citations": [
                {"title": (getattr(c, "title", None) or c.document_id)[:512],
                 "chunk_id": (c.chunk_id or "")[:512], "page_number": getattr(c, "page_number", None),
                 "snippet": c.snippet[:240]}
                for c in sources[:5]
            ],
        }
        # Keep a source attached even when multibyte text or JSON escaping
        # makes the combined public projection exceed the index limit.
        while len(json.dumps(progress, ensure_ascii=False).encode()) > 16_384:
            if len(progress["citations"]) > 1:
                progress["citations"].pop()
            else:
                progress["summary"] = progress["summary"][:-256] + "…"
    return {
        "engine_ref": response.conversation_id or fallback_ref,
        "engine_revision": max(1, response.rounds_used),
        "engine_expires_at": expires_at,
        "state": "awaiting_user" if response.awaiting_user_input else "completed",
        "progress": progress,
    }


async def _verify_scope(subject, intent):
    if intent.get("goal_id") is None and intent.get("scope_version") is None:
        return
    from services.learning_knowledge import KnowledgeNotFoundError, KnowledgeConflictError, get_goal_scope

    try:
        scope = await get_goal_scope(subject, intent.get("goal_id"))
    except (KnowledgeNotFoundError, KnowledgeConflictError) as exc:
        raise HTTPException(409, "学习目标已失效，请刷新后重新选择") from exc
    if (not scope or scope["document_id"] != intent.get("document_id")
            or scope["scope_version"] != intent.get("scope_version")):
        raise HTTPException(409, "学习目标已变化，请刷新后重新确认")


async def start_task(kind, *, subject, task_id, engine_start_key, start_request):
    """Dispatch one explicit action. A chat message never enters this function."""
    from routers import adaptive, autonomous, session

    req = _request(kind, subject, start_request)
    await _verify_scope(subject, start_request)
    if kind == "autonomous":
        response = await autonomous.autonomous_agent(req, engine_start_key, subject)
    elif kind == "quiz":
        task = {**start_request, "task_id": task_id, "subject": subject}
        result = await session.start_quiz(req, engine_start_key, subject, task=task)
    else:
        result = await adaptive.adaptive_start(req, engine_start_key, subject)
    # The executor has accepted this start. Even an HTTP error while reading
    # its result can no longer establish that nothing was created.
    try:
        if kind == "autonomous":
            return await project_search_response(response, subject, task_id)
        if kind == "quiz":
            record = await session.quiz_sessions.inspect(result.session_id)
        else:
            record = await adaptive.adaptive_sessions.inspect(result.adaptive_session_id)
        projection = _project_record(kind, record, subject, task_id)
    except HTTPException as exc:
        raise RuntimeError("executor projection unavailable") from exc
    if projection is None:
        raise RuntimeError("executor record unavailable")
    return projection


async def project_search_response(response, subject, fallback_ref):
    from routers.autonomous import autonomous_sessions

    expiry = None
    if response.awaiting_user_input:
        pause = await autonomous_sessions.peek_owned(response.conversation_id, subject)
        if pause is None or not pause.payload.get("retrieval_only"):
            raise HTTPException(410, "这次查阅暂不可继续")
        expiry = pause.expires_at
    return search_projection(response, fallback_ref, expiry)


async def _reconcile_search(subject, ref, task_id, key, intent):
    from routers import autonomous as agent

    if not ref:
        if not key or not intent:
            return None
        payload = _request("autonomous", subject, intent).model_dump(mode="json")
        args = (key, "agent.autonomous", payload)
        completed = await agent.request_idempotency.peek_completed(*args)
        if completed:
            result = await agent._validate_replayed_response(completed, knowledge_owner_id=subject)
            if not result.awaiting_user_input:
                return search_projection(result, task_id)
            ref = result.conversation_id
        else:
            token = await agent.request_idempotency.recovery_token(*args)
            if not token:
                return None
            ref = agent._initial_conversation_id_for_recovery_token(token)

    # A previous pause may have committed a successor before the UI got its reply.
    for _ in range(agent.MAX_AUTONOMOUS_ROUNDS + 1):
        pause = await agent.autonomous_sessions.peek_owned(ref, subject)
        if pause is None:
            return None
        if pause.state == "completed" and pause.outcome:
            result = await agent._validate_replayed_response(pause.outcome, knowledge_owner_id=subject)
            if result.awaiting_user_input:
                ref = result.conversation_id
                continue
            return search_projection(result, ref)
        if pause.expires_at <= time.time():
            return None
        if pause.state != "paused" or not pause.payload.get("retrieval_only"):
            raise HTTPException(409, "查阅结果待核对，请稍后刷新")
        saved = agent._session_from_payload(ref, pause.payload)
        if saved.user_id != subject or not saved.retrieval_only:
            raise HTTPException(404, "找不到这次查阅")
        return search_projection(agent._paused_response(saved), ref, pause.expires_at)
    raise HTTPException(410, "暂停记录不完整，不能继续")


async def reconcile_task(kind, *, subject, task_id, engine_ref, engine_start_key=None, start_request=None):
    from routers import adaptive, session

    if kind == "autonomous":
        return await _reconcile_search(subject, engine_ref, task_id, engine_start_key, start_request)
    store = session.quiz_sessions if kind == "quiz" else adaptive.adaptive_sessions
    if engine_ref:
        record = await store.inspect(engine_ref)
    elif engine_start_key and start_request:
        req = _request(kind, subject, start_request)
        record = await store.find_start(engine_start_key, req.normalized_start_intent())
    else:
        return None
    return _project_record(kind, record, subject, task_id)
