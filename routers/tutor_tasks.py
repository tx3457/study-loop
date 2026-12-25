"""Safe HTTP surface for Tutor's durable formal-task index."""

from __future__ import annotations

import logging
import os
from typing import Literal

from chromadb.errors import ChromaError, NotFoundError
from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, model_validator

from services.auth import require_user_id
from services.chat_history import ChatHistoryConflictError, chat_history_store
from services.idempotency import InvalidIdempotencyKeyError, normalize_idempotency_key
from services.knowledge_client import KnowledgeServiceError, knowledge_client
from services.learner_preferences import (
    get_memory_controls_fail_closed,
    is_document_personalization_paused,
)
from services.tutor_tasks import (
    TutorTaskConflictError,
    TutorTaskLeaseLostError,
    TutorTaskStorageError,
    tutor_tasks,
)
from services.vectorstore import ensure_document_available


router = APIRouter(prefix="/tutor/tasks", tags=["tutor-tasks"])
logger = logging.getLogger(__name__)
_THREAD_PATTERN = r"^[a-zA-Z0-9_-]{8,100}$"
_RESOURCE_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$"


def _disabled_kinds():
    flags = {"adaptive": "TUTOR_ADAPTIVE_ENABLED", "autonomous": "TUTOR_RESEARCH_ENABLED"}
    return [kind for kind, name in flags.items()
            if os.getenv(name, "true").strip().lower() not in {"true", "yes", "on", "1"}]


class TutorTaskCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    thread_id: str = Field(pattern=_THREAD_PATTERN)
    kind: Literal["quiz", "adaptive", "autonomous"]
    document_id: str | None = Field(default=None, min_length=1, max_length=512)
    knowledge_base_id: str | None = Field(default=None, pattern=_RESOURCE_PATTERN)
    goal: str = Field(min_length=1, max_length=500)
    count: int = Field(default=3, ge=1, le=10)
    context_memory_allowed: bool = Field(strict=True)
    learning_write_policy: Literal["none", "graded_evidence_only"]
    web_enabled: Literal[False] = False
    goal_id: str | None = Field(default=None, min_length=1, max_length=256)
    scope_version: int | None = Field(default=None, ge=0)
    variant_of_task_id: str | None = Field(default=None, min_length=1, max_length=128)
    variant_question_index: int | None = Field(default=None, ge=0, strict=True)

    @model_validator(mode="after")
    def validate_kind_policy(self):
        if (self.goal_id is None) != (self.scope_version is None):
            raise ValueError("goal_id and scope_version must be supplied together")
        if self.scope_version is not None and self.scope_version <= 0:
            raise ValueError("scope_version must be positive")
        if (self.variant_of_task_id is None) != (self.variant_question_index is None):
            raise ValueError("variant source task and question index must be supplied together")
        if self.variant_of_task_id is not None and (self.kind != "quiz" or self.count != 1):
            raise ValueError("formal quiz variants require kind=quiz and count=1")
        if self.kind in {"quiz", "adaptive"}:
            if self.document_id is None or self.knowledge_base_id is not None:
                raise ValueError("quiz/adaptive tasks require exactly one document")
            if self.learning_write_policy != "graded_evidence_only":
                raise ValueError("quiz/adaptive tasks require graded evidence writes")
        else:
            if (self.document_id is None) == (self.knowledge_base_id is None):
                raise ValueError("autonomous tasks require one document or knowledge base")
            if self.learning_write_policy != "none":
                raise ValueError("autonomous tasks are read-only")
        return self


def _request_payload(request: TutorTaskCreateRequest) -> dict:
    """Preserve the pre-variant digest for ordinary-task idempotency receipts."""
    payload = request.model_dump(mode="json")
    if request.variant_of_task_id is None:
        payload.pop("variant_of_task_id", None)
        payload.pop("variant_question_index", None)
    return payload


async def start_task(kind: str, **kwargs):
    """Late import keeps the index independently testable during rollout."""
    from services.tutor_engines import start_task as engine_start

    return await engine_start(kind, **kwargs)


async def reconcile_task(kind: str, **kwargs):
    from services.tutor_engines import reconcile_task as engine_reconcile

    return await engine_reconcile(kind, **kwargs)


def _request_key(value: str | None) -> str:
    try:
        key = normalize_idempotency_key(value)
    except InvalidIdempotencyKeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if key is None:
        raise HTTPException(status_code=400, detail="缺少 Idempotency-Key")
    return key


def _task_error(exc: TutorTaskConflictError) -> HTTPException:
    if exc.reason == "missing":
        return HTTPException(status_code=404, detail="导师任务不存在")
    if exc.reason == "payload_mismatch":
        return HTTPException(status_code=409, detail="该请求标识已用于不同的导师任务")
    if exc.reason == "reconcile_window_expired":
        return HTTPException(status_code=410, detail="导师任务已超过核对期限")
    return HTTPException(status_code=409, detail="导师任务状态已变化，请刷新后重试")


async def _validate_scope(
    subject: str,
    request: TutorTaskCreateRequest,
) -> TutorTaskCreateRequest:
    if request.document_id is not None:
        try:
            await ensure_document_available(request.document_id, owner_id=subject)
        except (NotFoundError, PermissionError, ChromaError):
            raise HTTPException(status_code=404, detail="学习材料不存在或不可用") from None
    elif request.knowledge_base_id is not None:
        try:
            await knowledge_client.get_scope(request.knowledge_base_id, subject)
        except KnowledgeServiceError as exc:
            status_code = 404 if exc.status_code in {403, 404} else 503
            raise HTTPException(status_code=status_code, detail="知识库不存在或不可用") from exc

    prior_scope = await tutor_tasks.get_thread_scope(subject, request.thread_id)
    requested_scope = {
        "document_id": request.document_id,
        "knowledge_base_id": request.knowledge_base_id,
    }
    if prior_scope is not None and prior_scope != requested_scope:
        raise HTTPException(status_code=409, detail="导师会话已绑定不同的学习范围，请新建会话")

    if request.variant_of_task_id is not None:
        from services.tutor_variants import (
            TutorVariantConflictError,
            validate_variant_reference,
        )

        try:
            await validate_variant_reference(subject, _request_payload(request))
        except TutorVariantConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            logger.error("tutor variant source validation failed: %s", type(exc).__name__)
            raise HTTPException(
                status_code=409,
                detail="暂时无法核验原练习，可改做普通练习",
            ) from exc

    try:
        await chat_history_store.bind_tutor_thread(
            subject,
            "tutor:" + request.thread_id,
            request.document_id,
        )
    except ChatHistoryConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    controls, unavailable = await get_memory_controls_fail_closed(subject)
    paused = is_document_personalization_paused(controls, request.document_id)
    if request.variant_of_task_id is not None and (
        not request.context_memory_allowed or unavailable or paused
    ):
        raise HTTPException(
            status_code=409,
            detail="学习记录授权已关闭，可改做普通练习",
        )
    if request.variant_of_task_id is None and request.context_memory_allowed and (
        unavailable or paused
    ):
        request = request.model_copy(update={"context_memory_allowed": False})
    return request


async def _validate_saved_scope(subject: str, task: dict) -> None:
    document_id = task["document_id"]
    knowledge_base_id = task["knowledge_base_id"]
    if document_id is not None:
        try:
            await ensure_document_available(document_id, owner_id=subject)
        except (NotFoundError, PermissionError, ChromaError):
            raise HTTPException(status_code=404, detail="学习材料不存在或不可用") from None
    elif knowledge_base_id is not None:
        try:
            await knowledge_client.get_scope(knowledge_base_id, subject)
        except KnowledgeServiceError as exc:
            status_code = 404 if exc.status_code in {403, 404} else 503
            raise HTTPException(status_code=status_code, detail="知识库不存在或不可用") from exc


@router.post("")
async def create_task(
    request: TutorTaskCreateRequest,
    subject: str = Depends(require_user_id),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
):
    key = _request_key(idempotency_key)
    request_identity = _request_payload(request)
    try:
        replay = await tutor_tasks.replay_start(
            subject,
            "create",
            key,
            request_identity,
        )
    except TutorTaskConflictError as exc:
        raise _task_error(exc) from exc
    except (ValueError, TutorTaskStorageError) as exc:
        logger.error("tutor task replay failed: %s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="导师任务存储暂时不可用") from exc
    if replay is not None:
        return replay

    if request.kind in _disabled_kinds():
        raise HTTPException(status_code=409, detail="该类新任务已暂停，已有任务仍可继续")
    request = await _validate_scope(subject, request)
    start_request = _request_payload(request)
    try:
        decision = await tutor_tasks.prepare_start(
            subject,
            "create",
            key,
            start_request,
            request_identity=request_identity,
        )
    except TutorTaskConflictError as exc:
        raise _task_error(exc) from exc
    except (ValueError, TutorTaskStorageError) as exc:
        logger.error("tutor task prepare failed: %s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="导师任务存储暂时不可用") from exc
    if decision.lease is None:
        return decision.task

    context = await tutor_tasks.get_start_context(subject, decision.task["task_id"])
    if context is None:
        await tutor_tasks.mark_start_uncertain(decision.lease)
        raise HTTPException(status_code=503, detail="导师任务启动记录不可用")
    try:
        projection = await start_task(
            request.kind,
            subject=subject,
            task_id=decision.task["task_id"],
            engine_start_key=context["engine_start_key"],
            start_request=context["start_request"],
        )
        if projection is None:
            raise RuntimeError("engine start returned no projection")
        return await tutor_tasks.bind_engine(decision.lease, **projection)
    except HTTPException as exc:
        if exc.status_code >= 500:
            try:
                await tutor_tasks.mark_start_uncertain(decision.lease)
            except TutorTaskLeaseLostError:
                pass
        else:
            try:
                await tutor_tasks.invalidate_task(
                    subject, decision.task["task_id"], state="failed"
                )
            except Exception as cleanup_exc:
                logger.error(
                    "failed to release rejected tutor task focus error_type=%s",
                    type(cleanup_exc).__name__,
                )
        raise exc
    except TutorTaskConflictError as exc:
        raise _task_error(exc) from exc
    except Exception as exc:
        try:
            await tutor_tasks.mark_start_uncertain(decision.lease)
        except TutorTaskLeaseLostError:
            pass
        logger.warning("tutor task start is uncertain: %s", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="导师任务启动结果暂时无法确认，请稍后核对",
        ) from exc


@router.get("")
async def list_tasks(
    subject: str = Depends(require_user_id),
    thread_id: str | None = Query(default=None, pattern=_THREAD_PATTERN),
    active: bool | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    try:
        items = await tutor_tasks.list_tasks(
            subject, thread_id=thread_id, active=active, limit=limit, offset=offset
        )
    except Exception as exc:
        logger.error("tutor task list failed: %s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="导师任务列表暂时不可用") from exc
    disabled = _disabled_kinds()
    return {"items": items, **({"disabled_kinds": disabled} if disabled else {})}


@router.post("/{task_id}/reconcile")
async def reconcile(
    task_id: str,
    subject: str = Depends(require_user_id),
):
    task = await tutor_tasks.get_task(subject, task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="导师任务不存在")
    await _validate_saved_scope(subject, task)
    try:
        lease = await tutor_tasks.claim_reconcile(subject, task_id)
    except TutorTaskConflictError as exc:
        raise _task_error(exc) from exc
    context = await tutor_tasks.get_start_context(subject, task_id)
    try:
        projection = await reconcile_task(
            task["kind"],
            subject=subject,
            task_id=task_id,
            engine_ref=task["engine_ref"],
            engine_start_key=(context or {}).get("engine_start_key"),
            start_request=(context or {}).get("start_request"),
        )
    except Exception as exc:
        projection = None
        logger.warning("tutor task reconcile failed: %s", type(exc).__name__)
    if projection is None:
        projection = {
            "engine_ref": task["engine_ref"],
            "engine_revision": task["engine_revision"],
            "engine_expires_at": task["engine_expires_at"],
            "state": "uncertain" if task["engine_ref"] is None else "unavailable",
            "progress": task["progress"],
        }
    try:
        return await tutor_tasks.apply_reconcile(lease, projection)
    except TutorTaskConflictError as exc:
        raise _task_error(exc) from exc


@router.post("/{task_id}/hide")
async def hide_task(
    task_id: str,
    subject: str = Depends(require_user_id),
):
    if await tutor_tasks.get_task(subject, task_id) is None:
        raise HTTPException(status_code=404, detail="导师任务不存在")
    try:
        return await tutor_tasks.hide_task(subject, task_id)
    except TutorTaskConflictError as exc:
        raise _task_error(exc) from exc
