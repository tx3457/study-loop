"""Explicit, authenticated commands on an existing tutor task."""
from __future__ import annotations

import hashlib
from typing import Literal

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from routers import autonomous
from routers.tutor_tasks import _request_key, _task_error
from services.auth import require_user_id
from services.idempotency import request_idempotency
from services.learning_evidence import (
    AssistanceError, AssistanceUnavailableError, record_assistance,
)
from services.tutor_engines import project_search_response
from services.tutor_tasks import TutorTaskConflictError, tutor_tasks
from services.vectorstore import NotFoundError, ensure_document_available

router = APIRouter(prefix="/tutor/tasks", tags=["tutor-tasks"])


class Command(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    revision: int = Field(ge=1)


class Reply(Command):
    answer: str = Field(min_length=1, max_length=8000)


class Assistance(Command):
    question_index: int = Field(ge=0, lt=10)
    action: Literal["show", "hint", "leave"]


async def _owned(subject, task_id, kind):
    task = await tutor_tasks.get_task(subject, task_id)
    if not task or task["kind"] != kind or not task["engine_ref"]:
        raise HTTPException(404, "导师任务不存在")
    if task["document_id"]:
        try:
            await ensure_document_available(task["document_id"], owner_id=subject)
        except (NotFoundError, PermissionError):
            raise HTTPException(404, "这份材料已不可用") from None
    return task


@router.post("/{task_id}/hints")
async def help_with_question(
    task_id: str, req: Assistance, subject: str = Depends(require_user_id),
    key: str = Header(alias="Idempotency-Key"),
):
    task = await _owned(subject, task_id, "quiz")
    try:
        return await record_assistance(
            subject=subject, task=task, key=_request_key(key), **req.model_dump(),
        )
    except AssistanceUnavailableError as exc:
        raise HTTPException(503, "提示暂不可用，请稍后核对练习进度") from exc
    except AssistanceError as exc:
        raise HTTPException(409, "题目进度已变化，请刷新练习") from exc


def _check_pause(task, revision):
    if task["state"] != "awaiting_user" or task["revision"] != revision:
        raise HTTPException(409, "任务已变化，请先核对进度")


async def _advance(subject, task, projection):
    try:
        return await tutor_tasks.advance_engine_ref(
            subject, task["task_id"], expected_engine_ref=task["engine_ref"],
            expected_engine_revision=task["engine_revision"], **projection,
        )
    except TutorTaskConflictError as exc:
        raise _task_error(exc) from exc


@router.post("/{task_id}/continue")
async def continue_search(
    task_id: str, req: Reply, subject: str = Depends(require_user_id),
    key: str = Header(alias="Idempotency-Key"),
):
    task = await _owned(subject, task_id, "autonomous")
    # Bind the original command before looking at the rotating pause ID.
    # Replaying a lost reply must not answer a later question.
    binding = {"subject": subject, "task_id": task_id, **req.model_dump()}
    key = _request_key(key)
    receipt = await request_idempotency.begin(key, "tutor.search.continue", binding)
    if receipt.replayed:
        return task
    try:
        _check_pause(task, req.revision)
        engine_key = "tutor." + hashlib.sha256(key.encode()).hexdigest()
        response = await autonomous.continue_autonomous(
            autonomous.ContinueRequest(conversation_id=task["engine_ref"], user_reply=req.answer),
            engine_key, subject,
        )
        projection = await project_search_response(response, subject, task["engine_ref"])
        new_task = await _advance(subject, task, projection)
        await request_idempotency.complete(receipt.lease, {"task_id": task_id})
        return new_task
    except BaseException:
        await request_idempotency.abort(receipt.lease)
        raise


@router.post("/{task_id}/cancel")
async def cancel_search(task_id: str, req: Command, subject: str = Depends(require_user_id)):
    task = await _owned(subject, task_id, "autonomous")
    if task["state"] == "cancelled":
        return task
    _check_pause(task, req.revision)
    result = await autonomous.cancel_autonomous_session(task["engine_ref"], subject)
    if result["status"] != "canceled":
        raise HTTPException(409, "任务已变化，无法确认取消，请刷新进度")
    return await _advance(subject, task, {
        "state": "cancelled", "progress": {}, "engine_ref": task["engine_ref"],
        "engine_revision": task["engine_revision"], "engine_expires_at": None,
    })
