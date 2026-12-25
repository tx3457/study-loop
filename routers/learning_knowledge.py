"""Authenticated API for goal scopes and correctable learning-knowledge views."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from models.learning_knowledge import (
    GoalScopeCreate,
    GoalScopeUpdate,
    EvidenceAttributionRequest,
    InferenceCreate,
    MappingCreate,
    PrerequisiteCreate,
    RevisionRequest,
    SuggestionCreate,
    SuggestionDecision,
)
from services.auth import require_user_id
from services.learning_knowledge import (
    KnowledgeConflictError,
    KnowledgeNotFoundError,
    KnowledgeValidationError,
    learning_knowledge_service,
)
from services.vectorstore import NotFoundError, ensure_document_available

router = APIRouter(prefix="/learning/knowledge", tags=["learning-knowledge"])


def _raise_service_error(exc: Exception) -> None:
    if isinstance(exc, KnowledgeConflictError):
        raise HTTPException(
            409,
            {
                "code": exc.code,
                "message": exc.detail,
                "current_revision": exc.current_revision,
            },
        ) from exc
    if isinstance(exc, KnowledgeNotFoundError):
        raise HTTPException(404, {"code": exc.code, "message": "未找到资源"}) from exc
    if isinstance(exc, KnowledgeValidationError):
        raise HTTPException(400, {"code": exc.code, "message": exc.detail}) from exc
    raise exc


async def _owned(document_id: str, subject: str) -> None:
    try:
        await ensure_document_available(document_id, owner_id=subject)
    except NotFoundError as exc:
        raise HTTPException(404, "未找到材料") from exc


@router.get("")
async def overview(
    document_id: str | None = Query(default=None, min_length=1, max_length=512),
    goal_id: str | None = Query(default=None, min_length=1, max_length=128),
    scope_version: int | None = Query(default=None, ge=1),
    limit: int = Query(default=20, ge=1, le=100),
    include_inactive: bool = Query(default=False),
    subject: str = Depends(require_user_id),
):
    if document_id is not None:
        await _owned(document_id, subject)
    elif goal_id is not None:
        try:
            scope = await learning_knowledge_service.get_goal_scope(
                subject, goal_id, scope_version
            )
        except Exception as exc:
            _raise_service_error(exc)
        await _owned(scope["document_id"], subject)
    try:
        return await learning_knowledge_service.overview(
            subject,
            document_id=document_id,
            goal_id=goal_id,
            scope_version=scope_version,
            limit=limit,
            include_inactive=include_inactive,
        )
    except Exception as exc:
        _raise_service_error(exc)


@router.get("/goals")
async def goals(
    document_id: str | None = Query(default=None, min_length=1, max_length=512),
    subject: str = Depends(require_user_id),
):
    if document_id is not None:
        await _owned(document_id, subject)
    return {"items": await learning_knowledge_service.list_goals(subject, document_id=document_id)}


@router.get("/concepts")
async def concepts(
    document_id: str = Query(min_length=1, max_length=512),
    limit: int = Query(default=100, ge=1, le=100),
    subject: str = Depends(require_user_id),
):
    await _owned(document_id, subject)
    return {
        "items": await learning_knowledge_service.list_concepts(
            subject, document_id=document_id, limit=limit
        )
    }


@router.post("/goals")
async def bind_goal(req: GoalScopeCreate, subject: str = Depends(require_user_id)):
    await _owned(req.document_id, subject)
    try:
        return await learning_knowledge_service.bind_goal_scope(
            subject,
            goal_id=req.goal_id,
            document_id=req.document_id,
            concepts=[item.model_dump() for item in req.concepts],
            expected_revision=req.expected_revision,
        )
    except Exception as exc:
        _raise_service_error(exc)


@router.put("/goals/{goal_id}/scope")
async def update_goal(
    goal_id: str,
    req: GoalScopeUpdate,
    subject: str = Depends(require_user_id),
):
    try:
        return await learning_knowledge_service.update_goal_scope(
            subject,
            goal_id=goal_id,
            concepts=[item.model_dump() for item in req.concepts],
            expected_revision=req.expected_revision,
        )
    except Exception as exc:
        _raise_service_error(exc)


@router.get("/goals/{goal_id}/versions/{scope_version}")
async def goal_version(
    goal_id: str,
    scope_version: int,
    subject: str = Depends(require_user_id),
):
    try:
        item = await learning_knowledge_service.get_goal_scope(subject, goal_id, scope_version)
        await _owned(item["document_id"], subject)
        return item
    except Exception as exc:
        _raise_service_error(exc)


@router.post("/prerequisites")
async def add_prerequisite(req: PrerequisiteCreate, subject: str = Depends(require_user_id)):
    await _owned(req.document_id, subject)
    try:
        return await learning_knowledge_service.add_prerequisite(
            subject,
            document_id=req.document_id,
            prerequisite=req.prerequisite.model_dump(),
            dependent=req.dependent.model_dump(),
            status=req.status,
            source_evidence_ids=req.source_evidence_ids,
            expected_revision=req.expected_revision,
        )
    except Exception as exc:
        _raise_service_error(exc)


@router.post("/prerequisites/{prerequisite_id}/confirm")
async def confirm_prerequisite(
    prerequisite_id: str,
    req: RevisionRequest,
    subject: str = Depends(require_user_id),
):
    try:
        return await learning_knowledge_service.set_prerequisite_status(
            subject,
            prerequisite_id=prerequisite_id,
            status="confirmed",
            expected_revision=req.expected_revision,
        )
    except Exception as exc:
        _raise_service_error(exc)


@router.delete("/prerequisites/{prerequisite_id}")
async def remove_prerequisite(
    prerequisite_id: str,
    expected_revision: int = Query(ge=0),
    subject: str = Depends(require_user_id),
):
    try:
        return await learning_knowledge_service.set_prerequisite_status(
            subject,
            prerequisite_id=prerequisite_id,
            status="revoked",
            expected_revision=expected_revision,
        )
    except Exception as exc:
        _raise_service_error(exc)


@router.post("/mappings")
async def add_mapping(req: MappingCreate, subject: str = Depends(require_user_id)):
    await _owned(req.left.document_id, subject)
    await _owned(req.right.document_id, subject)
    try:
        return await learning_knowledge_service.add_mapping(
            subject,
            left=req.left.model_dump(),
            right=req.right.model_dump(),
            expected_revision=req.expected_revision,
        )
    except Exception as exc:
        _raise_service_error(exc)


@router.delete("/mappings/{mapping_id}")
async def remove_mapping(
    mapping_id: str,
    expected_revision: int = Query(ge=0),
    subject: str = Depends(require_user_id),
):
    try:
        return await learning_knowledge_service.remove_mapping(
            subject, mapping_id=mapping_id, expected_revision=expected_revision
        )
    except Exception as exc:
        _raise_service_error(exc)


@router.post("/inferences")
async def add_inference(req: InferenceCreate, subject: str = Depends(require_user_id)):
    await _owned(req.document_id, subject)
    try:
        return await learning_knowledge_service.add_inference(
            subject,
            document_id=req.document_id,
            concept_id=req.concept_id,
            label=req.label,
            description=req.description,
            evidence_ids=req.evidence_ids,
            expected_revision=req.expected_revision,
        )
    except Exception as exc:
        _raise_service_error(exc)


@router.post("/evidence/{evidence_id}/attribution")
async def set_evidence_attribution(
    evidence_id: str,
    req: EvidenceAttributionRequest,
    subject: str = Depends(require_user_id),
):
    await _owned(req.document_id, subject)
    try:
        return await learning_knowledge_service.set_evidence_attribution_dispute(
            subject,
            document_id=req.document_id,
            evidence_id=evidence_id,
            disputed=req.disputed,
            expected_revision=req.expected_revision,
        )
    except Exception as exc:
        _raise_service_error(exc)


async def _inference_status(inference_id: str, status: str, req: RevisionRequest, subject: str):
    try:
        return await learning_knowledge_service.set_inference_status(
            subject,
            inference_id=inference_id,
            status=status,
            expected_revision=req.expected_revision,
        )
    except Exception as exc:
        _raise_service_error(exc)


@router.post("/inferences/{inference_id}/confirm")
async def confirm_inference(inference_id: str, req: RevisionRequest, subject: str = Depends(require_user_id)):
    return await _inference_status(inference_id, "confirmed", req, subject)


@router.post("/inferences/{inference_id}/deny")
async def deny_inference(inference_id: str, req: RevisionRequest, subject: str = Depends(require_user_id)):
    return await _inference_status(inference_id, "denied", req, subject)


@router.post("/inferences/{inference_id}/dispute")
async def dispute_inference(inference_id: str, req: RevisionRequest, subject: str = Depends(require_user_id)):
    return await _inference_status(inference_id, "disputed", req, subject)


@router.post("/inferences/{inference_id}/retest")
async def retest_inference(inference_id: str, req: RevisionRequest, subject: str = Depends(require_user_id)):
    return await _inference_status(inference_id, "pending_retest", req, subject)


@router.post("/prerequisite-suggestions")
async def add_suggestion(req: SuggestionCreate, subject: str = Depends(require_user_id)):
    await _owned(req.document_id, subject)
    try:
        return await learning_knowledge_service.add_prerequisite_suggestion(
            subject,
            document_id=req.document_id,
            concept=req.concept.model_dump(),
            based_on_evidence_id=req.based_on_evidence_id,
            expected_revision=req.expected_revision,
        )
    except Exception as exc:
        _raise_service_error(exc)


@router.post("/prerequisite-suggestions/{suggestion_id}/decision")
async def decide_suggestion(
    suggestion_id: str,
    req: SuggestionDecision,
    subject: str = Depends(require_user_id),
):
    try:
        return await learning_knowledge_service.decide_prerequisite_suggestion(
            subject,
            suggestion_id=suggestion_id,
            decision=req.decision,
            expected_revision=req.expected_revision,
        )
    except Exception as exc:
        _raise_service_error(exc)
