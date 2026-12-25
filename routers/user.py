from typing import Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from models.learning_goal import GoalPlan
from services import practice
from services.auth import require_own_subject, require_user_id
from services.concept_identity import (
    ConceptIdentityError,
    list_confirmed_aliases,
    register_confirmed_alias,
    remove_confirmed_alias,
)
from services.concept_progress import build_concept_progress
from services.idempotency import normalize_idempotency_key
from services.learner_preferences import (
    LearnerMemoryValidationError,
    build_memory_overview,
    get_memory_controls_fail_closed,
    parse_preference_draft,
    resolve_effective_preferences,
    update_declared_preferences,
    update_memory_controls,
)
from services.learning_strategy import (
    build_next_step_plan,
    replay_user_learning_strategy,
    skip_plan_item,
)
from services.memory import get_user_profile, get_user_sessions, read_bank_state
from services.memory_weak_points import ACTION_WEAK_POINT_MAX_CHARS, WEAK_POINT_ID_PATTERN
from services.srs import _REVIEW_BANK, get_due_review_items
from services.vectorstore import NotFoundError, ensure_document_available
from services.wrong_questions import mark_variant_availability

router = APIRouter(prefix="/user")


class PreferenceDraftRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sentence: str = Field(min_length=1, max_length=500)


class PreferencePatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scope: Literal["global", "document"] = "global"
    document_id: str | None = Field(default=None, min_length=1, max_length=512)
    expected_revision: int = Field(ge=0)
    set_preferences: dict[str, Any] = Field(default_factory=dict)
    unset_keys: list[str] = Field(default_factory=list)
    expires_at: str | None = Field(default=None, max_length=64)
    goal_plan: GoalPlan | None = None


class WeakPointRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str | None = Field(default=None, min_length=1, max_length=512)
    point: str | None = Field(default=None, min_length=1, max_length=ACTION_WEAK_POINT_MAX_CHARS)
    point_id: str | None = Field(default=None, pattern=WEAK_POINT_ID_PATTERN)


class MemoryControlsPatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_revision: int = Field(ge=0)
    expected_preference_revision: int | None = Field(default=None, ge=0)
    pause_document_id: str | None = Field(default=None, min_length=1, max_length=512)
    resume_document_id: str | None = Field(default=None, min_length=1, max_length=512)
    ignore_weak_points: list[WeakPointRef] = Field(default_factory=list, max_length=50)
    restore_weak_points: list[WeakPointRef] = Field(default_factory=list, max_length=50)
    clear_explicit_preferences_scope: Literal["global", "document", "all"] | None = None
    clear_document_id: str | None = Field(default=None, min_length=1, max_length=512)


async def _verify_owned_document(document_id: str, owner_id: str) -> None:
    try:
        await ensure_document_available(document_id, owner_id=owner_id)
    except NotFoundError:
        raise HTTPException(status_code=404, detail="文档不存在或不属于当前用户") from None
    except PermissionError:
        raise HTTPException(status_code=403, detail="无权访问该文档") from None


@router.get("/{user_id}/profile")
async def profile(user_id: str, subject: str = Depends(require_user_id)):
    """查看用户语义记忆（画像：掌握度 + 薄弱知识点）

    路径里的 user_id 必须就是调用方自己。在此之前它是一个不受约束的路径参数，
    换个名字就能读别人的画像。
    """
    user_id = require_own_subject(user_id, subject)
    # 首次使用时没有画像是正常空状态；200 + null 让 Dashboard 显示空态，
    # 避免 React StrictMode 的两次开发态读取都产生 404 控制台错误。
    return await get_user_profile(user_id)


@router.get("/{user_id}/sessions")
async def session_history(user_id: str, subject: str = Depends(require_user_id)):
    """查看用户情节记忆（历史会话摘要，按日期倒序）"""
    user_id = require_own_subject(user_id, subject)
    return await get_user_sessions(user_id)


@router.get("/{user_id}/reviews/due")
async def due_reviews(
    user_id: str,
    document_id: str | None = None,
    limit: int = Query(default=20, ge=1, le=100),
    subject: str = Depends(require_user_id),
):
    """今天该复习的知识点，最该复习的在前。

    The schedule already existed and already drove the model's context; it just
    had no way out to the person doing the learning. Read-only: reviewing is
    what updates the schedule, not looking at it.
    """
    user_id = require_own_subject(user_id, subject)
    controls, controls_unavailable = await get_memory_controls_fail_closed(user_id)
    if controls_unavailable:
        raise HTTPException(
            status_code=503,
            detail="记忆控制状态暂不可用，无法加载复习安排",
        )
    items = await get_due_review_items(user_id, document_id, limit=limit)
    await mark_variant_availability(user_id, items)
    review_state = await read_bank_state(user_id, _REVIEW_BANK)
    progress = build_concept_progress(review_state, controls)
    if document_id is not None:
        progress = [row for row in progress if row.get("document_id") == document_id]
    total_progress = len(progress)
    return {
        "items": items,
        "total": len(items),
        "concept_progress": {
            "items": progress[:100],
            "last_seven_days": {
                key: sum(row["last_seven_days"][key] for row in progress)
                for key in ("attempts", "passed", "variants")
            },
            "total": total_progress,
            "control_revision": int(controls.get("revision", 0) or 0),
        },
    }


@router.get("/{user_id}/memory/preferences")
async def get_memory_preferences(
    user_id: str,
    document_id: str | None = None,
    subject: str = Depends(require_user_id),
):
    """读取当前生效的学习偏好、来源、作用域、版本与生效原因。"""
    user_id = require_own_subject(user_id, subject)
    if document_id is not None:
        await _verify_owned_document(document_id, user_id)
    return await resolve_effective_preferences(user_id, document_id=document_id)


@router.post("/{user_id}/memory/preferences/draft")
async def draft_memory_preferences(
    user_id: str,
    req: PreferenceDraftRequest,
    subject: str = Depends(require_user_id),
):
    """从用户主动粘贴的一句话生成未保存偏好草稿（绝不直接写入存储）。"""
    require_own_subject(user_id, subject)
    return parse_preference_draft(req.sentence)


@router.put("/{user_id}/memory/preferences")
async def put_memory_preferences(
    user_id: str,
    req: PreferencePatchRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    subject: str = Depends(require_user_id),
):
    """按作用域和版本 CAS 更新显式学习偏好，经持久化确认后返回。"""
    user_id = require_own_subject(user_id, subject)
    key = normalize_idempotency_key(idempotency_key)
    if req.scope == "document" and req.document_id:
        await _verify_owned_document(req.document_id, user_id)
    return await update_declared_preferences(
        user_id,
        scope=req.scope,
        document_id=req.document_id,
        expected_revision=req.expected_revision,
        set_preferences=req.set_preferences,
        unset_keys=req.unset_keys,
        expires_at=req.expires_at,
        **({"goal_plan": req.goal_plan} if req.goal_plan is not None else {}),
        idempotency_key=key,
    )


@router.get("/{user_id}/memory")
async def get_memory_overview(
    user_id: str,
    document_id: str | None = None,
    subject: str = Depends(require_user_id),
):
    """查看有界的学习记忆说明与控制状态（默认不导出原始答题正文）。"""
    user_id = require_own_subject(user_id, subject)
    if document_id is not None:
        await _verify_owned_document(document_id, user_id)
    return await build_memory_overview(user_id, document_id=document_id)


@router.put("/{user_id}/memory/controls")
async def put_memory_controls(
    user_id: str,
    req: MemoryControlsPatchRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    subject: str = Depends(require_user_id),
):
    """管理记忆控制：暂停/恢复文档个性化、忽略/恢复单个弱点、清除主动偏好（保留学习历史）。"""
    user_id = require_own_subject(user_id, subject)
    key = normalize_idempotency_key(idempotency_key)
    if req.clear_explicit_preferences_scope is not None:
        if not key:
            raise LearnerMemoryValidationError(
                "清除显式偏好必须提供有效的 Idempotency-Key 请求头"
            )
        if req.expected_preference_revision is None:
            raise LearnerMemoryValidationError(
                "清除显式偏好必须提供 expected_preference_revision"
            )
    elif req.expected_preference_revision is not None:
        raise LearnerMemoryValidationError(
            "仅在清除显式偏好时使用 expected_preference_revision"
        )
    if req.pause_document_id:
        await _verify_owned_document(req.pause_document_id, user_id)
    if req.clear_explicit_preferences_scope == "document" and req.clear_document_id:
        await _verify_owned_document(req.clear_document_id, user_id)
    for ref in req.ignore_weak_points:
        if ref.document_id:
            await _verify_owned_document(ref.document_id, user_id)
    return await update_memory_controls(
        user_id,
        expected_revision=req.expected_revision,
        expected_preference_revision=req.expected_preference_revision,
        pause_document_id=req.pause_document_id,
        resume_document_id=req.resume_document_id,
        ignore_weak_points=[ref.model_dump() for ref in req.ignore_weak_points],
        restore_weak_points=[ref.model_dump() for ref in req.restore_weak_points],
        clear_explicit_preferences_scope=req.clear_explicit_preferences_scope,
        clear_document_id=req.clear_document_id,
        idempotency_key=key,
        require_clear_guards=True,
    )


class SkipPlanItemRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(min_length=1, max_length=128)
    document_id: str | None = Field(default=None, min_length=1, max_length=512)


@router.get("/{user_id}/memory/next-plan")
async def get_next_step_plan(
    user_id: str,
    document_id: str | None = None,
    subject: str = Depends(require_user_id),
):
    """只读观察版下一次学习计划（最多 3 项，默认不影响真实出题）。"""
    user_id = require_own_subject(user_id, subject)
    if document_id is not None:
        await _verify_owned_document(document_id, user_id)
    materials = {document_id} if document_id else set(await practice.list_documents(user_id))
    return await build_next_step_plan(user_id, document_id=document_id, eligible_documents=materials)


@router.post("/{user_id}/memory/next-plan/skip")
async def skip_next_step_plan_item(
    user_id: str,
    req: SkipPlanItemRequest,
    subject: str = Depends(require_user_id),
):
    """跳过下一次计划中的某一项，跳过后不自动复活。"""
    user_id = require_own_subject(user_id, subject)
    if req.document_id is not None:
        await _verify_owned_document(req.document_id, user_id)
    return await skip_plan_item(
        user_id,
        item_id=req.item_id,
        document_id=req.document_id,
    )


@router.get("/{user_id}/memory/strategy-replay")
async def get_strategy_replay(
    user_id: str,
    document_id: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    subject: str = Depends(require_user_id),
):
    """只读观察版教学策略回放（基于用户自己的真实决策与已验证作答，不改变当前教学）。"""
    user_id = require_own_subject(user_id, subject)
    if document_id is not None:
        await _verify_owned_document(document_id, user_id)
    return await replay_user_learning_strategy(
        user_id,
        document_id=document_id,
        limit=limit,
    )


class ConfirmedConceptAliasRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1, max_length=512)
    canonical_name: str = Field(min_length=1, max_length=200)
    alias_text: str = Field(min_length=1, max_length=200)


@router.get("/{user_id}/memory/concepts/aliases")
async def get_confirmed_concept_aliases(
    user_id: str,
    document_id: str | None = None,
    subject: str = Depends(require_user_id),
):
    """查看本人文档的已确认知识点别名映射。"""
    user_id = require_own_subject(user_id, subject)
    if document_id is not None:
        clean_doc = document_id.strip()
        if not clean_doc:
            raise HTTPException(status_code=400, detail="document_id 不能为空")
        await _verify_owned_document(clean_doc, user_id)
        document_id = clean_doc
    items = await list_confirmed_aliases(user_id, document_id=document_id)
    return {"items": items, "total": len(items)}


@router.post("/{user_id}/memory/concepts/aliases")
async def create_confirmed_concept_alias(
    user_id: str,
    req: ConfirmedConceptAliasRequest,
    subject: str = Depends(require_user_id),
):
    """在本人文档内注册已确认的知识点别名（不修改原始学习事件，支持拆分恢复）。"""
    user_id = require_own_subject(user_id, subject)
    clean_doc = req.document_id.strip()
    if not clean_doc:
        raise HTTPException(status_code=400, detail="document_id 不能为空")
    await _verify_owned_document(clean_doc, user_id)
    try:
        return await register_confirmed_alias(
            user_id,
            document_id=clean_doc,
            canonical_name=req.canonical_name,
            alias_text=req.alias_text,
        )
    except ConceptIdentityError as exc:
        raise HTTPException(status_code=400, detail=exc.detail) from None


@router.delete("/{user_id}/memory/concepts/aliases")
async def delete_confirmed_concept_alias(
    user_id: str,
    document_id: str = Query(min_length=1, max_length=512),
    alias_text: str = Query(min_length=1, max_length=200),
    subject: str = Depends(require_user_id),
):
    """撤销本人文档内的已确认知识点别名，恢复原知识点独立状态。"""
    user_id = require_own_subject(user_id, subject)
    clean_doc = document_id.strip()
    if not clean_doc:
        raise HTTPException(status_code=400, detail="document_id 不能为空")
    await _verify_owned_document(clean_doc, user_id)
    try:
        return await remove_confirmed_alias(
            user_id,
            document_id=clean_doc,
            alias_text=alias_text,
        )
    except ConceptIdentityError as exc:
        status = 404 if exc.code in {"alias_not_found", "concept_not_found"} else 400
        raise HTTPException(status_code=status, detail=exc.detail) from None
