"""碎片练习接口：今日概览、生成题卡、取一组题、上报作答。

身份一律来自 Authorization 头（services.auth），请求体里不接受 user_id。
"""

import logging
from datetime import datetime

from chromadb.errors import ChromaError
from fastapi import APIRouter, Depends, HTTPException, Query

from models.practice import (
    DeckBuildResponse,
    PracticeBuildRequest,
    PracticeReviewRequest,
    PracticeReviewResult,
    PracticeSessionRequest,
    PracticeSessionView,
    TodayView,
)
from services.auth import require_user_id
from services.chat_history import chat_history_store
from services.learning_strategy import build_next_step_plan
from services.memory_summaries import get_or_rebuild_global_summary
from services.practice import (
    PracticeCardNotFoundError,
    PracticeDocumentNotFoundError,
    PracticeInvalidChoiceError,
    PracticeStorageError,
    record_review,
    request_build,
    start_session,
    today_summary,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/practice")

_DOCUMENT_NOT_FOUND = "材料不存在或已删除"
_CARD_NOT_FOUND = "题卡不存在或已作废"


def _storage_unavailable(error: ChromaError) -> HTTPException:
    logger.error("practice document lookup failed: error_type=%s", type(error).__name__)
    return HTTPException(status_code=503, detail="文档存储暂时不可用")


@router.get("/today", response_model=TodayView)
async def today(
    local_date: str | None = Query(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    user_id: str = Depends(require_user_id),
):
    """今天要做什么：到期数、新题数、今日进度，以及每份材料的题卡状态。"""
    try:
        summary = await today_summary(user_id, local_date)
    except ChromaError as error:
        raise _storage_unavailable(error) from error
    # A failed recommendation must not block offline cards or trigger any model call.
    try:
        materials = {deck["document_id"] for deck in summary["decks"]}
        plan = await build_next_step_plan(user_id, eligible_documents=materials, local_day=summary["date"])
        if not plan["personalization_paused"]:
            recent = (await get_or_rebuild_global_summary(user_id)).get("recent_window", [])
            last_tutor = ""
            try:
                stamp = await chat_history_store.last_tutor_activity(user_id)
                if stamp is not None:
                    last_tutor = datetime.fromtimestamp(stamp).date().isoformat()
            except Exception as exc:
                logger.warning("tutor activity unavailable error_type=%s", type(exc).__name__)
            plan["last_tutor_activity"] = last_tutor or None
            plan["last_studied"] = max(
                [summary.get("last_practice", ""), last_tutor]
                + [row["date"] for row in recent if row.get("date") and row.get("document_id") in materials]
            )
            summary["learning_plan"] = plan
    except Exception as exc:
        logger.warning("daily plan unavailable error_type=%s", type(exc).__name__)
    return summary


@router.post("/decks/build", response_model=DeckBuildResponse)
async def build_deck(
    request: PracticeBuildRequest,
    user_id: str = Depends(require_user_id),
):
    """为一份材料生成（或继续生成）题卡。后台执行，立即返回当前状态。"""
    try:
        deck = await request_build(user_id, request.document_id, request.local_date)
    except PracticeDocumentNotFoundError as error:
        raise HTTPException(status_code=404, detail=_DOCUMENT_NOT_FOUND) from error
    except ChromaError as error:
        raise _storage_unavailable(error) from error
    return {"deck": deck}


@router.post("/sessions", response_model=PracticeSessionView)
async def create_session(
    request: PracticeSessionRequest,
    user_id: str = Depends(require_user_id),
):
    """取一组题卡。立即返回，不改变复习安排，可以放心预取。

    已经在练的材料新题快用完时，会顺手在后台续出下一批（那一步调用模型）。
    """
    try:
        return await start_session(
            user_id,
            count=request.count,
            document_id=request.document_id,
            local_date=request.local_date,
        )
    except PracticeDocumentNotFoundError as error:
        raise HTTPException(status_code=404, detail=_DOCUMENT_NOT_FOUND) from error
    except ChromaError as error:
        raise _storage_unavailable(error) from error


@router.post("/reviews", response_model=PracticeReviewResult)
async def create_review(
    request: PracticeReviewRequest,
    user_id: str = Depends(require_user_id),
):
    """上报一次作答。同一个 review_id 重发不会重复计分。

    503 表示这次作答没有完整落盘，客户端应当用同一个 review_id 重发。
    """
    try:
        return await record_review(
            user_id,
            review_id=request.review_id,
            session_id=request.session_id,
            card_id=request.card_id,
            selected_index=request.selected_index,
            retry=request.retry,
            local_date=request.local_date,
        )
    except PracticeCardNotFoundError as error:
        raise HTTPException(status_code=404, detail=_CARD_NOT_FOUND) from error
    except PracticeInvalidChoiceError as error:
        raise HTTPException(status_code=422, detail="所选选项不在这张题卡上") from error
    except PracticeStorageError as error:
        raise HTTPException(status_code=503, detail="作答暂时没有保存成功，请稍后重试") from error
    except ChromaError as error:
        raise _storage_unavailable(error) from error
