import logging

from fastapi import APIRouter, Body, Depends, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from models.session import QuestionView, QuizSessionAggregate
from models.wrong_questions import WrongQuestionBank
from services.auth import require_user_id
from services.idempotency import (
    IdempotencyConflictError,
    ReceiptLease,
    abort_idempotency_claim,
    normalize_idempotency_key,
    request_idempotency,
)
from services.quiz_sessions import (
    QuizSessionAlreadyExistsError,
    QuizSessionApiError,
    QuizSessionCapacityError,
    QuizSessionCorruptError,
    QuizSessionPayloadTooLargeError,
    QuizSessionStartConflictError,
    quiz_sessions,
)
from services.session import question_views
from services.srs import DUE_TARGET_ID_PATTERN
from services.wrong_questions import (
    get_wrong_questions,
    prepare_repractice_with_provenance,
    VariantReviewGenerationError,
)


router = APIRouter(prefix="/wrong-questions")
logger = logging.getLogger(__name__)
_VARIANT_START_OPERATION = "wrong_questions.variant_practice.v1"


class RepracticeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    due_target_id: str | None = Field(default=None, pattern=DUE_TARGET_ID_PATTERN)
    variant: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def validate_variant_target(self):
        if self.variant and self.due_target_id is None:
            raise ValueError("variant requires due_target_id")
        return self


class RepracticeResponse(BaseModel):
    session_id: str
    total: int
    questions: list[QuestionView]
    revision: int
    expires_at: float


@router.get("/{document_id}", response_model=WrongQuestionBank)
async def list_wrong_questions(
    document_id: str,
    user_id: str = Depends(require_user_id),
):
    # user_id 曾经是 query 参数：换个值就能读别人的错题本。现在只来自可信身份。
    return await get_wrong_questions(document_id, user_id=user_id)


def _response(record) -> RepracticeResponse:
    if record.expired:
        raise QuizSessionApiError(
            410,
            "quiz_session_expired",
            "错题重练会话已过期，请重新开始",
            reason="expired",
        )
    session = record.aggregate.session
    return RepracticeResponse(
        session_id=session.session_id,
        total=len(session.questions),
        questions=question_views(session),
        revision=record.revision,
        expires_at=record.expires_at,
    )


async def _find_started_variant(
    key: str,
    request_payload: dict,
):
    try:
        return await quiz_sessions.find_start(key, request_payload)
    except QuizSessionStartConflictError as exc:
        raise IdempotencyConflictError(exc.reason) from exc
    except QuizSessionCorruptError as exc:
        raise QuizSessionApiError(
            503,
            "quiz_session_corrupt",
            "错题重练会话数据无效，请重新开始",
        ) from exc
    except Exception as exc:
        logger.error(
            "durable wrong-practice start lookup failed: %s",
            type(exc).__name__,
        )
        raise QuizSessionApiError(
            503,
            "quiz_session_store_unavailable",
            "错题重练会话存储暂时不可用",
        ) from exc


async def _release_variant_claim(lease: ReceiptLease | None) -> None:
    if lease is None:
        return
    try:
        await abort_idempotency_claim(request_idempotency, lease)
    except Exception as exc:
        # The quiz-session start row, not this temporary receipt, is the
        # canonical replay result. A failed cleanup therefore must not turn a
        # successfully stored session into an HTTP failure; the lease remains
        # reclaimable after its bounded expiry.
        logger.error(
            "wrong-practice variant claim cleanup failed: %s",
            type(exc).__name__,
        )


@router.post("/{document_id}/practice", response_model=RepracticeResponse)
async def repractice(
    document_id: str,
    req: RepracticeRequest | None = Body(default=None),
    user_id: str = Depends(require_user_id),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
):
    key = normalize_idempotency_key(idempotency_key)
    due_target_id = req.due_target_id if req is not None else None
    variant = bool(req.variant) if req is not None else False
    request_payload = {
        "origin": "wrong_question",
        "document_id": document_id,
        "user_id": user_id,
    }
    if due_target_id is not None:
        request_payload["due_target_id"] = due_target_id
    if variant:
        request_payload["variant"] = True
        if key is None:
            raise HTTPException(
                status_code=400,
                detail="变式复测需要 Idempotency-Key",
            )
    if key:
        existing = await _find_started_variant(key, request_payload)
        if existing is not None:
            return _response(existing)

    variant_lease = None
    if variant and key:
        try:
            decision = await request_idempotency.begin(
                key,
                _VARIANT_START_OPERATION,
                request_payload,
            )
        except IdempotencyConflictError:
            raise
        except Exception as exc:
            logger.error(
                "durable wrong-practice variant claim failed: %s",
                type(exc).__name__,
            )
            raise QuizSessionApiError(
                503,
                "quiz_session_store_unavailable",
                "错题重练会话存储暂时不可用",
            ) from exc
        if decision.replayed:
            # A receipt is only a generation mutex. Never serve question data
            # from its independent response cache; only the quiz-session row is
            # authoritative and recoverable by the rest of the session API.
            existing = await _find_started_variant(key, request_payload)
            if existing is None:
                raise QuizSessionApiError(
                    503,
                    "quiz_session_store_unavailable",
                    "错题重练会话暂时无法恢复",
                )
            return _response(existing)
        variant_lease = decision.lease
        if variant_lease is None:
            raise RuntimeError("variant idempotency claim returned without ownership data")

    try:
        if variant_lease is not None:
            # A creator can commit and release its receipt between our first
            # lookup and claim acquisition. Re-read after ownership so that
            # this contender recovers that canonical session instead of
            # generating another quiz. This lookup stays under the same
            # finally as generation so every error releases the claim.
            existing = await _find_started_variant(key, request_payload)
            if existing is not None:
                return _response(existing)

        try:
            session, provenance = await prepare_repractice_with_provenance(
                document_id,
                user_id=user_id,
                due_target_id=due_target_id,
                variant=variant,
            )
        except VariantReviewGenerationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            detail = (
                "该到期复习项不存在、未到期或暂不可复测"
                if due_target_id is not None
                else "该文档暂无可重练错题"
            )
            raise HTTPException(status_code=404, detail=detail) from exc

        aggregate = QuizSessionAggregate(
            origin="wrong_question",
            session=session,
            question_provenance=provenance,
        )
        try:
            creation = await quiz_sessions.create(
                aggregate,
                start_key=key,
                start_request=request_payload if key else None,
            )
            return _response(creation.record)
        except QuizSessionPayloadTooLargeError as exc:
            raise QuizSessionApiError(
                413,
                "quiz_session_too_large",
                "错题数量过多，请先完成部分错题后再试",
            ) from exc
        except QuizSessionCapacityError as exc:
            raise QuizSessionApiError(
                503,
                "quiz_session_capacity",
                "当前进行中的答题会话过多，请稍后重试",
            ) from exc
        except QuizSessionStartConflictError as exc:
            raise IdempotencyConflictError(exc.reason) from exc
        except QuizSessionAlreadyExistsError as exc:
            logger.error("generated duplicate wrong-practice session identifier")
            raise QuizSessionApiError(
                503,
                "quiz_session_store_unavailable",
                "错题重练会话暂时无法创建",
            ) from exc
        except QuizSessionCorruptError as exc:
            raise QuizSessionApiError(
                503,
                "quiz_session_corrupt",
                "错题重练会话数据无效，请重新开始",
            ) from exc
        except Exception as exc:
            logger.error(
                "durable wrong-practice session create failed: %s",
                type(exc).__name__,
            )
            raise QuizSessionApiError(
                503,
                "quiz_session_store_unavailable",
                "错题重练会话存储暂时不可用",
            ) from exc
    finally:
        await _release_variant_claim(variant_lease)
