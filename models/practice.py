"""碎片练习（题卡 + 间隔重复）的请求与响应模型。"""

from typing import Literal

from pydantic import BaseModel, Field, field_validator


_LOCAL_DATE_PATTERN = r"^\d{4}-\d{2}-\d{2}$"
CARD_ID_PATTERN = r"^pc_[0-9a-f]{24}$"

BuildStatus = Literal["not_started", "building", "ready", "complete", "failed"]


class PracticeBuildRequest(BaseModel):
    document_id: str = Field(min_length=1, max_length=512)
    local_date: str | None = Field(default=None, pattern=_LOCAL_DATE_PATTERN)

    @field_validator("document_id")
    @classmethod
    def reject_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("document_id must not be blank")
        return value


class PracticeSessionRequest(BaseModel):
    count: int = Field(default=5, ge=1, le=20)
    document_id: str | None = Field(default=None, max_length=512)
    local_date: str | None = Field(default=None, pattern=_LOCAL_DATE_PATTERN)

    @field_validator("document_id")
    @classmethod
    def blank_means_all_documents(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip() or None


class PracticeReviewRequest(BaseModel):
    # 由客户端生成：同一个 review_id 重发不会重复计分，断网重试才安全。
    review_id: str = Field(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    session_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_-]*$")
    card_id: str = Field(pattern=CARD_ID_PATTERN)
    selected_index: int = Field(ge=0, le=9)
    # 本组内答错后的"再做一遍"：记录但不改变复习安排，也不计入今日统计。
    retry: bool = False
    local_date: str | None = Field(default=None, pattern=_LOCAL_DATE_PATTERN)


class DeckBuild(BaseModel):
    status: BuildStatus
    covered_chunks: int = Field(ge=0)
    total_chunks: int = Field(ge=0)
    error: str | None = None


class DeckView(BaseModel):
    document_id: str
    total: int = Field(ge=0)
    new: int = Field(ge=0)
    due: int = Field(ge=0)
    mastered: int = Field(ge=0)
    build: DeckBuild


class DeckBuildResponse(BaseModel):
    deck: DeckView


class TodayView(BaseModel):
    date: str
    due_count: int = Field(ge=0)
    new_count: int = Field(ge=0)
    answered_today: int = Field(ge=0)
    correct_today: int = Field(ge=0)
    daily_goal: int = Field(ge=1)
    streak_days: int = Field(ge=0)
    suggested_document_id: str | None = None
    decks: list[DeckView]
    learning_plan: dict | None = None


class CardView(BaseModel):
    """一张题卡。答案和解析随卡片下发，客户端本地判对错，不等网络。"""

    card_id: str
    document_id: str
    type: Literal["choice", "true_false"]
    question: str
    options: list[str]
    answer_index: int = Field(ge=0)
    explanation: str
    source: str
    page_number: int | None = None
    kind: Literal["review", "new"]
    streak: int = Field(ge=0)


class PracticeSessionView(BaseModel):
    session_id: str
    date: str
    cards: list[CardView]
    remaining_due: int = Field(ge=0)
    remaining_new: int = Field(ge=0)
    deck: DeckView | None = None


class TodayProgress(BaseModel):
    answered: int = Field(ge=0)
    correct: int = Field(ge=0)
    daily_goal: int = Field(ge=1)
    streak_days: int = Field(ge=0)


class PracticeReviewResult(BaseModel):
    review_id: str
    card_id: str
    correct: bool
    answer_index: int = Field(ge=0)
    # False：这个 review_id 已经记过，或者是 retry，或者这张卡还没到期（今天已经答过）。
    applied: bool
    next_due: str | None = None
    interval_days: int | None = None
    today: TodayProgress
