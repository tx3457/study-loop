"""User-authored plan fields. Completion is a self-report, never a grade."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class GoalPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    daily_minutes: int = Field(default=20, ge=5, le=240)
    deadline: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    criteria: str = Field(default="", max_length=160)
    status: Literal["active", "completed"] = "active"

    @field_validator("deadline")
    @classmethod
    def valid_day(cls, value):
        return date.fromisoformat(value).isoformat() if value else None

    @field_validator("criteria")
    @classmethod
    def single_line(cls, value):
        if not value.isprintable():
            raise ValueError("验收标准须为单行文本")
        return value.strip()
