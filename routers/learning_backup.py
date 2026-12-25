"""Explicit, private backup of browser-owned notes and course groupings.

Nothing in this module runs automatically: the authenticated client must call
GET, PUT, or DELETE. The durable memory bank stores one latest snapshot per
subject and never feeds this private payload into model context.
"""

import json
from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from services.auth import require_user_id
from services import memory


router = APIRouter(prefix="/learning-backup")

_BANK = "learning_backup"
MAX_BACKUP_BYTES = int(3.5 * 1024 * 1024)
MAX_NOTES = 5_000
MAX_COURSES = 200
MAX_DOCUMENTS_PER_COURSE = 500


class BackupNote(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=MAX_BACKUP_BYTES)
    documentId: str | None = Field(default=None, min_length=1, max_length=512)
    conversationId: str | None = Field(default=None, min_length=1, max_length=128)
    confirmed: Literal[True]
    createdAt: str = Field(min_length=1, max_length=64)
    updatedAt: str = Field(min_length=1, max_length=64)

    @field_validator("confirmed", mode="before")
    @classmethod
    def validate_confirmed_literal(cls, value):
        if value is not True:
            raise ValueError("confirmed must be the boolean true")
        return value

    @field_validator("id", "text")
    @classmethod
    def validate_nonblank_text(cls, value: str) -> str:
        if not value.strip() or value != value.strip():
            raise ValueError("text fields must be non-blank and trimmed")
        return value

    @field_validator("documentId", "conversationId")
    @classmethod
    def validate_optional_id(cls, value: str | None) -> str | None:
        if value is not None and (not value.strip() or value != value.strip()):
            raise ValueError("optional ids must be null or non-blank trimmed strings")
        return value

    @field_validator("createdAt", "updatedAt")
    @classmethod
    def validate_iso_timestamp(cls, value: str) -> str:
        if value != value.strip():
            raise ValueError("timestamps must be trimmed")
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("timestamps must be valid ISO-8601 values") from exc
        if parsed.tzinfo is None:
            raise ValueError("timestamps must include a timezone")
        return value


class BackupCourse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: str = Field(min_length=1, max_length=100)
    name: str = Field(min_length=1, max_length=80)
    goal: str = Field(max_length=500)
    documentIds: list[str] = Field(max_length=MAX_DOCUMENTS_PER_COURSE)

    @field_validator("id", "name")
    @classmethod
    def validate_nonblank_text(cls, value: str) -> str:
        if not value.strip() or value != value.strip():
            raise ValueError("course ids and names must be non-blank and trimmed")
        return value

    @field_validator("goal")
    @classmethod
    def validate_goal(cls, value: str) -> str:
        if value != value.strip():
            raise ValueError("course goals must be trimmed")
        return value

    @model_validator(mode="after")
    def validate_document_ids(self):
        if any(
            not value.strip() or value != value.strip() or len(value) > 512
            for value in self.documentIds
        ):
            raise ValueError("documentIds must contain trimmed strings up to 512 characters")
        if len(set(self.documentIds)) != len(self.documentIds):
            raise ValueError("documentIds must be unique")
        return self


class LearningBackupSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    version: Literal[1]
    notes: list[BackupNote] = Field(max_length=MAX_NOTES)
    courses: list[BackupCourse] = Field(max_length=MAX_COURSES)

    @field_validator("version", mode="before")
    @classmethod
    def validate_exact_version(cls, value):
        if type(value) is not int or value != 1:
            raise ValueError("version must be the integer 1")
        return value

    @model_validator(mode="after")
    def validate_unique_ids(self):
        note_ids = [note.id for note in self.notes]
        course_ids = [course.id for course in self.courses]
        if len(set(note_ids)) != len(note_ids):
            raise ValueError("note ids must be unique")
        if len(set(course_ids)) != len(course_ids):
            raise ValueError("course ids must be unique")
        return self


class PutLearningBackupRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    expected_revision: int = Field(ge=0)
    snapshot: LearningBackupSnapshot


class LearningBackupResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    revision: int = Field(ge=0)
    snapshot: LearningBackupSnapshot | None


class _RevisionConflict(Exception):
    pass


def _public_state(state: dict | None) -> dict:
    if state is None:
        return {"revision": 0, "snapshot": None}
    revision = state.get("revision")
    snapshot = state.get("snapshot")
    if (
        isinstance(revision, bool)
        or not isinstance(revision, int)
        or revision < 0
        or (snapshot is not None and not isinstance(snapshot, dict))
    ):
        raise HTTPException(status_code=503, detail="学习备份暂时不可用")
    try:
        validated = (
            LearningBackupSnapshot.model_validate(snapshot).model_dump(mode="json")
            if snapshot is not None
            else None
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail="学习备份暂时不可用") from exc
    return {"revision": revision, "snapshot": validated}


def _enforce_total_size(snapshot: dict) -> None:
    encoded = json.dumps(
        snapshot,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    if len(encoded) > MAX_BACKUP_BYTES:
        raise HTTPException(status_code=413, detail="学习备份超过 3.5 MiB 上限")


@router.get("", response_model=LearningBackupResponse)
async def get_learning_backup(user_id: str = Depends(require_user_id)):
    return _public_state(await memory.read_bank_state(user_id, _BANK))


async def _mutate_durably(user_id: str, mutator):
    async with memory.track_memory_commit():
        result = await memory.mutate_bank_state(user_id, _BANK, mutator)
        await memory.ensure_durable_memory_persistence()
        return result


@router.put("", response_model=LearningBackupResponse)
async def put_learning_backup(
    request: PutLearningBackupRequest,
    user_id: str = Depends(require_user_id),
):
    desired = request.snapshot.model_dump(mode="json")
    _enforce_total_size(desired)

    def apply(current: dict | None):
        public = _public_state(current)
        if public["snapshot"] == desired:
            if request.expected_revision in {
                public["revision"],
                max(0, public["revision"] - 1),
            }:
                return current or public, public
            raise _RevisionConflict
        if public["revision"] != request.expected_revision:
            raise _RevisionConflict
        updated = {
            "revision": public["revision"] + 1,
            "snapshot": desired,
            "last_delete_expected_revision": None,
        }
        return updated, _public_state(updated)

    try:
        return await _mutate_durably(user_id, apply)
    except _RevisionConflict:
        raise HTTPException(status_code=409, detail="学习备份版本冲突") from None


@router.delete("", response_model=LearningBackupResponse)
async def delete_learning_backup(
    expected_revision: int = Query(ge=0),
    user_id: str = Depends(require_user_id),
):
    def apply(current: dict | None):
        public = _public_state(current)
        if (
            public["snapshot"] is None
            and isinstance(current, dict)
            and current.get("last_delete_expected_revision") == expected_revision
        ):
            return current, public
        if public["revision"] != expected_revision:
            raise _RevisionConflict
        updated = {
            "revision": public["revision"] + 1,
            "snapshot": None,
            "last_delete_expected_revision": expected_revision,
        }
        return updated, _public_state(updated)

    try:
        return await _mutate_durably(user_id, apply)
    except _RevisionConflict:
        raise HTTPException(status_code=409, detail="学习备份版本冲突") from None
