"""Request-bound scope guards, per-session learning-memory scope state machine, and trusted grade event context."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal

BusinessToolScopeGuard = Callable[[str, dict], str | None]
MemoryScopeMode = Literal["undecided", "global", "document"]

TOOL_GRADE_EVENT_PREFIX = "tge_"

PROFILE_READ_TOOLS = frozenset({"get_user_profile"})
MEMORY_WRITE_TOOLS = frozenset({"update_learning_profile"})
MEMORY_ADAPTIVE_QUIZ_TOOLS = frozenset({"generate_quiz"})
MEMORY_PLANNING_TOOLS = frozenset({"plan_next_step"})
GRADE_TOOLS = frozenset({"grade_answer"})

# Tools that establish or lock the session's learning-memory scope.
# Read-only document retrieval (search_document, etc.) and plain QA do NOT lock.
MEMORY_LOCKING_TOOLS = PROFILE_READ_TOOLS | MEMORY_WRITE_TOOLS | MEMORY_ADAPTIVE_QUIZ_TOOLS
MEMORY_SCOPED_TOOLS = MEMORY_LOCKING_TOOLS | MEMORY_PLANNING_TOOLS
PROVENANCE_REQUIRED_TOOLS = PROFILE_READ_TOOLS | MEMORY_WRITE_TOOLS | MEMORY_PLANNING_TOOLS | GRADE_TOOLS


def _valid_scope_value(value: object, *, max_length: int) -> bool:
    return bool(
        isinstance(value, str)
        and bool(value.strip())
        and len(value) <= max_length
        and not any(ord(character) < 32 or ord(character) == 127 for character in value)
    )


def canonical_grade_digest(grade_result: object) -> str:
    """Stable SHA-256 digest of a single-question grade_result payload."""
    if isinstance(grade_result, str):
        try:
            parsed = json.loads(grade_result)
        except (json.JSONDecodeError, TypeError):
            parsed = {}
    else:
        parsed = grade_result if isinstance(grade_result, dict) else {}
    raw_score = parsed.get("score")
    if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool):
        score = float(raw_score)
    else:
        score = 1.0 if parsed.get("is_correct") else 0.0
    if score == 0:
        score = 0.0
    gaps: list[str] = []
    gap = parsed.get("knowledge_gap")
    if gap:
        gaps.append(str(gap))
    for item in parsed.get("knowledge_gaps", []) or []:
        if item:
            gaps.append(str(item))
    canonical_obj = {
        "question": parsed.get("question"),
        "user_answer": parsed.get("user_answer"),
        "correct_answer": parsed.get("correct_answer"),
        "score": score,
        "knowledge_gaps": gaps,
    }
    encoded = json.dumps(
        canonical_obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TrustedToolGradeContext:
    """Task-local server-issued provenance for a single-question profile update."""

    event_id: str
    subject: str
    document_id: str
    logical_session_id: str
    grade_call_id: str
    grade_digest: str
    observed_at: str


_CURRENT_TOOL_GRADE_CONTEXT: ContextVar[TrustedToolGradeContext | None] = ContextVar(
    "studyloop_trusted_tool_grade_context",
    default=None,
)


def current_tool_grade_context() -> TrustedToolGradeContext | None:
    """Return the active task-local trusted grade event context, if any."""
    return _CURRENT_TOOL_GRADE_CONTEXT.get()


@contextmanager
def trusted_tool_grade_context(
    context: TrustedToolGradeContext,
) -> Iterator[TrustedToolGradeContext]:
    """Bind a server-issued grade context for the current task and always reset it."""
    token = _CURRENT_TOOL_GRADE_CONTEXT.set(context)
    try:
        yield context
    finally:
        _CURRENT_TOOL_GRADE_CONTEXT.reset(token)


@dataclass(frozen=True)
class ToolResultProvenance:
    """Server-owned scope provenance recorded for one successful tool result."""

    call_id: str
    tool_name: str
    subject: str
    memory_mode: MemoryScopeMode
    document_id: str | None
    scope_version: int
    grade_event_id: str | None = None
    grade_digest: str | None = None
    observed_at: str | None = None
    logical_session_id: str | None = None

    def to_dict(self) -> dict[str, object]:
        data: dict[str, object] = {
            "tool_name": self.tool_name,
            "subject": self.subject,
            "memory_mode": self.memory_mode,
            "document_id": self.document_id,
            "scope_version": self.scope_version,
        }
        if self.grade_event_id is not None:
            data["grade_event_id"] = self.grade_event_id
        if self.grade_digest is not None:
            data["grade_digest"] = self.grade_digest
        if self.observed_at is not None:
            data["observed_at"] = self.observed_at
        if self.logical_session_id is not None:
            data["logical_session_id"] = self.logical_session_id
        return data

    @classmethod
    def from_dict(cls, call_id: str, data: dict) -> "ToolResultProvenance":
        return cls(
            call_id=call_id,
            tool_name=str(data["tool_name"]),
            subject=str(data["subject"]),
            memory_mode=data["memory_mode"],
            document_id=data.get("document_id"),
            scope_version=int(data["scope_version"]),
            grade_event_id=data.get("grade_event_id"),
            grade_digest=data.get("grade_digest"),
            observed_at=data.get("observed_at"),
            logical_session_id=data.get("logical_session_id"),
        )


@dataclass
class RequestToolScope:
    """Per-logical-session learning-memory scope state machine (never module-global)."""

    subject: str
    request_document_id: str | None = None
    memory_mode: MemoryScopeMode = "undecided"
    effective_document_id: str | None = None
    version: int = 0
    allow_unbound_document_selection: bool = False
    logical_session_id: str = field(default_factory=lambda: f"ls_{uuid.uuid4().hex}")
    tool_result_provenance: dict[str, ToolResultProvenance] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.memory_mode not in {"undecided", "global", "document"}:
            raise ValueError(f"invalid memory_mode: {self.memory_mode!r}")
        if self.request_document_id is not None:
            if not _valid_scope_value(self.request_document_id, max_length=512):
                raise ValueError("invalid request_document_id")
            if self.memory_mode != "document" or self.effective_document_id != self.request_document_id:
                raise ValueError("bound request must stay in document mode for request_document_id")
        if self.memory_mode == "document":
            if not _valid_scope_value(self.effective_document_id, max_length=512):
                raise ValueError("document mode requires a valid effective_document_id")
        elif self.effective_document_id is not None:
            raise ValueError("non-document mode must not carry effective_document_id")
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 0:
            raise ValueError("scope version must be a non-negative integer")
        if not _valid_scope_value(self.logical_session_id, max_length=128):
            raise ValueError("invalid logical_session_id")

    @classmethod
    def for_request(
        cls,
        *,
        subject: str,
        document_id: str | None,
        allow_unbound_document_selection: bool = False,
        logical_session_id: str | None = None,
    ) -> "RequestToolScope":
        resolved_session_id = logical_session_id or f"ls_{uuid.uuid4().hex}"
        if document_id is not None:
            return cls(
                subject=subject,
                request_document_id=document_id,
                memory_mode="document",
                effective_document_id=document_id,
                version=0,
                allow_unbound_document_selection=allow_unbound_document_selection,
                logical_session_id=resolved_session_id,
            )
        return cls(
            subject=subject,
            request_document_id=None,
            memory_mode="undecided",
            effective_document_id=None,
            version=0,
            allow_unbound_document_selection=allow_unbound_document_selection,
            logical_session_id=resolved_session_id,
        )

    def check_call(self, tool_name: str, arguments: dict) -> str | None:
        """Pure, side-effect-free scope check for raw or server-bound tool arguments."""
        if not isinstance(arguments, dict):
            return "invalid_tool_arguments"
        if "user_id" in arguments:
            supplied_user_id = arguments["user_id"]
            if not _valid_scope_value(supplied_user_id, max_length=128):
                return "invalid_tool_arguments"
            if supplied_user_id != self.subject:
                return "user_scope_mismatch"
        if "document_id" in arguments:
            supplied_document_id = arguments["document_id"]
            if not _valid_scope_value(supplied_document_id, max_length=512):
                return "invalid_tool_arguments"
            if self.request_document_id is None and not self.allow_unbound_document_selection:
                return "document_scope_unbound"
            if (
                self.request_document_id is not None
                and supplied_document_id != self.request_document_id
            ):
                return "document_scope_mismatch"
            if tool_name in MEMORY_SCOPED_TOOLS:
                if (
                    self.memory_mode == "document"
                    and supplied_document_id != self.effective_document_id
                ):
                    return "document_scope_mismatch"
                if self.memory_mode == "global":
                    return "memory_scope_global_locked"
        return None

    def lock_document(self, document_id: str, *, expected_version: int) -> bool:
        """Atomically transition undecided -> document(A) if version matches."""
        if not _valid_scope_value(document_id, max_length=512):
            return False
        if self.version != expected_version:
            return False
        if self.memory_mode == "document":
            return self.effective_document_id == document_id
        if self.memory_mode != "undecided":
            return False
        self.memory_mode = "document"
        self.effective_document_id = document_id
        self.version += 1
        return True

    def lock_global(self, *, expected_version: int) -> bool:
        """Atomically transition undecided -> global if version matches."""
        if self.version != expected_version:
            return False
        if self.memory_mode == "global":
            return True
        if self.memory_mode != "undecided":
            return False
        self.memory_mode = "global"
        self.effective_document_id = None
        self.version += 1
        return True

    def record_tool_result(
        self,
        *,
        call_id: str,
        tool_name: str,
        memory_mode: MemoryScopeMode | None = None,
        document_id: str | None = None,
        scope_version: int | None = None,
        grade_event_id: str | None = None,
        grade_digest: str | None = None,
        observed_at: str | None = None,
    ) -> ToolResultProvenance:
        mode = self.memory_mode if memory_mode is None else memory_mode
        doc = self.effective_document_id if memory_mode is None else document_id
        ver = self.version if scope_version is None else scope_version
        provenance = ToolResultProvenance(
            call_id=call_id,
            tool_name=tool_name,
            subject=self.subject,
            memory_mode=mode,
            document_id=doc,
            scope_version=ver,
            grade_event_id=grade_event_id,
            grade_digest=grade_digest,
            observed_at=observed_at,
            logical_session_id=self.logical_session_id if grade_event_id is not None else None,
        )
        self.tool_result_provenance[call_id] = provenance
        return provenance

    def serialize_provenance(self) -> dict[str, dict[str, object]]:
        return {
            call_id: prov.to_dict()
            for call_id, prov in self.tool_result_provenance.items()
        }


def build_business_tool_scope_guard(
    *,
    user_id: str,
    document_id: str | None,
    allow_unbound_document_selection: bool = False,
    tool_scope: RequestToolScope | None = None,
) -> BusinessToolScopeGuard:
    """Bind model-supplied identity fields to the enclosing API request.

    An unbound request denies document-scoped calls by default. Callers with
    an established dynamic-selection contract must opt in explicitly. Once a
    document is bound, an explicit tool argument cannot escape it.
    """
    if tool_scope is not None:
        return tool_scope.check_call

    def guard(_tool_name: str, arguments: dict) -> str | None:
        if not isinstance(arguments, dict):
            return "invalid_tool_arguments"
        if "user_id" in arguments:
            supplied_user_id = arguments["user_id"]
            if not _valid_scope_value(supplied_user_id, max_length=128):
                return "invalid_tool_arguments"
            if supplied_user_id != user_id:
                return "user_scope_mismatch"
        if "document_id" in arguments:
            supplied_document_id = arguments["document_id"]
            if not _valid_scope_value(supplied_document_id, max_length=512):
                return "invalid_tool_arguments"
            if document_id is None and not allow_unbound_document_selection:
                return "document_scope_unbound"
            if document_id is not None and supplied_document_id != document_id:
                return "document_scope_mismatch"
        return None

    return guard
