import hashlib
import logging
import uuid
from datetime import date

from pydantic import ValidationError

from models.quiz import Question
from models.session import (
    QuestionProvenanceEntry,
    QuestionProvenanceSidecar,
    QuestionView,
    QuizSession,
)
from models.wrong_questions import WrongEntry, WrongQuestionBank
from services import memory as memory_service
from services.concept_identity import get_concept_identity_state, resolve_confirmed_point
from services.memory import _WRONG_QUESTION_SOURCE_PREFIX, list_errors
from services.srs import is_low_confidence_stem_fallback, resolve_due_review_target

logger = logging.getLogger(__name__)


def _get_sessions():
    """延迟导入，避免 services.session 与错题服务循环导入。"""
    from services.session import sessions

    return sessions


def _legacy_entry_id(item: dict) -> str:
    """为升级前没有 error_id 的记录生成稳定标识。"""
    identity = "\x1f".join(
        str(item.get(field, ""))
        for field in ("session_id", "question_index", "question", "correct_answer")
    )
    return f"legacy:{hashlib.sha256(identity.encode('utf-8')).hexdigest()[:20]}"


def _to_wrong_entry(item: dict, document_id: str) -> WrongEntry:
    options = item.get("options")
    question_type = item.get("question_type") or (
        "choice" if options else "short_answer"
    )
    return WrongEntry(
        entry_id=item.get("error_id") or _legacy_entry_id(item),
        document_id=document_id,
        question=item.get("question", ""),
        options=options,
        question_type=question_type,
        correct_answer=item.get("correct_answer", ""),
        explanation=item.get("explanation") or item.get("knowledge_gap") or "",
        user_answer=item.get("user_answer", ""),
        knowledge_gap=item.get("knowledge_gap"),
        session_id=item.get("session_id", "unknown"),
    )


def _valid_wrong_entry(item: dict, document_id: str) -> WrongEntry | None:
    try:
        entry = _to_wrong_entry(item, document_id)
    except ValidationError:
        logger.warning("忽略无法解析的错题记录: %s", item.get("error_id"))
        return None
    if not entry.question or not entry.correct_answer:
        logger.warning("忽略缺少题干或答案的错题记录: %s", entry.entry_id)
        return None
    return entry


async def _entries_for_due_target(
    user_id: str,
    document_id: str,
    target: dict,
) -> list[WrongEntry]:
    source_error_id = target.get("source_error_id")
    if source_error_id:
        error_id = str(source_error_id)
        found = await memory_service.get_bank_events(user_id, "error_log", [error_id])
        raw = found.get(error_id)
        if raw is None or raw.get("document_id") != document_id:
            return []
        item = {**raw, "error_id": raw.get("error_id") or error_id}
        entry = _valid_wrong_entry(item, document_id)
        return [entry] if entry is not None else []

    target_point = (target.get("point") or "").strip()
    if not target_point:
        return []
    # Find source questions before applying any display limit. A scheduled
    # question can be older than every item currently shown in the error bank.
    concepts = await get_concept_identity_state(user_id)
    target_identity = resolve_confirmed_point(concepts, document_id=document_id, point=target_point)
    rows = await memory_service._run_store_io(
        lambda: memory_service._search_all_items(
            memory_service._bank_ns(user_id, "error_log"),
            event_filter={"document_id": document_id},
        ),
        operation_name="find_due_review_source",
    )
    matches = []
    for row in rows:
        raw = row.value
        gap = (raw.get("knowledge_gap") or "").strip()
        if not gap or raw.get("document_id") != document_id:
            continue
        if is_low_confidence_stem_fallback(gap, raw.get("question") or ""):
            continue
        if resolve_confirmed_point(concepts, document_id=document_id, point=gap) != target_identity:
            continue
        matches.append(row)
    # Prefer unresolved errors, then the most recent attempt in each group.
    matches.sort(key=lambda row: (
        not row.value.get("resolved_at"),
        row.value.get("timestamp") or row.value.get("date") or "",
        row.key,
    ), reverse=True)
    for row in matches:
        entry = _valid_wrong_entry({**row.value, "error_id": row.key}, document_id)
        if entry is not None:
            return [entry]
    return []


async def get_wrong_questions(
    document_id: str,
    user_id: str = "default_user",
) -> WrongQuestionBank:
    """从持久学习记忆读取错题；无效的历史记录会被跳过而不拖垮整页。"""
    items = await list_errors(user_id, document_id=document_id, limit=200)
    entries: list[WrongEntry] = []
    for item in items:
        entry = _valid_wrong_entry(item, document_id)
        if entry is not None:
            entries.append(entry)

    return WrongQuestionBank(
        document_id=document_id,
        total=len(entries),
        entries=entries,
    )


async def start_repractice(
    document_id: str,
    user_id: str = "default_user",
) -> tuple[str, list[QuestionView]]:
    """Legacy in-memory wrapper used by direct service callers."""
    sessions = _get_sessions()
    session = await prepare_repractice_session(document_id, user_id=user_id)
    sessions[session.session_id] = session
    return session.session_id, _question_views(session)


def _question_views(session: QuizSession) -> list[QuestionView]:
    return [
        QuestionView(
            index=index,
            question=question.question,
            options=question.options,
            type=question.type,
        )
        for index, question in enumerate(session.questions)
    ]


def build_repractice_provenance(
    session: QuizSession,
    *,
    entries: list[WrongEntry] | None = None,
) -> QuestionProvenanceSidecar:
    """Build a signed server-side provenance sidecar for a wrong-question repractice session."""
    provenance_entries: list[QuestionProvenanceEntry] = []
    if entries is not None:
        for index, entry in enumerate(entries):
            gap = (entry.knowledge_gap or "").strip()[:512] or None
            provenance_entries.append(
                QuestionProvenanceEntry(
                    question_index=index,
                    kind="wrong_question",
                    source_error_id=entry.entry_id,
                    target_point=gap,
                )
            )
    else:
        for index, question in enumerate(session.questions):
            if question.source.startswith(_WRONG_QUESTION_SOURCE_PREFIX):
                error_id = question.source.removeprefix(_WRONG_QUESTION_SOURCE_PREFIX).strip()
                if error_id:
                    provenance_entries.append(
                        QuestionProvenanceEntry(
                            question_index=index,
                            kind="wrong_question",
                            source_error_id=error_id,
                        )
                    )
    return QuestionProvenanceSidecar.build(
        subject=session.user_id,
        document_id=session.document_id,
        origin="wrong_question",
        entries=provenance_entries,
    )


def _build_session_from_entries(
    document_id: str,
    user_id: str,
    entries: list[WrongEntry],
) -> QuizSession:
    questions = [
        Question(
            question=entry.question,
            options=entry.options,
            answer=entry.correct_answer,
            explanation=entry.explanation,
            source=f"wrong-question:{entry.entry_id}",
            type=entry.question_type,
        )
        for entry in entries
    ]

    return QuizSession(
        session_id=str(uuid.uuid4()),
        document_id=document_id,
        user_id=user_id,
        questions=questions,
        user_answers=[],
        status="active",
    )


async def prepare_repractice_with_provenance(
    document_id: str,
    user_id: str = "default_user",
    *,
    due_target_id: str | None = None,
    today: date | None = None,
) -> tuple[QuizSession, QuestionProvenanceSidecar]:
    """Build a wrong-question QuizSession and signed provenance from verified server entries."""
    if due_target_id is not None:
        target = await resolve_due_review_target(
            user_id,
            document_id,
            due_target_id,
            today=today,
        )
        if target is None:
            raise ValueError(
                f"Due review target '{due_target_id}' is unavailable for document '{document_id}'"
            )
        entries = await _entries_for_due_target(user_id, document_id, target)
        if not entries:
            raise ValueError(
                f"No original wrong question found for due target '{due_target_id}'"
            )
    else:
        bank = await get_wrong_questions(document_id, user_id=user_id)
        if not bank.entries:
            raise ValueError(f"No wrong questions for document '{document_id}'")
        entries = bank.entries

    session = _build_session_from_entries(document_id, user_id, entries)
    provenance = build_repractice_provenance(session, entries=entries)
    return session, provenance


async def prepare_repractice_session(
    document_id: str,
    user_id: str = "default_user",
    *,
    due_target_id: str | None = None,
    today: date | None = None,
) -> QuizSession:
    """Build a wrong-question QuizSession without choosing its storage backend."""
    session, _ = await prepare_repractice_with_provenance(
        document_id,
        user_id=user_id,
        due_target_id=due_target_id,
        today=today,
    )
    return session
