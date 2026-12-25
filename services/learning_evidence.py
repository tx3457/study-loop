"""Durable task-scoped Quiz assistance and retention evidence."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from models.session import (
    AssistanceReceipt,
    compute_learning_question_fingerprint,
    LearningEvidenceSidecar,
    QuestionLearningEvidenceState,
    QuizSession,
)
from services.concept_identity import make_concept_id
from services.quiz_sessions import QuizSessionStore, StoredQuizSession, quiz_sessions


_TABLE = "studyloop_learning_evidence"
_MAX_HINT_LEVEL = 3
AssistanceAction = Literal["show", "hint", "leave"]
logger = logging.getLogger(__name__)


class AssistanceError(RuntimeError):
    pass


class AssistanceConflictError(AssistanceError):
    pass


class AssistanceStaleError(AssistanceError):
    pass


class AssistanceUnavailableError(AssistanceError):
    pass


def build_learning_evidence(
    session: QuizSession,
    task: dict[str, Any] | None,
) -> LearningEvidenceSidecar | None:
    """Bind a formal task when its browser-safe Quiz questions are published."""
    if task is None:
        return None
    subject = str(task.get("subject") or session.user_id).strip()
    task_id = str(task.get("task_id") or "").strip()
    document_id = str(task.get("document_id") or session.document_id).strip()
    engine_ref = str(task.get("engine_ref") or session.session_id).strip()
    kind = str(task.get("kind") or "quiz")
    if (
        not task_id
        or subject != session.user_id
        or document_id != session.document_id
        or engine_ref != session.session_id
        or kind != "quiz"
    ):
        raise ValueError("learning evidence task does not match quiz session scope")
    goal_id = task.get("goal_id")
    scope_version = task.get("scope_version")
    document_version = str(task.get("document_version") or "").strip() or None
    return LearningEvidenceSidecar(
        subject=subject,
        task_id=task_id,
        document_id=document_id,
        document_version=document_version,
        goal_id=(str(goal_id).strip() if goal_id else None),
        scope_version=(int(scope_version) if scope_version is not None else None),
        questions=[
            QuestionLearningEvidenceState(
                question_index=index,
                question_fingerprint=compute_learning_question_fingerprint(
                    document_id,
                    question,
                    document_version=document_version,
                ),
                question_type=question.type,
                exposure_status="unknown",
                hint_status="unknown",
            )
            for index, question in enumerate(session.questions)
        ],
    )


def _safe_verified_topic(record: StoredQuizSession, question_index: int) -> str | None:
    """Return only a short, server-verified topic that cannot expose an answer."""
    provenance = record.aggregate.question_provenance
    if provenance is None:
        return None
    entry = next(
        (
            item
            for item in provenance.entries
            if item.question_index == question_index and item.kind == "concept_target"
        ),
        None,
    )
    if entry is None or not entry.target_point:
        return None
    topic = " ".join(entry.target_point.split())
    if not 2 <= len(topic) <= 80 or not re.fullmatch(r"[\w\s·•—–\-/（）()]+", topic):
        return None

    question = record.aggregate.session.questions[question_index]

    def compact(value: str) -> str:
        return "".join(char for char in value.casefold() if char.isalnum())

    topic_key = compact(topic)
    if len(topic_key) < 2:
        return None
    answer_key = compact(question.answer)
    forbidden_keys = [compact(value) for value in question.options or []]
    if len(answer_key) > 1 or not question.options:
        forbidden_keys.append(answer_key)
    for value_key in forbidden_keys:
        if value_key and (topic_key in value_key or value_key in topic_key):
            return None
    return topic


def _rule_hint(record: StoredQuizSession, question_index: int, hint_level: int) -> str:
    question_type = record.aggregate.learning_evidence.questions[question_index].question_type
    topic = _safe_verified_topic(record, question_index)
    if hint_level == 1:
        if question_type == "choice":
            return "先回忆这道选择题涉及的核心定义，再判断题干是在问条件、结论还是反例。"
        if question_type == "true_false":
            return "先回忆这道判断题涉及的核心定义，再区分陈述中的条件与结论。"
        return "先回忆这道题涉及的核心定义，并用自己的话说清题目要你求什么。"
    if hint_level == 2:
        if topic:
            return f"已核验知识点：{topic}。请围绕它列出题目的已知条件、限制和目标。"
        return "当前没有可安全展示的已核验知识点；请只列出题目的已知条件、限制和目标。"
    if question_type == "choice":
        return "按三步推进：先列必要条件，再逐个核对各候选内容是否全部满足，最后用反例排除不成立者。"
    if question_type == "true_false":
        return "按三步推进：拆出前提与结论，检查推理方向，再尝试构造反例后作出判断。"
    return "按三步推进：写出已知与目标，选用相关定义建立中间关系，最后逐步检查推导是否完整。"


def _effective_hint_level(status: str, hint_level: int) -> int:
    if hint_level > 0:
        return hint_level
    return 1 if status in {"requested", "shown"} else 0


def _key_hash(key: str) -> str:
    clean = key.strip()
    if not clean or len(clean) > 256:
        raise AssistanceConflictError("invalid assistance idempotency key")
    return hashlib.sha256(clean.encode("utf-8")).hexdigest()


def _request_hash(
    *,
    subject: str,
    task_id: str,
    question_index: int,
    revision: int,
    action: AssistanceAction,
) -> str:
    canonical = json.dumps(
        [subject, task_id, question_index, revision, action],
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class LearningEvidenceStore:
    """Independent durable ledger for accepted question-level evidence."""

    def __init__(
        self,
        *,
        database_url: str | None = None,
        sqlite_path: str | None = None,
    ) -> None:
        if database_url and sqlite_path:
            raise ValueError("database_url and sqlite_path are mutually exclusive")
        self.database_url = database_url
        self.sqlite_path = (
            sqlite_path
            or os.getenv("LEARNING_EVIDENCE_DB_PATH")
            or os.getenv("QUIZ_SESSION_DB_PATH")
            or "./.learning_evidence.sqlite3"
        )
        self._schema_ready = False
        self._schema_lock = threading.Lock()

    @classmethod
    def from_environment(cls) -> "LearningEvidenceStore":
        return cls(database_url=os.getenv("DATABASE_URL") or None)

    @property
    def _postgres(self) -> bool:
        return self.database_url is not None

    @property
    def _placeholder(self) -> str:
        return "%s" if self._postgres else "?"

    def _connect(self):
        if self.database_url:
            import psycopg

            return psycopg.connect(self.database_url, connect_timeout=5)
        path = Path(self.sqlite_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path, timeout=10)
        connection.execute("PRAGMA busy_timeout = 10000")
        return connection

    @contextmanager
    def _transaction(self, *, write: bool = False):
        connection = self._connect()
        try:
            if write and not self._postgres:
                connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _ensure_schema(self) -> None:
        if self._schema_ready:
            return
        with self._schema_lock:
            if self._schema_ready:
                return
            with self._transaction(write=True) as connection:
                connection.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS {_TABLE} (
                        evidence_id TEXT PRIMARY KEY,
                        subject TEXT NOT NULL,
                        task_id TEXT,
                        session_id TEXT NOT NULL,
                        document_id TEXT NOT NULL,
                        question_index INTEGER NOT NULL CHECK (question_index >= 0),
                        question_fingerprint TEXT NOT NULL,
                        concept_target_json TEXT,
                        goal_id TEXT,
                        scope_version INTEGER,
                        business_date TEXT NOT NULL,
                        accepted_at DOUBLE PRECISION NOT NULL,
                        correct BOOLEAN NOT NULL,
                        exposure_status TEXT NOT NULL,
                        hint_status TEXT NOT NULL,
                        attribution_status TEXT NOT NULL,
                        novelty_status TEXT NOT NULL,
                        source_kind TEXT NOT NULL,
                        trace_version INTEGER NOT NULL,
                        UNIQUE (subject, session_id, question_index)
                    )
                    """
                )
                connection.execute(
                    f"""CREATE INDEX IF NOT EXISTS {_TABLE}_subject_document_time_idx
                    ON {_TABLE} (subject, document_id, accepted_at, evidence_id)"""
                )
                connection.execute(
                    f"""CREATE INDEX IF NOT EXISTS {_TABLE}_scope_time_idx
                    ON {_TABLE} (subject, document_id, goal_id, scope_version, accepted_at, evidence_id)"""
                )
                connection.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS {_TABLE}_exposures (
                        exposure_id TEXT PRIMARY KEY,
                        subject TEXT NOT NULL,
                        task_id TEXT,
                        session_id TEXT NOT NULL,
                        document_id TEXT NOT NULL,
                        question_index INTEGER NOT NULL,
                        question_fingerprint TEXT NOT NULL,
                        first_seen_at DOUBLE PRECISION NOT NULL,
                        UNIQUE (subject, session_id, question_index)
                    )
                    """
                )
                connection.execute(
                    f"""CREATE INDEX IF NOT EXISTS {_TABLE}_exposures_lookup_idx
                    ON {_TABLE}_exposures
                    (subject, document_id, question_fingerprint, first_seen_at)"""
                )
            self._schema_ready = True

    async def append(self, evidence: dict[str, Any]) -> None:
        await asyncio.to_thread(self._append_sync, dict(evidence))

    def _append_sync(self, evidence: dict[str, Any]) -> None:
        self._ensure_schema()
        p = self._placeholder
        concept_json = (
            json.dumps(
                evidence["concept_target"],
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            if evidence.get("concept_target") is not None
            else None
        )
        values = (
            evidence["evidence_id"], evidence["subject"], evidence.get("task_id"),
            evidence["session_id"], evidence["document_id"], evidence["question_index"],
            evidence["question_fingerprint"], concept_json, evidence.get("goal_id"),
            evidence.get("scope_version"), evidence["business_date"], evidence["accepted_at"],
            evidence["correct"], evidence["exposure_status"], evidence["hint_status"],
            evidence["attribution_status"], evidence["novelty_status"],
            evidence["source_kind"], evidence["trace_version"],
        )
        with self._transaction(write=True) as connection:
            connection.execute(
                f"""
                INSERT INTO {_TABLE} (
                    evidence_id, subject, task_id, session_id, document_id,
                    question_index, question_fingerprint, concept_target_json,
                    goal_id, scope_version, business_date, accepted_at, correct,
                    exposure_status, hint_status, attribution_status, novelty_status, source_kind,
                    trace_version
                ) VALUES ({', '.join([p] * 19)})
                ON CONFLICT (evidence_id) DO NOTHING
                """,
                values,
            )

    async def list_learning_evidence(
        self,
        subject: str,
        *,
        document_id: str,
        goal_id: str | None = None,
        scope_version: int | None = None,
        limit: int | None = 1000,
    ) -> list[dict[str, Any]]:
        if not subject.strip() or not document_id.strip():
            raise ValueError("subject and document_id are required")
        if limit is None:
            if not goal_id or not scope_version:
                raise ValueError("a complete history requires a goal and a scope version")
        elif limit < 1 or limit > 1000:
            raise ValueError("limit must be between 1 and 1000")
        return await asyncio.to_thread(
            self._list_sync, subject, document_id, goal_id, scope_version, limit
        )

    def _list_sync(self, subject, document_id, goal_id, scope_version, limit):
        self._ensure_schema()
        p = self._placeholder
        clauses = [f"subject = {p}", f"document_id = {p}"]
        params: list[Any] = [subject, document_id]
        if goal_id is not None:
            clauses.append(f"goal_id = {p}")
            params.append(goal_id)
        if scope_version is not None:
            clauses.append(f"scope_version = {p}")
            params.append(scope_version)
        # Select the newest N first, then present that window chronologically.
        # A frozen goal must also retain its infrequently tested concepts.
        limit_sql = ""
        if limit is not None:
            limit_sql = f"LIMIT {p}"
            params.append(limit)
        with self._transaction() as connection:
            rows = connection.execute(
                f"""
                SELECT evidence_id, subject, task_id, session_id, document_id,
                       question_index, question_fingerprint, concept_target_json,
                       goal_id, scope_version, business_date, accepted_at, correct,
                       exposure_status, hint_status, attribution_status, novelty_status, source_kind,
                       trace_version
                FROM {_TABLE} WHERE {' AND '.join(clauses)}
                ORDER BY accepted_at DESC, evidence_id DESC {limit_sql}
                """,
                tuple(params),
            ).fetchall()
        return [
            {
                "evidence_id": row[0], "subject": row[1], "task_id": row[2],
                "session_id": row[3], "document_id": row[4], "question_index": row[5],
                "question_fingerprint": row[6],
                "concept_target": json.loads(row[7]) if row[7] else None,
                "goal_id": row[8], "scope_version": row[9], "business_date": row[10],
                "accepted_at": float(row[11]), "correct": bool(row[12]),
                "exposure_status": row[13], "hint_status": row[14],
                "attribution_status": row[15], "novelty_status": row[16],
                "source_kind": row[17], "trace_version": row[18],
            }
            for row in reversed(rows)
        ]

    async def record_exposure(
        self,
        *,
        subject: str,
        task_id: str | None,
        session_id: str,
        document_id: str,
        question_index: int,
        question_fingerprint: str,
        seen_at: float,
    ) -> None:
        await asyncio.to_thread(
            self._record_exposure_sync,
            subject, task_id, session_id, document_id, question_index,
            question_fingerprint, seen_at,
        )

    def _record_exposure_sync(
        self, subject, task_id, session_id, document_id, question_index,
        question_fingerprint, seen_at,
    ) -> None:
        self._ensure_schema()
        p = self._placeholder
        raw = json.dumps(
            [subject, session_id, question_index],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        exposure_id = "qx_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]
        with self._transaction(write=True) as connection:
            connection.execute(
                f"""
                INSERT INTO {_TABLE}_exposures (
                    exposure_id, subject, task_id, session_id, document_id,
                    question_index, question_fingerprint, first_seen_at
                ) VALUES ({', '.join([p] * 8)})
                ON CONFLICT (exposure_id) DO NOTHING
                """,
                (
                    exposure_id, subject, task_id, session_id, document_id,
                    question_index, question_fingerprint, seen_at,
                ),
            )

    async def was_seen_in_other_session(
        self,
        *,
        subject: str,
        session_id: str,
        document_id: str,
        question_fingerprint: str,
    ) -> bool:
        return await asyncio.to_thread(
            self._was_seen_in_other_session_sync,
            subject, session_id, document_id, question_fingerprint,
        )

    def _was_seen_in_other_session_sync(
        self, subject, session_id, document_id, question_fingerprint,
    ) -> bool:
        self._ensure_schema()
        p = self._placeholder
        with self._transaction() as connection:
            row = connection.execute(
                f"""
                SELECT 1 FROM {_TABLE}_exposures
                WHERE subject = {p} AND document_id = {p}
                  AND question_fingerprint = {p} AND session_id <> {p}
                LIMIT 1
                """,
                (subject, document_id, question_fingerprint, session_id),
            ).fetchone()
        return row is not None


class LearningEvidenceService:
    def __init__(
        self,
        *,
        quiz_store: QuizSessionStore,
        evidence_store: LearningEvidenceStore,
        task_store=None,
        suggestion_refresher=None,
    ) -> None:
        self.quiz_store = quiz_store
        self.evidence_store = evidence_store
        self.task_store = task_store
        self.suggestion_refresher = suggestion_refresher

    async def _canonical_task(self, subject: str, task: dict[str, Any]) -> dict[str, Any]:
        task_id = str(task.get("task_id") or "").strip()
        if not task_id:
            raise AssistanceConflictError("missing task binding")
        store = self.task_store
        if store is None:
            from services.tutor_tasks import tutor_tasks

            store = tutor_tasks
        canonical = await store.get_task(subject, task_id)
        if not isinstance(canonical, dict):
            raise AssistanceConflictError("task is unavailable")
        for field in ("task_id", "kind", "engine_ref", "document_id"):
            if str(task.get(field) or "") != str(canonical.get(field) or ""):
                raise AssistanceConflictError("task binding changed")
        if canonical.get("kind") != "quiz" or not canonical.get("engine_ref"):
            raise AssistanceConflictError("task is not a Quiz")
        if str(canonical.get("state") or "") in {
            "completed", "expired", "cancelled", "failed",
        }:
            raise AssistanceStaleError("task is no longer active")
        return canonical

    async def _persist_exposure(
        self,
        record: StoredQuizSession,
        question_index: int,
    ) -> None:
        sidecar = record.aggregate.learning_evidence
        if sidecar is None:
            return
        state = sidecar.questions[question_index]
        if state.exposure_status != "seen":
            return
        await self.evidence_store.record_exposure(
            subject=sidecar.subject,
            task_id=sidecar.task_id,
            session_id=record.aggregate.session.session_id,
            document_id=sidecar.document_id,
            question_index=question_index,
            question_fingerprint=state.question_fingerprint,
            seen_at=record.updated_at,
        )

    @staticmethod
    def _replay_result(
        record: StoredQuizSession,
        *,
        key_hash: str,
        request_hash: str,
    ) -> dict[str, Any] | None:
        sidecar = record.aggregate.learning_evidence
        if sidecar is None:
            return None
        receipt = sidecar.assistance_receipts.get(key_hash)
        if receipt is None:
            return None
        if receipt.request_hash != request_hash:
            raise AssistanceConflictError("assistance key reused with different command")
        if receipt.action == "hint" and receipt.status == "requested":
            return None
        question = sidecar.questions[receipt.question_index]
        hint_level = (
            _effective_hint_level(receipt.status, receipt.hint_level)
            if receipt.action == "hint"
            else receipt.hint_level
        )
        result: dict[str, Any] = {
            "revision": record.revision,
            "question_index": receipt.question_index,
            "exposure_status": question.exposure_status,
            "hint_status": question.hint_status,
            "hint_level": hint_level,
            "max_hint_level": _MAX_HINT_LEVEL,
        }
        if receipt.action in {"show", "hint"} and hint_level > 0:
            result["hint"] = _rule_hint(record, receipt.question_index, hint_level)
        return result

    async def record_assistance(
        self,
        *,
        task: dict[str, Any],
        subject: str,
        question_index: int,
        revision: int,
        key: str,
        action: AssistanceAction,
    ) -> dict[str, Any]:
        if action not in {"show", "hint", "leave"}:
            raise AssistanceConflictError("invalid assistance action")
        canonical = await self._canonical_task(subject, task)
        session_id = str(canonical["engine_ref"])
        khash = _key_hash(key)
        rhash = _request_hash(
            subject=subject,
            task_id=str(canonical["task_id"]),
            question_index=question_index,
            revision=revision,
            action=action,
        )
        current = await self.quiz_store.inspect(session_id)
        if current is None or current.expired:
            raise AssistanceStaleError("Quiz session is unavailable")
        replay = self._replay_result(current, key_hash=khash, request_hash=rhash)
        if replay is not None:
            await self._persist_exposure(current, question_index)
            return replay

        claim = await self.quiz_store.claim(session_id, "learning_evidence")
        if not claim.claimed or claim.record is None or not claim.token:
            raise AssistanceConflictError(claim.reason or "Quiz session is busy")
        try:
            replay = self._replay_result(claim.record, key_hash=khash, request_hash=rhash)
            if replay is not None:
                await self._persist_exposure(claim.record, question_index)
                return replay
            aggregate = claim.record.aggregate.model_copy(deep=True)
            sidecar = aggregate.learning_evidence
            session = aggregate.session
            if (
                sidecar is None
                or sidecar.subject != subject
                or sidecar.task_id != canonical["task_id"]
                or sidecar.document_id != canonical["document_id"]
            ):
                raise AssistanceConflictError("Quiz evidence binding is unavailable")
            pending_receipt = sidecar.assistance_receipts.get(khash)
            resume_requested = bool(
                pending_receipt is not None
                and pending_receipt.request_hash == rhash
                and pending_receipt.action == "hint"
                and pending_receipt.status == "requested"
            )
            if claim.record.revision != revision and not resume_requested:
                raise AssistanceStaleError("Quiz revision changed")
            current_index = len(session.user_answers)
            if (
                session.status != "active"
                or question_index != current_index
                or question_index < 0
                or question_index >= len(session.questions)
            ):
                raise AssistanceStaleError("assistance does not target the current question")
            question_state = sidecar.questions[question_index]
            question_state.exposure_status = "seen"

            if action == "hint":
                if not resume_requested:
                    current_level = _effective_hint_level(
                        question_state.hint_status,
                        question_state.hint_level,
                    )
                    hint_level = min(current_level + 1, _MAX_HINT_LEVEL)
                    if question_state.hint_status != "shown":
                        question_state.hint_status = "requested"
                    question_state.hint_level = hint_level
                    sidecar.assistance_receipts[khash] = AssistanceReceipt(
                        request_hash=rhash,
                        question_index=question_index,
                        action=action,
                        status="requested",
                        hint_level=hint_level,
                    )
                    checkpoint = await self.quiz_store.checkpoint(
                        session_id, claim.token, aggregate
                    )
                    if checkpoint is None:
                        raise AssistanceConflictError("Quiz assistance claim was lost")
                    aggregate = checkpoint.aggregate.model_copy(deep=True)
                receipt = aggregate.learning_evidence.assistance_receipts[khash]
                hint_level = _effective_hint_level(receipt.status, receipt.hint_level)
                question_state = aggregate.learning_evidence.questions[question_index]
                question_state.hint_level = max(question_state.hint_level, hint_level)
                question_state.hint_status = "shown"
                receipt.status = "shown"
                committed = await self.quiz_store.complete(
                    session_id, claim.token, aggregate
                )
                if committed is None:
                    raise AssistanceConflictError("Quiz assistance claim was lost")
                await self._persist_exposure(committed, question_index)
                return {
                    "revision": committed.revision,
                    "question_index": question_index,
                    "exposure_status": "seen",
                    "hint_status": "shown",
                    "hint_level": hint_level,
                    "max_hint_level": _MAX_HINT_LEVEL,
                    "hint": _rule_hint(committed, question_index, hint_level),
                }

            if action == "show" and question_state.hint_status == "unknown":
                invalidated = any(
                    receipt.question_index == question_index
                    and receipt.action in {"hint", "leave"}
                    for receipt in sidecar.assistance_receipts.values()
                )
                if not invalidated:
                    question_state.hint_status = "none_recorded"
            elif action == "leave" and question_state.hint_status != "shown":
                question_state.hint_status = "unknown"
            sidecar.assistance_receipts[khash] = AssistanceReceipt(
                request_hash=rhash,
                question_index=question_index,
                action=action,
                status="accepted",
                hint_level=_effective_hint_level(
                    question_state.hint_status,
                    question_state.hint_level,
                ),
            )
            committed = await self.quiz_store.complete(session_id, claim.token, aggregate)
            if committed is None:
                raise AssistanceConflictError("Quiz assistance claim was lost")
            await self._persist_exposure(committed, question_index)
            final_state = committed.aggregate.learning_evidence.questions[question_index]
            hint_level = _effective_hint_level(
                final_state.hint_status,
                final_state.hint_level,
            )
            result = {
                "revision": committed.revision,
                "question_index": question_index,
                "exposure_status": final_state.exposure_status,
                "hint_status": final_state.hint_status,
                "hint_level": hint_level,
                "max_hint_level": _MAX_HINT_LEVEL,
            }
            if action == "show" and hint_level > 0:
                result["hint"] = _rule_hint(committed, question_index, hint_level)
            return result
        finally:
            await self.quiz_store.release(session_id, claim.token)

    async def persist_answer_evidence(
        self,
        record: StoredQuizSession,
        question_index: int,
    ) -> None:
        aggregate = record.aggregate
        session = aggregate.session
        if (
            question_index < 0
            or question_index >= len(session.questions)
            or question_index >= len(session.user_answers)
        ):
            return
        question = session.questions[question_index]
        if question.type not in {"choice", "true_false"}:
            return
        from services.session import answers_match

        correct = answers_match(question, session.user_answers[question_index])

        sidecar = aggregate.learning_evidence
        if sidecar is None:
            task_id = goal_id = None
            scope_version = None
            exposure_status = "unknown"
            hint_status = "unknown"
            fingerprint = compute_learning_question_fingerprint(
                session.document_id, question
            )
            accepted_at = record.updated_at
        else:
            state = sidecar.questions[question_index]
            task_id = sidecar.task_id
            goal_id = sidecar.goal_id
            scope_version = sidecar.scope_version
            exposure_status = state.exposure_status
            hint_status = state.hint_status
            fingerprint = state.question_fingerprint
            accepted_at = state.accepted_at or record.updated_at

        if exposure_status == "seen":
            await self.evidence_store.record_exposure(
                subject=session.user_id,
                task_id=task_id,
                session_id=session.session_id,
                document_id=session.document_id,
                question_index=question_index,
                question_fingerprint=fingerprint,
                seen_at=record.updated_at,
            )
            novelty_status = (
                "previously_seen"
                if await self.evidence_store.was_seen_in_other_session(
                    subject=session.user_id,
                    session_id=session.session_id,
                    document_id=session.document_id,
                    question_fingerprint=fingerprint,
                )
                else "unseen_before"
            )
        else:
            novelty_status = "unknown"

        concept_target = None
        attribution_status = "unknown"
        provenance = aggregate.question_provenance
        if provenance is not None:
            entry = next(
                (item for item in provenance.entries
                 if item.question_index == question_index and item.target_point),
                None,
            )
            if entry is not None:
                label = str(entry.target_point)
                concept_target = {
                    "concept_id": make_concept_id(session.user_id, session.document_id, label),
                    "label": label,
                    "document_version": (
                        sidecar.document_version if sidecar is not None else None
                    ),
                }
                attribution_status = "verified"

        identity = json.dumps(
            [session.user_id, session.session_id, question_index],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        evidence_id = "qe_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]
        await self.evidence_store.append(
            {
                "evidence_id": evidence_id,
                "subject": session.user_id,
                "task_id": task_id,
                "session_id": session.session_id,
                "document_id": session.document_id,
                "question_index": question_index,
                "question_fingerprint": fingerprint,
                "concept_target": concept_target,
                "goal_id": goal_id,
                "scope_version": scope_version,
                "business_date": datetime.fromtimestamp(accepted_at)
                .astimezone().date().isoformat(),
                "accepted_at": accepted_at,
                "correct": correct,
                "exposure_status": exposure_status,
                "hint_status": hint_status,
                "attribution_status": attribution_status,
                "novelty_status": novelty_status,
                "source_kind": "quiz",
                "trace_version": 1,
            }
        )
        if self.suggestion_refresher is not None:
            try:
                await self.suggestion_refresher(session.user_id, session.document_id)
            except Exception as exc:
                logger.error(
                    "learning suggestion refresh failed after durable evidence: %s",
                    type(exc).__name__,
                )


async def _refresh_learning_suggestions(subject: str, document_id: str) -> None:
    from services.learning_knowledge import refresh_learning_suggestions

    await refresh_learning_suggestions(subject, document_id)


learning_evidence_store = LearningEvidenceStore.from_environment()
learning_evidence = LearningEvidenceService(
    quiz_store=quiz_sessions,
    evidence_store=learning_evidence_store,
    suggestion_refresher=_refresh_learning_suggestions,
)


async def record_assistance(**kwargs) -> dict[str, Any]:
    try:
        return await learning_evidence.record_assistance(**kwargs)
    except AssistanceError:
        raise
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        raise AssistanceUnavailableError("learning evidence storage unavailable") from exc


async def persist_answer_evidence(
    record: StoredQuizSession,
    question_index: int,
) -> None:
    await learning_evidence.persist_answer_evidence(record, question_index)


async def list_learning_evidence(
    subject: str,
    *,
    document_id: str,
    goal_id: str | None = None,
    scope_version: int | None = None,
    limit: int | None = 1000,
) -> list[dict[str, Any]]:
    return await learning_evidence_store.list_learning_evidence(
        subject,
        document_id=document_id,
        goal_id=goal_id,
        scope_version=scope_version,
        limit=limit,
    )
