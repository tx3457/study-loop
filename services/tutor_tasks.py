"""Durable, owner-scoped index for formal tasks launched from Tutor.

The index stores only a bounded launch request and a safe card projection.  The
Quiz, Adaptive, and Autonomous stores remain authoritative for real progress.
Reads from this module never inspect those stores or trigger business effects.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import secrets
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable


_TASKS_TABLE = "studyloop_tutor_tasks"
_STARTS_TABLE = "studyloop_tutor_task_starts"
_POSTGRES_SCHEMA_LOCK_ID = 0x5354554459544153  # ASCII "STUDYTAS"
_KINDS = frozenset({"quiz", "adaptive", "autonomous"})
_STATES = frozenset({
    "starting",
    "active",
    "awaiting_user",
    "completed",
    "uncertain",
    "expired",
    "failed",
    "cancelled",
    "unavailable",
})
_TERMINAL_STATES = frozenset({"completed", "expired", "failed", "cancelled"})
_ACTIVE_STATES = _STATES - _TERMINAL_STATES
_PROGRESS_FIELDS = frozenset({
    "answered", "total", "turn", "score", "summary", "question", "citations"
})
_PUBLIC_FIELDS = (
    "task_id",
    "thread_id",
    "kind",
    "document_id",
    "knowledge_base_id",
    "context_memory_allowed",
    "learning_write_policy",
    "goal_id",
    "scope_version",
    "state",
    "revision",
    "engine_ref",
    "engine_revision",
    "engine_expires_at",
    "updated_at",
    "progress",
)


class TutorTaskConflictError(RuntimeError):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


class TutorTaskLeaseLostError(TutorTaskConflictError):
    def __init__(self):
        super().__init__("lease_lost")


class TutorTaskStorageError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class TutorTaskLease:
    subject: str
    task_id: str
    owner_token: str
    revision: int
    expires_at: float


@dataclass(frozen=True, slots=True)
class TutorTaskStartDecision:
    task: dict[str, Any]
    lease: TutorTaskLease | None
    replayed: bool
    reason: str | None = None


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class TutorTaskStore:
    """SQLite/PostgreSQL tutor-task index with revision and lease fencing."""

    def __init__(
        self,
        *,
        database_url: str | None = None,
        sqlite_path: str | None = None,
        lease_seconds: float = 30,
        reconcile_seconds: float = 24 * 60 * 60,
        postgres_connect_timeout_seconds: int = 5,
        postgres_lock_timeout_ms: int = 5_000,
        postgres_statement_timeout_ms: int = 15_000,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if database_url and sqlite_path:
            raise ValueError("database_url and sqlite_path are mutually exclusive")
        if not math.isfinite(lease_seconds) or lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        if not math.isfinite(reconcile_seconds) or reconcile_seconds <= 0:
            raise ValueError("reconcile_seconds must be positive")
        self._database_url = database_url
        self._sqlite_path = (
            sqlite_path
            or os.getenv("TUTOR_TASK_DB_PATH")
            or os.getenv("IDEMPOTENCY_DB_PATH", "./.idempotency.sqlite3")
        )
        self._lease_seconds = float(lease_seconds)
        self._reconcile_seconds = float(reconcile_seconds)
        self._postgres_connect_timeout_seconds = postgres_connect_timeout_seconds
        self._postgres_lock_timeout_ms = postgres_lock_timeout_ms
        self._postgres_statement_timeout_ms = postgres_statement_timeout_ms
        self._clock = clock
        self._schema_ready = False
        self._schema_lock = threading.Lock()

    @property
    def sqlite_path(self) -> str:
        return self._sqlite_path

    @classmethod
    def from_environment(cls) -> "TutorTaskStore":
        return cls(
            database_url=os.getenv("DATABASE_URL") or None,
            lease_seconds=float(os.getenv("TUTOR_TASK_LEASE_SECONDS", "30")),
            reconcile_seconds=float(os.getenv("TUTOR_TASK_RECONCILE_SECONDS", "86400")),
            postgres_connect_timeout_seconds=int(
                os.getenv("TUTOR_TASK_PG_CONNECT_TIMEOUT_SECONDS", "5")
            ),
            postgres_lock_timeout_ms=int(os.getenv("TUTOR_TASK_PG_LOCK_TIMEOUT_MS", "5000")),
            postgres_statement_timeout_ms=int(
                os.getenv("TUTOR_TASK_PG_STATEMENT_TIMEOUT_MS", "15000")
            ),
        )

    async def prepare_start(
        self,
        subject: str,
        operation: str,
        request_key: str,
        start_request: dict[str, Any],
        *,
        request_identity: dict[str, Any] | None = None,
    ) -> TutorTaskStartDecision:
        self._validate_identity(subject, operation, request_key)
        identity = request_identity if request_identity is not None else start_request
        self._validate_start_request(identity)
        request_json = _canonical_json(start_request)
        identity_json = _canonical_json(identity)
        return await self._run_thread(
            self._prepare_start_sync,
            subject,
            operation,
            _digest(request_key),
            _digest(identity_json),
            request_json,
        )

    async def replay_start(
        self,
        subject: str,
        operation: str,
        request_key: str,
        request_identity: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Return a frozen launch receipt without re-reading mutable permissions."""
        self._validate_identity(subject, operation, request_key)
        self._validate_start_request(request_identity)
        identity_json = _canonical_json(request_identity)
        return await self._run_thread(
            self._replay_start_sync,
            subject,
            operation,
            _digest(request_key),
            _digest(identity_json),
        )

    async def bind_engine(
        self,
        lease: TutorTaskLease | None,
        *,
        engine_ref: str,
        engine_revision: int | None,
        engine_expires_at: float | None,
        state: str,
        progress: dict[str, Any],
    ) -> dict[str, Any]:
        lease = self._require_lease(lease)
        projection = self._validate_projection({
            "engine_ref": engine_ref,
            "engine_revision": engine_revision,
            "engine_expires_at": engine_expires_at,
            "state": state,
            "progress": progress,
        })
        return await self._run_thread(self._apply_projection_sync, lease, projection)

    async def mark_start_uncertain(self, lease: TutorTaskLease | None) -> dict[str, Any]:
        lease = self._require_lease(lease)
        return await self._run_thread(self._mark_start_uncertain_sync, lease)

    async def claim_reconcile(
        self,
        subject: str,
        task_id: str,
    ) -> TutorTaskLease:
        self._validate_subject_task(subject, task_id)
        return await self._run_thread(self._claim_reconcile_sync, subject, task_id)

    async def apply_reconcile(
        self,
        lease: TutorTaskLease | None,
        projection: dict[str, Any],
    ) -> dict[str, Any]:
        lease = self._require_lease(lease)
        return await self._run_thread(
            self._apply_projection_sync,
            lease,
            self._validate_projection(projection),
        )

    async def get_task(self, subject: str, task_id: str) -> dict[str, Any] | None:
        self._validate_subject_task(subject, task_id)
        return await self._run_thread(self._get_task_sync, subject, task_id)

    async def get_start_context(self, subject: str, task_id: str) -> dict[str, Any] | None:
        self._validate_subject_task(subject, task_id)
        return await self._run_thread(self._get_start_context_sync, subject, task_id)

    async def find_engine(
        self,
        subject: str,
        kind: str,
        engine_ref: str,
    ) -> dict[str, Any] | None:
        if kind not in _KINDS or not engine_ref:
            return None
        return await self._run_thread(self._find_engine_sync, subject, kind, engine_ref)

    async def get_thread_scope(
        self,
        subject: str,
        thread_id: str,
    ) -> dict[str, str | None] | None:
        if not subject or not thread_id:
            raise ValueError("subject and thread_id are required")
        return await self._run_thread(self._get_thread_scope_sync, subject, thread_id)

    async def list_tasks(
        self,
        subject: str,
        *,
        thread_id: str | None = None,
        active: bool | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        if not subject:
            raise ValueError("subject is required")
        if limit < 1 or limit > 100 or offset < 0:
            raise ValueError("invalid pagination")
        return await self._run_thread(
            self._list_tasks_sync, subject, thread_id, active, limit, offset
        )

    async def list_task_threads(
        self,
        subject: str,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List restorable task-only Tutor threads without exposing task content."""
        if not subject:
            raise ValueError("subject is required")
        if limit < 1 or limit > 100 or offset < 0:
            raise ValueError("invalid pagination")
        return await self._run_thread(
            self._list_task_threads_sync, subject, limit, offset
        )

    async def hide_task(self, subject: str, task_id: str) -> dict[str, Any]:
        self._validate_subject_task(subject, task_id)
        return await self._run_thread(self._hide_task_sync, subject, task_id)

    async def invalidate_task(
        self,
        subject: str,
        task_id: str,
        *,
        state: str = "unavailable",
    ) -> dict[str, Any]:
        if state not in {"unavailable", "failed", "cancelled", "expired"}:
            raise ValueError("invalid invalidation state")
        self._validate_subject_task(subject, task_id)
        return await self._run_thread(self._invalidate_task_sync, subject, task_id, state)

    async def advance_engine_ref(
        self,
        subject: str,
        task_id: str,
        *,
        expected_engine_ref: str,
        expected_engine_revision: int | None,
        engine_ref: str,
        engine_revision: int | None,
        engine_expires_at: float | None,
        state: str,
        progress: dict[str, Any],
    ) -> dict[str, Any]:
        self._validate_subject_task(subject, task_id)
        projection = self._validate_projection({
            "engine_ref": engine_ref,
            "engine_revision": engine_revision,
            "engine_expires_at": engine_expires_at,
            "state": state,
            "progress": progress,
        })
        return await self._run_thread(
            self._advance_engine_ref_sync,
            subject,
            task_id,
            expected_engine_ref,
            expected_engine_revision,
            projection,
        )

    async def _run_thread(self, function, *args):
        return await asyncio.to_thread(function, *args)

    @property
    def _postgres(self) -> bool:
        return bool(self._database_url)

    @property
    def _placeholder(self) -> str:
        return "%s" if self._postgres else "?"

    def _connect(self):
        if self._postgres:
            import psycopg

            connection = psycopg.connect(
                self._database_url,
                connect_timeout=self._postgres_connect_timeout_seconds,
            )
            connection.execute(f"SET lock_timeout = '{self._postgres_lock_timeout_ms}ms'")
            connection.execute(
                f"SET statement_timeout = '{self._postgres_statement_timeout_ms}ms'"
            )
            return connection
        connection = sqlite3.connect(self._sqlite_path, timeout=5)
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection

    @contextmanager
    def _transaction(self, *, write: bool = False):
        connection = self._connect()
        try:
            if not self._postgres and write:
                connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except Exception:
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
                if self._postgres:
                    connection.execute(
                        "SELECT pg_advisory_xact_lock(%s)", (_POSTGRES_SCHEMA_LOCK_ID,)
                    )
                connection.execute(f"""
                    CREATE TABLE IF NOT EXISTS {_TASKS_TABLE} (
                        subject TEXT NOT NULL,
                        task_id TEXT NOT NULL,
                        thread_id TEXT NOT NULL,
                        kind TEXT NOT NULL,
                        document_id TEXT,
                        knowledge_base_id TEXT,
                        context_memory_allowed INTEGER NOT NULL,
                        learning_write_policy TEXT NOT NULL,
                        goal_id TEXT,
                        scope_version INTEGER,
                        state TEXT NOT NULL,
                        revision INTEGER NOT NULL,
                        engine_ref TEXT,
                        engine_revision INTEGER,
                        engine_expires_at DOUBLE PRECISION,
                        progress_json TEXT NOT NULL,
                        primary_start_key_digest TEXT NOT NULL,
                        owner_token TEXT,
                        lease_until DOUBLE PRECISION,
                        reconcile_until DOUBLE PRECISION NOT NULL,
                        hidden INTEGER NOT NULL DEFAULT 0,
                        focus_slot INTEGER,
                        created_at DOUBLE PRECISION NOT NULL,
                        updated_at DOUBLE PRECISION NOT NULL,
                        PRIMARY KEY (subject, task_id)
                    )
                """)
                connection.execute(f"""
                    CREATE TABLE IF NOT EXISTS {_STARTS_TABLE} (
                        subject TEXT NOT NULL,
                        operation TEXT NOT NULL,
                        key_digest TEXT NOT NULL,
                        request_digest TEXT NOT NULL,
                        task_id TEXT NOT NULL,
                        start_request_json TEXT,
                        engine_start_key TEXT,
                        created_at DOUBLE PRECISION NOT NULL,
                        PRIMARY KEY (subject, operation, key_digest)
                    )
                """)
                connection.execute(
                    f"CREATE UNIQUE INDEX IF NOT EXISTS {_TASKS_TABLE}_focus "
                    f"ON {_TASKS_TABLE} (subject, thread_id, focus_slot)"
                )
                connection.execute(
                    f"CREATE UNIQUE INDEX IF NOT EXISTS {_TASKS_TABLE}_engine "
                    f"ON {_TASKS_TABLE} (subject, kind, engine_ref)"
                )
                connection.execute(
                    f"CREATE INDEX IF NOT EXISTS {_TASKS_TABLE}_list "
                    f"ON {_TASKS_TABLE} (subject, hidden, updated_at DESC)"
                )
            self._schema_ready = True

    def _prepare_start_sync(
        self,
        subject: str,
        operation: str,
        key_digest: str,
        request_digest: str,
        request_json: str,
    ) -> TutorTaskStartDecision:
        self._ensure_schema()
        request = json.loads(request_json)
        self._validate_start_request(request)
        p = self._placeholder
        now = float(self._clock())
        with self._transaction(write=True) as connection:
            start = connection.execute(
                f"SELECT request_digest, task_id FROM {_STARTS_TABLE} "
                f"WHERE subject = {p} AND operation = {p} AND key_digest = {p}"
                + (" FOR UPDATE" if self._postgres else ""),
                (subject, operation, key_digest),
            ).fetchone()
            if start is not None:
                if start[0] != request_digest:
                    raise TutorTaskConflictError("payload_mismatch")
                row = self._select_task(connection, subject, start[1])
                if row is None:
                    raise TutorTaskStorageError("task start points to a missing task")
                return TutorTaskStartDecision(self._public(row), None, True, "replay")

            focused = connection.execute(
                f"SELECT {self._task_columns()} FROM {_TASKS_TABLE} "
                f"WHERE subject = {p} AND thread_id = {p} AND focus_slot = 1"
                + (" FOR UPDATE" if self._postgres else ""),
                (subject, request["thread_id"]),
            ).fetchone()
            if focused is not None:
                self._insert_start(
                    connection,
                    subject,
                    operation,
                    key_digest,
                    request_digest,
                    focused[1],
                    None,
                    None,
                    now,
                )
                return TutorTaskStartDecision(
                    self._public(focused), None, True, "focused_task_exists"
                )

            task_id = f"tt_{uuid.uuid4().hex}"
            owner_token = secrets.token_urlsafe(32)
            engine_start_key = "engine_" + secrets.token_urlsafe(32)
            lease_until = now + self._lease_seconds
            values = (
                subject, task_id, request["thread_id"], request["kind"],
                request.get("document_id"), request.get("knowledge_base_id"),
                int(request["context_memory_allowed"]), request["learning_write_policy"],
                request.get("goal_id"), request.get("scope_version"), "starting", 1,
                None, None, None, "{}", key_digest, owner_token, lease_until,
                now + self._reconcile_seconds, 0, 1, now, now,
            )
            placeholders = ", ".join([p] * len(values))
            insert = (
                f"INSERT INTO {_TASKS_TABLE} "
                "(subject, task_id, thread_id, kind, document_id, knowledge_base_id, "
                "context_memory_allowed, learning_write_policy, goal_id, scope_version, "
                "state, revision, engine_ref, engine_revision, engine_expires_at, progress_json, "
                "primary_start_key_digest, owner_token, lease_until, reconcile_until, hidden, "
                "focus_slot, created_at, updated_at) "
                f"VALUES ({placeholders})"
            )
            if self._postgres:
                insert += " ON CONFLICT DO NOTHING"
            else:
                insert = insert.replace("INSERT INTO", "INSERT OR IGNORE INTO", 1)
            cursor = connection.execute(insert, values)
            if cursor.rowcount != 1:
                focused = connection.execute(
                    f"SELECT {self._task_columns()} FROM {_TASKS_TABLE} "
                    f"WHERE subject = {p} AND thread_id = {p} AND focus_slot = 1",
                    (subject, request["thread_id"]),
                ).fetchone()
                if focused is None:
                    raise TutorTaskConflictError("in_progress")
                task_id = focused[1]
                self._insert_start(
                    connection,
                    subject,
                    operation,
                    key_digest,
                    request_digest,
                    task_id,
                    None,
                    None,
                    now,
                )
                return TutorTaskStartDecision(
                    self._public(focused), None, True, "focused_task_exists"
                )
            self._insert_start(
                connection, subject, operation, key_digest, request_digest,
                task_id, request_json, engine_start_key, now,
            )
            row = self._select_task(connection, subject, task_id)
            return TutorTaskStartDecision(
                self._public(row),
                TutorTaskLease(subject, task_id, owner_token, 1, lease_until),
                False,
            )

    def _insert_start(self, connection, subject, operation, key_digest, request_digest,
                      task_id, request_json, engine_start_key, now) -> None:
        p = self._placeholder
        statement = (
            f"INSERT INTO {_STARTS_TABLE} "
            "(subject, operation, key_digest, request_digest, task_id, start_request_json, "
            f"engine_start_key, created_at) VALUES ({', '.join([p] * 8)})"
        )
        if self._postgres:
            statement += " ON CONFLICT DO NOTHING"
        else:
            statement = statement.replace("INSERT INTO", "INSERT OR IGNORE INTO", 1)
        cursor = connection.execute(
            statement,
            (subject, operation, key_digest, request_digest, task_id,
             request_json, engine_start_key, now),
        )
        if cursor.rowcount == 1:
            return
        existing = connection.execute(
            f"SELECT request_digest, task_id FROM {_STARTS_TABLE} "
            f"WHERE subject = {p} AND operation = {p} AND key_digest = {p}",
            (subject, operation, key_digest),
        ).fetchone()
        if existing is None:
            raise TutorTaskConflictError("in_progress")
        if existing[0] != request_digest:
            raise TutorTaskConflictError("payload_mismatch")
        if existing[1] != task_id:
            raise TutorTaskConflictError("in_progress")

    def _replay_start_sync(
        self,
        subject: str,
        operation: str,
        key_digest: str,
        request_digest: str,
    ) -> dict[str, Any] | None:
        self._ensure_schema()
        p = self._placeholder
        with self._transaction() as connection:
            start = connection.execute(
                f"SELECT request_digest, task_id FROM {_STARTS_TABLE} "
                f"WHERE subject = {p} AND operation = {p} AND key_digest = {p}",
                (subject, operation, key_digest),
            ).fetchone()
            if start is None:
                return None
            if start[0] != request_digest:
                raise TutorTaskConflictError("payload_mismatch")
            row = self._select_task(connection, subject, start[1])
        if row is None:
            raise TutorTaskStorageError("task start points to a missing task")
        return self._public(row)

    def _mark_start_uncertain_sync(self, lease: TutorTaskLease) -> dict[str, Any]:
        self._ensure_schema()
        p = self._placeholder
        now = float(self._clock())
        with self._transaction(write=True) as connection:
            cursor = connection.execute(
                f"UPDATE {_TASKS_TABLE} SET state = 'uncertain', revision = revision + 1, "
                f"owner_token = NULL, lease_until = NULL, updated_at = {p} "
                f"WHERE subject = {p} AND task_id = {p} AND revision = {p} "
                f"AND owner_token = {p} AND lease_until > {p}",
                (now, lease.subject, lease.task_id, lease.revision, lease.owner_token, now),
            )
            if cursor.rowcount != 1:
                raise TutorTaskLeaseLostError()
            return self._public(self._select_task(connection, lease.subject, lease.task_id))

    def _claim_reconcile_sync(self, subject: str, task_id: str) -> TutorTaskLease:
        self._ensure_schema()
        p = self._placeholder
        now = float(self._clock())
        token = secrets.token_urlsafe(32)
        expired = False
        lease = None
        with self._transaction(write=True) as connection:
            row = self._select_task(connection, subject, task_id, for_update=True)
            if row is None:
                raise TutorTaskConflictError("missing")
            if row[19] <= now:
                connection.execute(
                    f"UPDATE {_STARTS_TABLE} SET start_request_json = NULL, "
                    f"engine_start_key = NULL WHERE subject = {p} AND key_digest = {p}",
                    (subject, row[16]),
                )
                expired = True
            elif row[17] and row[18] is not None and row[18] > now:
                raise TutorTaskConflictError("in_progress")
            else:
                expires_at = now + self._lease_seconds
                cursor = connection.execute(
                    f"UPDATE {_TASKS_TABLE} SET owner_token = {p}, lease_until = {p} "
                    f"WHERE subject = {p} AND task_id = {p} AND revision = {p} "
                    f"AND (owner_token IS NULL OR lease_until IS NULL OR lease_until <= {p})",
                    (token, expires_at, subject, task_id, row[11], now),
                )
                if cursor.rowcount != 1:
                    raise TutorTaskConflictError("in_progress")
                lease = TutorTaskLease(subject, task_id, token, row[11], expires_at)
        if expired:
            raise TutorTaskConflictError("reconcile_window_expired")
        if lease is None:
            raise TutorTaskStorageError("reconcile claim did not produce a lease")
        return lease

    def _apply_projection_sync(
        self,
        lease: TutorTaskLease,
        projection: dict[str, Any],
    ) -> dict[str, Any]:
        self._ensure_schema()
        p = self._placeholder
        now = float(self._clock())
        with self._transaction(write=True) as connection:
            row = self._select_task(connection, lease.subject, lease.task_id, for_update=True)
            if not self._lease_matches(row, lease, now):
                raise TutorTaskLeaseLostError()
            if row[10] in _TERMINAL_STATES and projection["state"] != row[10]:
                raise TutorTaskConflictError("terminal_state")
            if (
                row[12] == projection["engine_ref"]
                and row[13] is not None
                and projection["engine_revision"] is not None
                and projection["engine_revision"] < row[13]
            ):
                raise TutorTaskConflictError("stale_engine")
            progress_json = _canonical_json(projection["progress"])
            unchanged = (
                row[10] == projection["state"]
                and row[12] == projection["engine_ref"]
                and row[13] == projection["engine_revision"]
                and row[14] == projection["engine_expires_at"]
                and row[15] == progress_json
            )
            if unchanged:
                connection.execute(
                    f"UPDATE {_TASKS_TABLE} SET owner_token = NULL, lease_until = NULL "
                    f"WHERE subject = {p} AND task_id = {p} AND owner_token = {p}",
                    (lease.subject, lease.task_id, lease.owner_token),
                )
            else:
                focus_slot = (
                    None
                    if projection["state"] in _TERMINAL_STATES or bool(row[20])
                    else 1
                )
                cursor = connection.execute(
                    f"UPDATE {_TASKS_TABLE} SET state = {p}, revision = revision + 1, "
                    f"engine_ref = {p}, engine_revision = {p}, engine_expires_at = {p}, "
                    f"progress_json = {p}, owner_token = NULL, lease_until = NULL, "
                    f"focus_slot = {p}, updated_at = {p} WHERE subject = {p} AND task_id = {p} "
                    f"AND revision = {p} AND owner_token = {p} AND lease_until > {p}",
                    (projection["state"], projection["engine_ref"],
                     projection["engine_revision"], projection["engine_expires_at"],
                     progress_json, focus_slot, now, lease.subject, lease.task_id,
                     lease.revision, lease.owner_token, now),
                )
                if cursor.rowcount != 1:
                    raise TutorTaskLeaseLostError()
            if projection["engine_ref"] is not None:
                connection.execute(
                    f"UPDATE {_STARTS_TABLE} SET start_request_json = NULL, "
                    f"engine_start_key = NULL WHERE subject = {p} AND key_digest = {p}",
                    (lease.subject, row[16]),
                )
            return self._public(self._select_task(connection, lease.subject, lease.task_id))

    def _get_task_sync(self, subject: str, task_id: str) -> dict[str, Any] | None:
        self._ensure_schema()
        with self._transaction() as connection:
            row = self._select_task(connection, subject, task_id)
        return self._public(row) if row is not None else None

    def _get_start_context_sync(self, subject: str, task_id: str) -> dict[str, Any] | None:
        self._ensure_schema()
        p = self._placeholder
        with self._transaction() as connection:
            row = connection.execute(
                f"SELECT start.start_request_json, start.engine_start_key "
                f"FROM {_TASKS_TABLE} task JOIN {_STARTS_TABLE} start "
                f"ON start.subject = task.subject AND start.key_digest = task.primary_start_key_digest "
                f"WHERE task.subject = {p} AND task.task_id = {p}",
                (subject, task_id),
            ).fetchone()
        if row is None:
            return None
        return {
            "start_request": json.loads(row[0]) if row[0] is not None else None,
            "engine_start_key": row[1],
        }

    def _find_engine_sync(self, subject, kind, engine_ref):
        self._ensure_schema()
        p = self._placeholder
        with self._transaction() as connection:
            row = connection.execute(
                f"SELECT {self._task_columns()} FROM {_TASKS_TABLE} "
                f"WHERE subject = {p} AND kind = {p} AND engine_ref = {p}",
                (subject, kind, engine_ref),
            ).fetchone()
        return self._public(row) if row is not None else None

    def _get_thread_scope_sync(self, subject, thread_id):
        self._ensure_schema()
        p = self._placeholder
        with self._transaction() as connection:
            row = connection.execute(
                f"SELECT document_id, knowledge_base_id FROM {_TASKS_TABLE} "
                f"WHERE subject = {p} AND thread_id = {p} "
                "ORDER BY created_at DESC, task_id DESC LIMIT 1",
                (subject, thread_id),
            ).fetchone()
        if row is None:
            return None
        return {"document_id": row[0], "knowledge_base_id": row[1]}

    def _list_tasks_sync(self, subject, thread_id, active, limit, offset):
        self._ensure_schema()
        p = self._placeholder
        now = float(self._clock())
        clauses = [f"subject = {p}", "hidden = 0"]
        parameters: list[Any] = [subject]
        if thread_id is not None:
            clauses.append(f"thread_id = {p}")
            parameters.append(thread_id)
        if active is True:
            clauses.append(
                "(state IN ('starting','uncertain','unavailable') OR "
                f"(state IN ('active','awaiting_user') AND "
                f"(engine_expires_at IS NULL OR engine_expires_at > {p})))"
            )
            parameters.append(now)
        elif active is False:
            clauses.append(
                "(state IN ('completed','expired','failed','cancelled') OR "
                f"(state IN ('active','awaiting_user') AND "
                f"engine_expires_at IS NOT NULL AND engine_expires_at <= {p}))"
            )
            parameters.append(now)
        parameters.extend([limit, offset])
        with self._transaction() as connection:
            rows = connection.execute(
                f"SELECT {self._task_columns()} FROM {_TASKS_TABLE} WHERE "
                + " AND ".join(clauses)
                + f" ORDER BY updated_at DESC, task_id DESC LIMIT {p} OFFSET {p}",
                tuple(parameters),
            ).fetchall()
        tasks = [self._public(row) for row in rows]
        for task in tasks:
            if (
                task["state"] in {"active", "awaiting_user"}
                and task["engine_expires_at"] is not None
                and task["engine_expires_at"] <= now
            ):
                task["state"] = "expired"
        return tasks

    def _list_task_threads_sync(self, subject, limit, offset):
        self._ensure_schema()
        p = self._placeholder
        now = float(self._clock())
        with self._transaction() as connection:
            rows = connection.execute(
                f"""
                SELECT thread_id, document_id, knowledge_base_id, kind, state,
                       engine_expires_at, updated_at
                FROM (
                    SELECT thread_id, document_id, knowledge_base_id, kind, state,
                           engine_expires_at, updated_at, task_id,
                           ROW_NUMBER() OVER (
                               PARTITION BY thread_id
                               ORDER BY updated_at DESC, task_id DESC
                           ) AS thread_rank
                    FROM {_TASKS_TABLE}
                    WHERE subject = {p} AND hidden = 0
                ) ranked
                WHERE thread_rank = 1
                ORDER BY updated_at DESC, thread_id DESC
                LIMIT {p} OFFSET {p}
                """,
                (subject, limit, offset),
            ).fetchall()
        summaries = []
        for row in rows:
            state = row[4]
            if (
                state in {"active", "awaiting_user"}
                and row[5] is not None
                and row[5] <= now
            ):
                state = "expired"
            summaries.append({
                "thread_id": row[0],
                "document_id": row[1],
                "knowledge_base_id": row[2],
                "kind": row[3],
                "state": state,
                "updated_at": row[6],
            })
        return summaries

    def _hide_task_sync(self, subject, task_id):
        self._ensure_schema()
        p = self._placeholder
        now = float(self._clock())
        with self._transaction(write=True) as connection:
            cursor = connection.execute(
                f"UPDATE {_TASKS_TABLE} SET hidden = 1, revision = revision + 1, "
                f"focus_slot = NULL, updated_at = {p} "
                f"WHERE subject = {p} AND task_id = {p}",
                (now, subject, task_id),
            )
            if cursor.rowcount != 1:
                raise TutorTaskConflictError("missing")
            return self._public(self._select_task(connection, subject, task_id))

    def _invalidate_task_sync(self, subject, task_id, state):
        self._ensure_schema()
        p = self._placeholder
        now = float(self._clock())
        focus_slot = None if state in _TERMINAL_STATES else 1
        with self._transaction(write=True) as connection:
            row = self._select_task(connection, subject, task_id, for_update=True)
            if row is None:
                raise TutorTaskConflictError("missing")
            cursor = connection.execute(
                f"UPDATE {_TASKS_TABLE} SET state = {p}, revision = revision + 1, "
                f"owner_token = NULL, lease_until = NULL, focus_slot = {p}, updated_at = {p} "
                f"WHERE subject = {p} AND task_id = {p}",
                (state, focus_slot, now, subject, task_id),
            )
            if cursor.rowcount != 1:
                raise TutorTaskConflictError("missing")
            if state in _TERMINAL_STATES:
                connection.execute(
                    f"UPDATE {_STARTS_TABLE} SET start_request_json = NULL, "
                    f"engine_start_key = NULL WHERE subject = {p} AND key_digest = {p}",
                    (subject, row[16]),
                )
            return self._public(self._select_task(connection, subject, task_id))

    def _advance_engine_ref_sync(self, subject, task_id, expected_ref,
                                 expected_revision, projection):
        self._ensure_schema()
        p = self._placeholder
        now = float(self._clock())
        with self._transaction(write=True) as connection:
            row = self._select_task(connection, subject, task_id, for_update=True)
            if row is None:
                raise TutorTaskConflictError("missing")
            if row[12] != expected_ref or row[13] != expected_revision:
                raise TutorTaskConflictError("stale_engine")
            if row[10] in _TERMINAL_STATES:
                raise TutorTaskConflictError("terminal_state")
            focus_slot = (
                None
                if projection["state"] in _TERMINAL_STATES or bool(row[20])
                else 1
            )
            connection.execute(
                f"UPDATE {_TASKS_TABLE} SET engine_ref = {p}, engine_revision = {p}, "
                f"engine_expires_at = {p}, state = {p}, progress_json = {p}, "
                f"focus_slot = {p}, revision = revision + 1, updated_at = {p} "
                f"WHERE subject = {p} AND task_id = {p}",
                (projection["engine_ref"], projection["engine_revision"],
                 projection["engine_expires_at"], projection["state"],
                 _canonical_json(projection["progress"]), focus_slot, now, subject, task_id),
            )
            return self._public(self._select_task(connection, subject, task_id))

    @staticmethod
    def _task_columns() -> str:
        return (
            "subject, task_id, thread_id, kind, document_id, knowledge_base_id, "
            "context_memory_allowed, learning_write_policy, goal_id, scope_version, "
            "state, revision, engine_ref, engine_revision, engine_expires_at, progress_json, "
            "primary_start_key_digest, owner_token, lease_until, reconcile_until, hidden, "
            "focus_slot, created_at, updated_at"
        )

    def _select_task(self, connection, subject, task_id, *, for_update=False):
        p = self._placeholder
        return connection.execute(
            f"SELECT {self._task_columns()} FROM {_TASKS_TABLE} "
            f"WHERE subject = {p} AND task_id = {p}"
            + (" FOR UPDATE" if self._postgres and for_update else ""),
            (subject, task_id),
        ).fetchone()

    @staticmethod
    def _public(row) -> dict[str, Any]:
        values = {
            "task_id": row[1], "thread_id": row[2], "kind": row[3],
            "document_id": row[4], "knowledge_base_id": row[5],
            "context_memory_allowed": bool(row[6]), "learning_write_policy": row[7],
            "goal_id": row[8], "scope_version": row[9], "state": row[10],
            "revision": row[11], "engine_ref": row[12], "engine_revision": row[13],
            "engine_expires_at": row[14], "updated_at": row[23],
            "progress": json.loads(row[15]),
        }
        return {field: values[field] for field in _PUBLIC_FIELDS}

    @staticmethod
    def _validate_identity(subject, operation, request_key) -> None:
        if not isinstance(subject, str) or not subject or len(subject) > 256:
            raise ValueError("invalid subject")
        if not isinstance(operation, str) or not operation or len(operation) > 64:
            raise ValueError("invalid operation")
        if not isinstance(request_key, str) or not 8 <= len(request_key) <= 128:
            raise ValueError("invalid request key")

    @staticmethod
    def _validate_subject_task(subject, task_id) -> None:
        if not isinstance(subject, str) or not subject:
            raise ValueError("subject is required")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("task_id is required")

    @staticmethod
    def _validate_start_request(request: dict[str, Any]) -> None:
        if not isinstance(request, dict):
            raise ValueError("start request must be an object")
        if request.get("kind") not in _KINDS:
            raise ValueError("invalid task kind")
        if not isinstance(request.get("thread_id"), str) or not request["thread_id"]:
            raise ValueError("thread_id is required")
        if request.get("learning_write_policy") not in {"none", "graded_evidence_only"}:
            raise ValueError("invalid learning write policy")
        if not isinstance(request.get("context_memory_allowed"), bool):
            raise ValueError("context_memory_allowed must be boolean")

    @staticmethod
    def _validate_projection(projection: dict[str, Any]) -> dict[str, Any]:
        required = {
            "engine_ref", "engine_revision", "engine_expires_at", "state", "progress"
        }
        if not isinstance(projection, dict) or set(projection) != required:
            raise ValueError("invalid engine projection")
        engine_ref = projection["engine_ref"]
        if engine_ref is not None and (
            not isinstance(engine_ref, str) or not engine_ref or len(engine_ref) > 512
        ):
            raise ValueError("invalid engine reference")
        engine_revision = projection["engine_revision"]
        if engine_revision is not None and (
            isinstance(engine_revision, bool) or not isinstance(engine_revision, int)
            or engine_revision < 0
        ):
            raise ValueError("invalid engine revision")
        expires_at = projection["engine_expires_at"]
        if expires_at is not None and (
            isinstance(expires_at, bool) or not isinstance(expires_at, (int, float))
            or not math.isfinite(expires_at)
        ):
            raise ValueError("invalid engine expiry")
        if projection["state"] not in _STATES:
            raise ValueError("invalid task state")
        progress = projection["progress"]
        if not isinstance(progress, dict) or not set(progress).issubset(_PROGRESS_FIELDS):
            raise ValueError("invalid task progress")
        for field, maximum in (("summary", 4000), ("question", 2000)):
            value = progress.get(field)
            if value is not None and (
                not isinstance(value, str) or len(value) > maximum
            ):
                raise ValueError("invalid task progress")
        citations = progress.get("citations")
        if citations is not None:
            citation_fields = {"title", "chunk_id", "page_number", "snippet"}
            if not isinstance(citations, list) or len(citations) > 5:
                raise ValueError("invalid task progress")
            for citation in citations:
                if not isinstance(citation, dict) or not set(citation).issubset(citation_fields):
                    raise ValueError("invalid task progress")
                for field in ("title", "chunk_id", "snippet"):
                    value = citation.get(field)
                    if value is not None and (
                        not isinstance(value, str)
                        or len(value) > (1000 if field == "snippet" else 512)
                    ):
                        raise ValueError("invalid task progress")
                page_number = citation.get("page_number")
                if page_number is not None and (
                    isinstance(page_number, bool)
                    or not isinstance(page_number, int)
                    or page_number < 0
                ):
                    raise ValueError("invalid task progress")
        encoded = _canonical_json(progress)
        if len(encoded.encode("utf-8")) > 16_384:
            raise ValueError("task progress is too large")
        score = progress.get("score")
        if score is not None and (
            isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 1
        ):
            raise ValueError("invalid progress score")
        return {
            "engine_ref": engine_ref,
            "engine_revision": engine_revision,
            "engine_expires_at": float(expires_at) if expires_at is not None else None,
            "state": projection["state"],
            "progress": progress,
        }

    @staticmethod
    def _require_lease(lease: TutorTaskLease | None) -> TutorTaskLease:
        if not isinstance(lease, TutorTaskLease):
            raise ValueError("task lease is required")
        return lease

    @staticmethod
    def _lease_matches(row, lease: TutorTaskLease, now: float) -> bool:
        return bool(
            row is not None
            and row[11] == lease.revision
            and row[17] == lease.owner_token
            and row[18] is not None
            and row[18] > now
        )


tutor_tasks = TutorTaskStore.from_environment()
