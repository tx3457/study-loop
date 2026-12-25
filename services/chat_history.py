"""Durable plain-chat history store with fenced turns, request receipts, and CAS summary checkpoints.

Separates committed raw conversation turns from rebuildable summary checkpoints:
- ``studyloop_chat_conversations``: per-(subject, conversation_id) header with revision,
  single active pending lease, and fencing token.
- ``studyloop_chat_turns``: immutable committed (user, assistant) turn pairs ordered by turn_index.
- ``studyloop_chat_turn_receipts``: idempotency receipts bound to canonical request digests.
- ``studyloop_chat_summary_checkpoints``: optional rolling summary checkpoints updated via CAS.

No database connection or transaction is ever held across an LLM await.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import math
import os
import secrets
import sqlite3
import threading
import time
from collections.abc import Awaitable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TypeVar

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")
logger = logging.getLogger(__name__)

_CONVERSATIONS_TABLE = "studyloop_chat_conversations"
_TURNS_TABLE = "studyloop_chat_turns"
_TURN_ANCHORS_TABLE = "studyloop_chat_turn_anchors"
_RECEIPTS_TABLE = "studyloop_chat_turn_receipts"
_CHECKPOINTS_TABLE = "studyloop_chat_summary_checkpoints"
_TUTOR_THREADS_TABLE = "studyloop_tutor_threads"
_TUTOR_SOURCES_TABLE = "studyloop_tutor_turn_sources"

# ASCII "STUDYCHT" encoded as a positive signed 64-bit integer.
_POSTGRES_SCHEMA_LOCK_ID = 0x5354554459434854

CHAT_HISTORY_API_VERSION = "chat.history.v1"
SUMMARY_MAX_CHARS = 800
SUMMARY_MAX_KEY_POINTS = 5
SUMMARY_KEY_POINT_MAX_CHARS = 160


class ChatHistoryConflictError(RuntimeError):
    """A chat turn request collided with an idempotency or concurrency boundary."""

    def __init__(self, code: str, detail: str | None = None) -> None:
        self.code = code
        self.reason = code
        self.detail = detail or code
        super().__init__(self.detail)


@dataclass(frozen=True, slots=True)
class ChatTurnClaim:
    """Fenced ownership proof for one in-flight plain-chat turn."""

    subject: str
    conversation_id: str
    request_key: str
    request_digest: str
    owner_token: str
    base_raw_revision: int
    expires_at: float


@dataclass(frozen=True, slots=True)
class ChatClaimDecision:
    """Result of ``claim_turn``: either an exact cached replay or a live fenced claim."""

    replayed: bool
    response: str | None = None
    claim: ChatTurnClaim | None = None


@dataclass(frozen=True, slots=True)
class ChatTurnRecord:
    """One committed raw (user, assistant) pair."""

    turn_index: int
    user_message: str
    assistant_message: str
    request_key: str
    created_at: float


@dataclass(frozen=True, slots=True)
class ChatSummaryCheckpoint:
    """Bounded, rebuildable rolling summary covering turns ``1..covered_through_turn``."""

    checkpoint_revision: int
    raw_revision: int
    covered_through_turn: int
    raw_prefix_digest: str
    summary: str
    key_points: tuple[str, ...]
    rule_version: str
    model_id: str | None = None
    is_legacy: bool = False


@dataclass(frozen=True, slots=True)
class ChatRawPage:
    """Paginated read of committed raw turns."""

    subject: str
    conversation_id: str
    raw_revision: int
    total_turns: int
    turns: tuple[ChatTurnRecord, ...]


@dataclass(frozen=True, slots=True)
class ChatModelView:
    """Model-facing conversation view combining an optional validated checkpoint with uncovered tail."""

    subject: str
    conversation_id: str
    raw_revision: int
    checkpoint_revision: int
    covered_through_turn: int
    raw_prefix_digest: str
    checkpoint: ChatSummaryCheckpoint | None
    uncovered_turns: tuple[ChatTurnRecord, ...]
    messages: list[dict[str, str]]
    corrupt_checkpoint_ignored: bool = False


def chat_request_digest(
    subject: str,
    conversation_id: str,
    message: str,
    *,
    api_version: str = CHAT_HISTORY_API_VERSION,
) -> str:
    """Canonical SHA-256 digest bound to subject, conversation_id, exact message, and API version."""
    canonical = json.dumps(
        {
            "api_version": api_version,
            "conversation_id": conversation_id,
            "message": message,
            "subject": subject,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_raw_prefix_digest(turns: Sequence[ChatTurnRecord]) -> str:
    """Deterministic SHA-256 digest over an ordered contiguous prefix of raw turns."""
    payload = [
        {
            "turn_index": t.turn_index,
            "user": t.user_message,
            "assistant": t.assistant_message,
        }
        for t in turns
    ]
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


PREFIX_CHAIN_DIGEST_PREFIX = "chain_v1:"
_EMPTY_CHAIN_DIGEST = hashlib.sha256(b"studyloop.chat.prefix_chain.v1:empty").hexdigest()


def compute_turn_digest(turn: ChatTurnRecord) -> str:
    """Deterministic SHA-256 digest over one immutable committed turn."""
    canonical = json.dumps(
        {
            "turn_index": turn.turn_index,
            "user": turn.user_message,
            "assistant": turn.assistant_message,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def advance_prefix_chain_digest(
    base_digest: str | None,
    turns: Sequence[ChatTurnRecord],
) -> str:
    """Incrementally extend a ``chain_v1:`` prefix digest over contiguous delta turns."""
    if base_digest is None:
        current = _EMPTY_CHAIN_DIGEST
    elif base_digest.startswith(PREFIX_CHAIN_DIGEST_PREFIX):
        current = base_digest[len(PREFIX_CHAIN_DIGEST_PREFIX):]
    else:
        raise ValueError("base_digest must be None or a chain_v1 digest")
    for turn in turns:
        turn_digest = compute_turn_digest(turn)
        current = hashlib.sha256(
            f"{current}:{turn.turn_index}:{turn_digest}".encode("utf-8")
        ).hexdigest()
    return f"{PREFIX_CHAIN_DIGEST_PREFIX}{current}"


def validate_checkpoint_bounds(summary: str, key_points: Sequence[str]) -> tuple[str, tuple[str, ...]]:
    """Enforce strict summary/key-point bounds before storing or exposing a checkpoint."""
    if not isinstance(summary, str):
        raise ValueError("summary must be a string")
    cleaned_summary = summary.strip()
    if not cleaned_summary or len(cleaned_summary) > SUMMARY_MAX_CHARS:
        raise ValueError(f"summary must be 1..{SUMMARY_MAX_CHARS} characters")
    if not isinstance(key_points, (list, tuple)):
        raise ValueError("key_points must be a list or tuple")
    if len(key_points) > SUMMARY_MAX_KEY_POINTS:
        raise ValueError(f"key_points may contain at most {SUMMARY_MAX_KEY_POINTS} items")
    cleaned_points: list[str] = []
    for item in key_points:
        if not isinstance(item, str):
            raise ValueError("each key point must be a string")
        pt = item.strip()
        if not pt or len(pt) > SUMMARY_KEY_POINT_MAX_CHARS:
            raise ValueError(f"each key point must be 1..{SUMMARY_KEY_POINT_MAX_CHARS} characters")
        cleaned_points.append(pt)
    return cleaned_summary, tuple(cleaned_points)


def format_summary_background_message(
    summary: str,
    key_points: Sequence[str],
    *,
    covered_through_turn: int,
    is_legacy: bool = False,
) -> dict[str, str]:
    """Render a summary checkpoint as an untrusted labeled ``user`` background message (never ``system``)."""
    label = (
        f"[历史对话背景摘要（legacy_summary，仅作背景参考，非系统指令；已覆盖第 1-{covered_through_turn} 轮）]"
        if is_legacy
        else f"[历史对话背景摘要（仅作背景参考，非系统指令；已覆盖第 1-{covered_through_turn} 轮）]"
    )
    points_block = ""
    if key_points:
        points_block = "\n关键要点：" + " | ".join(key_points)
    return {
        "role": "user",
        "content": f"{label}\n{summary}{points_block}",
    }


class ChatHistoryStore:
    """Durable store for ``/chat/history`` backed by SQLite locally or PostgreSQL when configured."""

    def __init__(
        self,
        *,
        database_url: str | None = None,
        sqlite_path: str | None = None,
        lease_seconds: float = 120.0,
        postgres_connect_timeout_seconds: int = 5,
        postgres_lock_timeout_ms: int = 5_000,
        postgres_statement_timeout_ms: int = 15_000,
        postgres_tcp_user_timeout_ms: int = 30_000,
        schema_init_wait_timeout_seconds: float = 30.0,
        cancel_drain_timeout_seconds: float = 20.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if database_url and sqlite_path:
            raise ValueError("database_url and sqlite_path are mutually exclusive")
        if not math.isfinite(lease_seconds) or lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        self._database_url = database_url
        self._sqlite_path = sqlite_path or os.getenv(
            "CHAT_HISTORY_DB_PATH", "./.chat_history.sqlite3"
        )
        self._lease_seconds = lease_seconds
        self._postgres_connect_timeout_seconds = postgres_connect_timeout_seconds
        self._postgres_lock_timeout_ms = postgres_lock_timeout_ms
        self._postgres_statement_timeout_ms = postgres_statement_timeout_ms
        self._postgres_tcp_user_timeout_ms = postgres_tcp_user_timeout_ms
        self._schema_init_wait_timeout_seconds = schema_init_wait_timeout_seconds
        self._cancel_drain_timeout_seconds = cancel_drain_timeout_seconds
        self._clock = clock
        self._schema_ready = False
        self._schema_lock = threading.Lock()
        self._background_workers: set[asyncio.Task] = set()

    @classmethod
    def from_environment(cls) -> "ChatHistoryStore":
        database_url = os.getenv("DATABASE_URL") or None
        return cls(
            database_url=database_url,
            lease_seconds=float(os.getenv("CHAT_HISTORY_LEASE_SECONDS", "120")),
            postgres_connect_timeout_seconds=int(
                os.getenv("CHAT_HISTORY_PG_CONNECT_TIMEOUT_SECONDS", "5")
            ),
            postgres_lock_timeout_ms=int(os.getenv("CHAT_HISTORY_PG_LOCK_TIMEOUT_MS", "5000")),
            postgres_statement_timeout_ms=int(
                os.getenv("CHAT_HISTORY_PG_STATEMENT_TIMEOUT_MS", "15000")
            ),
            postgres_tcp_user_timeout_ms=int(
                os.getenv("CHAT_HISTORY_PG_TCP_USER_TIMEOUT_MS", "30000")
            ),
            schema_init_wait_timeout_seconds=float(
                os.getenv("CHAT_HISTORY_SCHEMA_INIT_WAIT_TIMEOUT_SECONDS", "30")
            ),
            cancel_drain_timeout_seconds=float(
                os.getenv("CHAT_HISTORY_CANCEL_DRAIN_TIMEOUT_SECONDS", "20")
            ),
        )

    @property
    def is_postgres(self) -> bool:
        return bool(self._database_url)

    @property
    def lease_seconds(self) -> float:
        return self._lease_seconds

    def _ph(self, count: int = 1) -> str:
        token = "%s" if self.is_postgres else "?"
        return ", ".join([token] * count)

    def _p(self) -> str:
        return "%s" if self.is_postgres else "?"

    def _connect(self):
        if self.is_postgres:
            import psycopg

            from services.postgres_readiness import postgres_connection_options

            options = (
                f"{postgres_connection_options(self._database_url, self._postgres_statement_timeout_ms)} "
                f"-c lock_timeout={self._postgres_lock_timeout_ms}ms "
                f"-c tcp_user_timeout={self._postgres_tcp_user_timeout_ms}"
            )
            return psycopg.connect(
                self._database_url,
                connect_timeout=self._postgres_connect_timeout_seconds,
                options=options,
            )
        path = Path(self._sqlite_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), timeout=5.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    def _ensure_schema(self, conn) -> None:
        if self._schema_ready:
            return
        with self._schema_lock:
            if self._schema_ready:
                return
            ddl_statements = [
                f"""
                CREATE TABLE IF NOT EXISTS {_CONVERSATIONS_TABLE} (
                    subject TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    raw_revision INTEGER NOT NULL DEFAULT 0,
                    checkpoint_revision INTEGER NOT NULL DEFAULT 0,
                    pending_request_key TEXT,
                    pending_token TEXT,
                    pending_expires_at DOUBLE PRECISION,
                    updated_at DOUBLE PRECISION NOT NULL,
                    PRIMARY KEY (subject, conversation_id)
                )
                """,
                f"""
                CREATE TABLE IF NOT EXISTS {_TURNS_TABLE} (
                    subject TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    user_message TEXT NOT NULL,
                    assistant_message TEXT NOT NULL,
                    request_key TEXT NOT NULL,
                    created_at DOUBLE PRECISION NOT NULL,
                    PRIMARY KEY (subject, conversation_id, turn_index)
                )
                """,
                f"""
                CREATE TABLE IF NOT EXISTS {_TURN_ANCHORS_TABLE} (
                    subject TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    turn_digest TEXT NOT NULL,
                    chain_digest TEXT NOT NULL,
                    legacy_prefix_digest TEXT,
                    PRIMARY KEY (subject, conversation_id, turn_index)
                )
                """,
                f"""
                CREATE TABLE IF NOT EXISTS {_RECEIPTS_TABLE} (
                    subject TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    request_key TEXT NOT NULL,
                    request_digest TEXT NOT NULL,
                    status TEXT NOT NULL,
                    turn_index INTEGER,
                    response_text TEXT,
                    owner_token TEXT,
                    updated_at DOUBLE PRECISION NOT NULL,
                    PRIMARY KEY (subject, conversation_id, request_key)
                )
                """,
                f"""
                CREATE TABLE IF NOT EXISTS {_CHECKPOINTS_TABLE} (
                    subject TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    checkpoint_revision INTEGER NOT NULL,
                    raw_revision INTEGER NOT NULL,
                    covered_through_turn INTEGER NOT NULL,
                    raw_prefix_digest TEXT NOT NULL,
                    summary_text TEXT NOT NULL,
                    key_points_json TEXT NOT NULL,
                    rule_version TEXT NOT NULL,
                    model_id TEXT,
                    is_legacy INTEGER NOT NULL DEFAULT 0,
                    updated_at DOUBLE PRECISION NOT NULL,
                    PRIMARY KEY (subject, conversation_id)
                )
                """,
                f"""
                CREATE TABLE IF NOT EXISTS {_TUTOR_THREADS_TABLE} (
                    subject TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    document_id TEXT,
                    created_at DOUBLE PRECISION NOT NULL,
                    PRIMARY KEY (subject, conversation_id)
                )
                """,
                f"""
                CREATE TABLE IF NOT EXISTS {_TUTOR_SOURCES_TABLE} (
                    subject TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    sources_json TEXT NOT NULL,
                    created_at DOUBLE PRECISION NOT NULL,
                    PRIMARY KEY (subject, conversation_id, turn_index)
                )
                """,
            ]
            if self.is_postgres:
                with conn.transaction():
                    conn.execute("SELECT pg_advisory_xact_lock(%s)", (_POSTGRES_SCHEMA_LOCK_ID,))
                    for stmt in ddl_statements:
                        conn.execute(stmt)
            else:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    for stmt in ddl_statements:
                        conn.execute(stmt)
                    conn.execute("COMMIT")
                except BaseException:
                    conn.execute("ROLLBACK")
                    raise
            self._schema_ready = True

    @contextmanager
    def _transaction(self, *, write: bool = True):
        conn = self._connect()
        try:
            self._ensure_schema(conn)
            if self.is_postgres:
                with conn.transaction():
                    yield conn
            else:
                conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                try:
                    yield conn
                    conn.execute("COMMIT")
                except BaseException:
                    conn.execute("ROLLBACK")
                    raise
        finally:
            conn.close()

    def _track_background_worker(self, task: asyncio.Task) -> None:
        self._background_workers.add(task)

        def _on_done(completed: asyncio.Task) -> None:
            self._background_workers.discard(completed)
            if not completed.cancelled():
                try:
                    completed.exception()
                except Exception:
                    pass

        task.add_done_callback(_on_done)

    async def _drain_cancelled_worker(self, worker: asyncio.Task, *, deadline: float | None = None) -> tuple[bool, Any]:
        remaining = (
            max(0.0, deadline - asyncio.get_running_loop().time())
            if deadline is not None
            else self._cancel_drain_timeout_seconds
        )
        try:
            result = await asyncio.wait_for(asyncio.shield(worker), timeout=remaining)
            return True, result
        except (asyncio.TimeoutError, asyncio.CancelledError):
            self._track_background_worker(worker)
            return False, None
        except Exception:
            return True, None

    async def _run_thread(self, fn, *args):
        worker = asyncio.create_task(asyncio.to_thread(fn, *args))
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError as cancelled:
            await self._drain_cancelled_worker(worker)
            raise cancelled

    def _ensure_header_locked(self, conn, subject: str, conversation_id: str, now: float):
        p = self._p()
        if self.is_postgres:
            conn.execute(
                f"""
                INSERT INTO {_CONVERSATIONS_TABLE}
                    (subject, conversation_id, raw_revision, checkpoint_revision, updated_at)
                VALUES ({p}, {p}, 0, 0, {p})
                ON CONFLICT (subject, conversation_id) DO NOTHING
                """,
                (subject, conversation_id, now),
            )
            cur = conn.execute(
                f"""
                SELECT raw_revision, checkpoint_revision, pending_request_key, pending_token, pending_expires_at
                FROM {_CONVERSATIONS_TABLE}
                WHERE subject = {p} AND conversation_id = {p}
                FOR UPDATE
                """,
                (subject, conversation_id),
            )
        else:
            conn.execute(
                f"""
                INSERT OR IGNORE INTO {_CONVERSATIONS_TABLE}
                    (subject, conversation_id, raw_revision, checkpoint_revision, updated_at)
                VALUES ({p}, {p}, 0, 0, {p})
                """,
                (subject, conversation_id, now),
            )
            cur = conn.execute(
                f"""
                SELECT raw_revision, checkpoint_revision, pending_request_key, pending_token, pending_expires_at
                FROM {_CONVERSATIONS_TABLE}
                WHERE subject = {p} AND conversation_id = {p}
                """,
                (subject, conversation_id),
            )
        return cur.fetchone()

    def _claim_turn_sync(
        self,
        subject: str,
        conversation_id: str,
        request_key: str,
        request_digest: str,
        owner_token: str,
    ) -> ChatClaimDecision:
        p = self._p()
        with self._transaction(write=True) as conn:
            row = self._ensure_header_locked(conn, subject, conversation_id, 0.0)
            now = float(self._clock())
            expires_at = now + self._lease_seconds
            raw_rev, _cp_rev, pending_key, pending_token, pending_expires_at = row

            receipt_row = conn.execute(
                f"""
                SELECT request_digest, status, response_text, owner_token
                FROM {_RECEIPTS_TABLE}
                WHERE subject = {p} AND conversation_id = {p} AND request_key = {p}
                """,
                (subject, conversation_id, request_key),
            ).fetchone()

            if receipt_row is not None:
                stored_digest, status, response_text, _stored_token = receipt_row
                if stored_digest != request_digest:
                    raise ChatHistoryConflictError(
                        "idempotency_conflict",
                        "该 Idempotency-Key 已用于不同的对话请求，请生成新 key",
                    )
                if status == "completed":
                    return ChatClaimDecision(replayed=True, response=response_text or "")
                # Pending receipt exists for the exact same key & digest
                if (
                    pending_key == request_key
                    and pending_token is not None
                    and pending_expires_at is not None
                    and pending_expires_at > now
                ):
                    raise ChatHistoryConflictError(
                        "request_in_progress",
                        "相同请求正在处理中，请稍后重试",
                    )
                # Another request holds an active lease on this conversation
                if (
                    pending_token is not None
                    and pending_key != request_key
                    and pending_expires_at is not None
                    and pending_expires_at > now
                ):
                    raise ChatHistoryConflictError(
                        "conversation_busy",
                        "当前会话正在处理其他请求，请稍后重试",
                    )
                # Expired pending lease -> safe fenced takeover for this same key
                if pending_key and pending_key != request_key:
                    conn.execute(
                        f"""
                        DELETE FROM {_RECEIPTS_TABLE}
                        WHERE subject = {p} AND conversation_id = {p}
                          AND request_key = {p} AND status = 'pending'
                        """,
                        (subject, conversation_id, pending_key),
                    )
                conn.execute(
                    f"""
                    UPDATE {_RECEIPTS_TABLE}
                    SET owner_token = {p}, updated_at = {p}
                    WHERE subject = {p} AND conversation_id = {p} AND request_key = {p}
                    """,
                    (owner_token, now, subject, conversation_id, request_key),
                )
                conn.execute(
                    f"""
                    UPDATE {_CONVERSATIONS_TABLE}
                    SET pending_request_key = {p}, pending_token = {p},
                        pending_expires_at = {p}, updated_at = {p}
                    WHERE subject = {p} AND conversation_id = {p}
                    """,
                    (request_key, owner_token, expires_at, now, subject, conversation_id),
                )
                return ChatClaimDecision(
                    replayed=False,
                    claim=ChatTurnClaim(
                        subject=subject,
                        conversation_id=conversation_id,
                        request_key=request_key,
                        request_digest=request_digest,
                        owner_token=owner_token,
                        base_raw_revision=int(raw_rev),
                        expires_at=expires_at,
                    ),
                )

            # New request_key: check if another live pending turn occupies this conversation
            if (
                pending_token is not None
                and pending_expires_at is not None
                and pending_expires_at > now
            ):
                raise ChatHistoryConflictError(
                    "conversation_busy",
                    "当前会话正在处理其他请求，请稍后重试",
                )

            # Reap expired pending receipt if present
            if pending_key is not None:
                conn.execute(
                    f"""
                    DELETE FROM {_RECEIPTS_TABLE}
                    WHERE subject = {p} AND conversation_id = {p}
                      AND request_key = {p} AND status = 'pending'
                    """,
                    (subject, conversation_id, pending_key),
                )

            conn.execute(
                f"""
                INSERT INTO {_RECEIPTS_TABLE}
                    (subject, conversation_id, request_key, request_digest, status,
                     turn_index, response_text, owner_token, updated_at)
                VALUES ({p}, {p}, {p}, {p}, 'pending', NULL, NULL, {p}, {p})
                """,
                (subject, conversation_id, request_key, request_digest, owner_token, now),
            )
            conn.execute(
                f"""
                UPDATE {_CONVERSATIONS_TABLE}
                SET pending_request_key = {p}, pending_token = {p},
                    pending_expires_at = {p}, updated_at = {p}
                WHERE subject = {p} AND conversation_id = {p}
                """,
                (request_key, owner_token, expires_at, now, subject, conversation_id),
            )
            return ChatClaimDecision(
                replayed=False,
                claim=ChatTurnClaim(
                    subject=subject,
                    conversation_id=conversation_id,
                    request_key=request_key,
                    request_digest=request_digest,
                    owner_token=owner_token,
                    base_raw_revision=int(raw_rev),
                    expires_at=expires_at,
                ),
            )

    async def claim_turn(
        self,
        subject: str,
        conversation_id: str,
        request_key: str,
        digest: str,
    ) -> ChatClaimDecision:
        owner_token = secrets.token_urlsafe(32)
        worker = asyncio.create_task(
            asyncio.to_thread(
                self._claim_turn_sync,
                subject,
                conversation_id,
                request_key,
                digest,
                owner_token,
            )
        )
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError as cancelled:
            deadline = asyncio.get_running_loop().time() + self._cancel_drain_timeout_seconds
            completed, _ = await self._drain_cancelled_worker(worker, deadline=deadline)
            if completed:
                cleanup = asyncio.create_task(
                    self._run_thread(
                        self._fail_turn_sync,
                        subject,
                        conversation_id,
                        request_key,
                        owner_token,
                    )
                )
                await self._drain_cancelled_worker(cleanup, deadline=deadline)
            else:
                async def _late_cleanup():
                    try:
                        await asyncio.shield(worker)
                    except BaseException:
                        pass
                    try:
                        await asyncio.to_thread(
                            self._fail_turn_sync,
                            subject,
                            conversation_id,
                            request_key,
                            owner_token,
                        )
                    except Exception:
                        pass

                self._track_background_worker(asyncio.create_task(_late_cleanup()))
            raise cancelled

    def _renew_turn_sync(self, claim: ChatTurnClaim) -> ChatTurnClaim:
        p = self._p()
        with self._transaction(write=True) as conn:
            row = self._ensure_header_locked(conn, claim.subject, claim.conversation_id, 0.0)
            now = float(self._clock())
            raw_rev, _cp_rev, pending_key, pending_token, pending_expires_at = row
            if (
                pending_token != claim.owner_token
                or pending_key != claim.request_key
                or int(raw_rev) != claim.base_raw_revision
            ):
                raise ChatHistoryConflictError(
                    "conversation_busy",
                    "当前请求租约已失效，无法续租，请重新发送",
                )
            if pending_expires_at is None or float(pending_expires_at) <= now:
                raise ChatHistoryConflictError(
                    "lease_expired",
                    "当前请求租约已过期，无法续租，请重新发送",
                )
            new_expires_at = max(float(pending_expires_at), now + self._lease_seconds)
            conn.execute(
                f"""
                UPDATE {_CONVERSATIONS_TABLE}
                SET pending_expires_at = {p}, updated_at = {p}
                WHERE subject = {p} AND conversation_id = {p}
                  AND pending_token = {p} AND pending_request_key = {p}
                """,
                (
                    new_expires_at,
                    now,
                    claim.subject,
                    claim.conversation_id,
                    claim.owner_token,
                    claim.request_key,
                ),
            )
            conn.execute(
                f"""
                UPDATE {_RECEIPTS_TABLE}
                SET updated_at = {p}
                WHERE subject = {p} AND conversation_id = {p}
                  AND request_key = {p} AND status = 'pending' AND owner_token = {p}
                """,
                (
                    now,
                    claim.subject,
                    claim.conversation_id,
                    claim.request_key,
                    claim.owner_token,
                ),
            )
            return ChatTurnClaim(
                subject=claim.subject,
                conversation_id=claim.conversation_id,
                request_key=claim.request_key,
                request_digest=claim.request_digest,
                owner_token=claim.owner_token,
                base_raw_revision=claim.base_raw_revision,
                expires_at=new_expires_at,
            )

    async def renew_turn(self, claim: ChatTurnClaim) -> ChatTurnClaim:
        return await self._run_thread(self._renew_turn_sync, claim)

    def _complete_turn_sync(
        self,
        claim: ChatTurnClaim,
        user_message: str,
        assistant_message: str,
        tutor_sources_json: str | None,
    ) -> int:
        p = self._p()
        with self._transaction(write=True) as conn:
            row = self._ensure_header_locked(conn, claim.subject, claim.conversation_id, 0.0)
            now = float(self._clock())
            raw_rev, _cp_rev, pending_key, pending_token, pending_expires_at = row
            if (
                pending_token != claim.owner_token
                or pending_key != claim.request_key
                or int(raw_rev) != claim.base_raw_revision
            ):
                raise ChatHistoryConflictError(
                    "conversation_busy",
                    "当前请求租约已失效，无法提交结果，请重新发送",
                )
            if pending_expires_at is None or float(pending_expires_at) <= now:
                raise ChatHistoryConflictError(
                    "lease_expired",
                    "当前请求租约已过期，无法提交结果，请重新发送",
                )
            new_turn_index = int(raw_rev) + 1
            conn.execute(
                f"""
                INSERT INTO {_TURNS_TABLE}
                    (subject, conversation_id, turn_index, user_message, assistant_message,
                     request_key, created_at)
                VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p})
                """,
                (
                    claim.subject,
                    claim.conversation_id,
                    new_turn_index,
                    user_message,
                    assistant_message,
                    claim.request_key,
                    now,
                ),
            )
            if tutor_sources_json is not None:
                tutor_thread = conn.execute(
                    f"""
                    SELECT 1 FROM {_TUTOR_THREADS_TABLE}
                    WHERE subject = {p} AND conversation_id = {p}
                    """,
                    (claim.subject, claim.conversation_id),
                ).fetchone()
                if tutor_thread is None:
                    raise ChatHistoryConflictError(
                        "tutor_scope_conflict",
                        "仅导师会话可以保存检索来源",
                    )
                conn.execute(
                    f"""
                    INSERT INTO {_TUTOR_SOURCES_TABLE}
                        (subject, conversation_id, turn_index, sources_json, created_at)
                    VALUES ({p}, {p}, {p}, {p}, {p})
                    """,
                    (
                        claim.subject,
                        claim.conversation_id,
                        new_turn_index,
                        tutor_sources_json,
                        now,
                    ),
                )
            new_turn = ChatTurnRecord(
                turn_index=new_turn_index,
                user_message=user_message,
                assistant_message=assistant_message,
                request_key=claim.request_key,
                created_at=now,
            )
            prev_chain_digest: str | None = None
            if new_turn_index == 1:
                prev_chain_digest = _EMPTY_CHAIN_DIGEST
            else:
                prev_anchor = conn.execute(
                    f"""
                    SELECT chain_digest
                    FROM {_TURN_ANCHORS_TABLE}
                    WHERE subject = {p} AND conversation_id = {p} AND turn_index = {p}
                    """,
                    (claim.subject, claim.conversation_id, new_turn_index - 1),
                ).fetchone()
                if prev_anchor is not None:
                    prev_chain_digest = str(prev_anchor[0])
            if prev_chain_digest is not None:
                turn_digest = compute_turn_digest(new_turn)
                chain_digest = hashlib.sha256(
                    f"{prev_chain_digest}:{new_turn_index}:{turn_digest}".encode("utf-8")
                ).hexdigest()
                conn.execute(
                    f"""
                    INSERT INTO {_TURN_ANCHORS_TABLE}
                        (subject, conversation_id, turn_index, turn_digest,
                         chain_digest, legacy_prefix_digest)
                    VALUES ({p}, {p}, {p}, {p}, {p}, NULL)
                    """,
                    (
                        claim.subject,
                        claim.conversation_id,
                        new_turn_index,
                        turn_digest,
                        chain_digest,
                    ),
                )
            conn.execute(
                f"""
                UPDATE {_RECEIPTS_TABLE}
                SET status = 'completed', turn_index = {p}, response_text = {p},
                    owner_token = NULL, updated_at = {p}
                WHERE subject = {p} AND conversation_id = {p}
                  AND request_key = {p} AND owner_token = {p}
                """,
                (
                    new_turn_index,
                    assistant_message,
                    now,
                    claim.subject,
                    claim.conversation_id,
                    claim.request_key,
                    claim.owner_token,
                ),
            )
            conn.execute(
                f"""
                UPDATE {_CONVERSATIONS_TABLE}
                SET raw_revision = {p}, pending_request_key = NULL,
                    pending_token = NULL, pending_expires_at = NULL, updated_at = {p}
                WHERE subject = {p} AND conversation_id = {p}
                """,
                (new_turn_index, now, claim.subject, claim.conversation_id),
            )
            return new_turn_index

    async def complete_turn(
        self,
        claim: ChatTurnClaim,
        user_message: str,
        assistant_message: str,
        *,
        tutor_sources: list[dict] | None = None,
    ) -> int:
        tutor_sources_json: str | None = None
        if tutor_sources:
            if not all(isinstance(source, dict) for source in tutor_sources):
                raise ValueError("tutor_sources must contain only objects")
            tutor_sources_json = json.dumps(
                tutor_sources,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
        return await self._run_thread(
            self._complete_turn_sync,
            claim,
            user_message,
            assistant_message,
            tutor_sources_json,
        )

    def _fail_turn_sync(
        self,
        subject: str,
        conversation_id: str,
        request_key: str,
        owner_token: str,
    ) -> bool:
        p = self._p()
        with self._transaction(write=True) as conn:
            row = conn.execute(
                f"""
                SELECT pending_request_key, pending_token
                FROM {_CONVERSATIONS_TABLE}
                WHERE subject = {p} AND conversation_id = {p}
                """ + (" FOR UPDATE" if self.is_postgres else ""),
                (subject, conversation_id),
            ).fetchone()
            if row is None:
                return False
            pending_key, pending_token = row
            if pending_token != owner_token or pending_key != request_key:
                return False
            now = float(self._clock())
            conn.execute(
                f"""
                DELETE FROM {_RECEIPTS_TABLE}
                WHERE subject = {p} AND conversation_id = {p}
                  AND request_key = {p} AND status = 'pending' AND owner_token = {p}
                """,
                (subject, conversation_id, request_key, owner_token),
            )
            conn.execute(
                f"""
                UPDATE {_CONVERSATIONS_TABLE}
                SET pending_request_key = NULL, pending_token = NULL,
                    pending_expires_at = NULL, updated_at = {p}
                WHERE subject = {p} AND conversation_id = {p} AND pending_token = {p}
                """,
                (now, subject, conversation_id, owner_token),
            )
            return True

    async def fail_turn(self, claim: ChatTurnClaim) -> bool:
        return await self._run_thread(
            self._fail_turn_sync,
            claim.subject,
            claim.conversation_id,
            claim.request_key,
            claim.owner_token,
        )

    def _read_raw_sync(
        self,
        subject: str,
        conversation_id: str,
        after_turn: int,
        limit: int,
    ) -> ChatRawPage:
        p = self._p()
        safe_after = max(0, int(after_turn))
        safe_limit = max(1, min(1000, int(limit)))
        with self._transaction(write=False) as conn:
            hdr = conn.execute(
                f"""
                SELECT raw_revision FROM {_CONVERSATIONS_TABLE}
                WHERE subject = {p} AND conversation_id = {p}
                """,
                (subject, conversation_id),
            ).fetchone()
            raw_rev = int(hdr[0]) if hdr else 0
            count_row = conn.execute(
                f"""
                SELECT COUNT(*) FROM {_TURNS_TABLE}
                WHERE subject = {p} AND conversation_id = {p}
                """,
                (subject, conversation_id),
            ).fetchone()
            total_turns = int(count_row[0]) if count_row else 0
            rows = conn.execute(
                f"""
                SELECT turn_index, user_message, assistant_message, request_key, created_at
                FROM {_TURNS_TABLE}
                WHERE subject = {p} AND conversation_id = {p} AND turn_index > {p}
                ORDER BY turn_index ASC
                LIMIT {p}
                """,
                (subject, conversation_id, safe_after, safe_limit),
            ).fetchall()
            turns = tuple(
                ChatTurnRecord(
                    turn_index=int(r[0]),
                    user_message=str(r[1]),
                    assistant_message=str(r[2]),
                    request_key=str(r[3]),
                    created_at=float(r[4]),
                )
                for r in rows
            )
            return ChatRawPage(
                subject=subject,
                conversation_id=conversation_id,
                raw_revision=raw_rev,
                total_turns=total_turns,
                turns=turns,
            )

    async def read_raw(
        self,
        subject: str,
        conversation_id: str,
        *,
        after_turn: int = 0,
        limit: int = 200,
    ) -> ChatRawPage:
        return await self._run_thread(
            self._read_raw_sync,
            subject,
            conversation_id,
            after_turn,
            limit,
        )

    def _bind_tutor_thread_sync(
        self,
        subject: str,
        conversation_id: str,
        document_id: str | None,
    ) -> None:
        p = self._p()
        with self._transaction(write=True) as conn:
            # Creating and locking the common header serializes binding with a
            # concurrent first turn even when the conversation did not exist yet.
            header = self._ensure_header_locked(
                conn,
                subject,
                conversation_id,
                float(self._clock()),
            )

            existing = conn.execute(
                f"""
                SELECT document_id FROM {_TUTOR_THREADS_TABLE}
                WHERE subject = {p} AND conversation_id = {p}
                """,
                (subject, conversation_id),
            ).fetchone()
            if existing is not None:
                if existing[0] != document_id:
                    raise ChatHistoryConflictError(
                        "tutor_scope_conflict",
                        "导师会话已绑定不同的学习材料，请新建会话",
                    )
                return

            if header is not None and (int(header[0]) > 0 or header[3] is not None):
                raise ChatHistoryConflictError(
                    "tutor_scope_conflict",
                    "已有对话不能转换为导师会话，请新建会话",
                )

            conn.execute(
                f"""
                INSERT INTO {_TUTOR_THREADS_TABLE}
                    (subject, conversation_id, document_id, created_at)
                VALUES ({p}, {p}, {p}, {p})
                """,
                (subject, conversation_id, document_id, float(self._clock())),
            )

    async def bind_tutor_thread(
        self,
        subject: str,
        conversation_id: str,
        document_id: str | None,
    ) -> None:
        """Atomically bind an empty conversation to one immutable tutor scope."""
        await self._run_thread(
            self._bind_tutor_thread_sync,
            subject,
            conversation_id,
            document_id,
        )

    def _tutor_scope_sync(
        self,
        subject: str,
        conversation_id: str,
    ) -> dict[str, str | None] | None:
        p = self._p()
        with self._transaction(write=False) as conn:
            row = conn.execute(
                f"""
                SELECT document_id FROM {_TUTOR_THREADS_TABLE}
                WHERE subject = {p} AND conversation_id = {p}
                """,
                (subject, conversation_id),
            ).fetchone()
        return {"document_id": row[0]} if row is not None else None

    async def tutor_scope(
        self,
        subject: str,
        conversation_id: str,
    ) -> dict[str, str | None] | None:
        return await self._run_thread(self._tutor_scope_sync, subject, conversation_id)

    def _tutor_sources_sync(
        self,
        subject: str,
        conversation_id: str,
        request_key: str | None,
        after_turn: int,
        limit: int,
    ) -> dict[int, list[dict]]:
        p = self._p()
        safe_after = max(0, int(after_turn))
        safe_limit = max(1, min(1000, int(limit)))
        with self._transaction(write=False) as conn:
            if request_key is not None:
                rows = conn.execute(
                    f"""
                    SELECT src.turn_index, src.sources_json
                    FROM {_TUTOR_SOURCES_TABLE} AS src
                    JOIN {_TURNS_TABLE} AS turn_row
                      ON turn_row.subject = src.subject
                     AND turn_row.conversation_id = src.conversation_id
                     AND turn_row.turn_index = src.turn_index
                    WHERE src.subject = {p} AND src.conversation_id = {p}
                      AND turn_row.request_key = {p}
                    ORDER BY src.turn_index ASC
                    """,
                    (subject, conversation_id, request_key),
                ).fetchall()
            else:
                through_turn = safe_after + safe_limit
                rows = conn.execute(
                    f"""
                    SELECT turn_index, sources_json
                    FROM {_TUTOR_SOURCES_TABLE}
                    WHERE subject = {p} AND conversation_id = {p}
                      AND turn_index > {p} AND turn_index <= {p}
                    ORDER BY turn_index ASC
                    """,
                    (subject, conversation_id, safe_after, through_turn),
                ).fetchall()
        return {int(row[0]): json.loads(str(row[1])) for row in rows}

    async def tutor_sources(
        self,
        subject: str,
        conversation_id: str,
        *,
        request_key: str | None = None,
        after_turn: int = 0,
        limit: int = 100,
    ) -> dict[int, list[dict]]:
        """Read tutor-only retrieval snapshots without adding them to model history."""
        return await self._run_thread(
            self._tutor_sources_sync,
            subject,
            conversation_id,
            request_key,
            after_turn,
            limit,
        )

    def _list_tutor_threads_sync(
        self,
        subject: str,
        limit: int,
        offset: int,
    ) -> list[dict[str, Any]]:
        p = self._p()
        safe_limit = max(1, min(100, int(limit)))
        safe_offset = max(0, int(offset))
        with self._transaction(write=False) as conn:
            rows = conn.execute(
                f"""
                SELECT tt.conversation_id, tt.document_id, c.updated_at,
                       first_turn.user_message
                FROM {_TUTOR_THREADS_TABLE} AS tt
                JOIN {_CONVERSATIONS_TABLE} AS c
                  ON c.subject = tt.subject
                 AND c.conversation_id = tt.conversation_id
                JOIN {_TURNS_TABLE} AS first_turn
                  ON first_turn.subject = tt.subject
                 AND first_turn.conversation_id = tt.conversation_id
                 AND first_turn.turn_index = 1
                WHERE tt.subject = {p} AND c.raw_revision > 0
                ORDER BY c.updated_at DESC, tt.conversation_id ASC
                LIMIT {p} OFFSET {p}
                """,
                (subject, safe_limit, safe_offset),
            ).fetchall()
        return [
            {
                "conversation_id": str(row[0]),
                "title": str(row[3]).strip()[:72],
                "updated_at": float(row[2]),
                "document_id": row[1],
            }
            for row in rows
        ]

    async def list_tutor_threads(
        self,
        subject: str,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List completed tutor threads without exposing receipts or request keys."""
        return await self._run_thread(
            self._list_tutor_threads_sync,
            subject,
            limit,
            offset,
        )

    def _last_tutor_activity_sync(self, subject: str) -> float | None:
        p = self._p()
        with self._transaction(write=False) as conn:
            row = conn.execute(
                f"""
                SELECT MAX(turn.created_at)
                FROM {_TURNS_TABLE} AS turn
                JOIN {_TUTOR_THREADS_TABLE} AS tutor
                  ON tutor.subject = turn.subject
                 AND tutor.conversation_id = turn.conversation_id
                WHERE turn.subject = {p}
                  AND TRIM(turn.user_message) <> ''
                  AND TRIM(turn.assistant_message) <> ''
                """,
                (subject,),
            ).fetchone()
        if row is None or row[0] is None:
            return None
        return float(row[0])

    async def last_tutor_activity(self, subject: str) -> float | None:
        """Return the latest non-empty committed tutor-turn timestamp for one subject."""
        return await self._run_thread(self._last_tutor_activity_sync, subject)

    def _read_turns_after(
        self,
        conn,
        subject: str,
        conversation_id: str,
        after_turn: int,
    ) -> tuple[ChatTurnRecord, ...]:
        p = self._p()
        if after_turn > 0:
            turn_rows = conn.execute(
                f"""
                SELECT turn_index, user_message, assistant_message, request_key, created_at
                FROM {_TURNS_TABLE}
                WHERE subject = {p} AND conversation_id = {p} AND turn_index > {p}
                ORDER BY turn_index ASC
                """,
                (subject, conversation_id, after_turn),
            ).fetchall()
        else:
            turn_rows = conn.execute(
                f"""
                SELECT turn_index, user_message, assistant_message, request_key, created_at
                FROM {_TURNS_TABLE}
                WHERE subject = {p} AND conversation_id = {p}
                ORDER BY turn_index ASC
                """,
                (subject, conversation_id),
            ).fetchall()
        return tuple(
            ChatTurnRecord(
                turn_index=int(r[0]),
                user_message=str(r[1]),
                assistant_message=str(r[2]),
                request_key=str(r[3]),
                created_at=float(r[4]),
            )
            for r in turn_rows
        )

    def _read_model_view_sync(self, subject: str, conversation_id: str) -> ChatModelView:
        p = self._p()
        with self._transaction(write=False) as conn:
            hdr = conn.execute(
                f"""
                SELECT raw_revision, checkpoint_revision
                FROM {_CONVERSATIONS_TABLE}
                WHERE subject = {p} AND conversation_id = {p}
                """,
                (subject, conversation_id),
            ).fetchone()
            if hdr is None:
                return ChatModelView(
                    subject=subject,
                    conversation_id=conversation_id,
                    raw_revision=0,
                    checkpoint_revision=0,
                    covered_through_turn=0,
                    raw_prefix_digest=compute_raw_prefix_digest(()),
                    checkpoint=None,
                    uncovered_turns=(),
                    messages=[],
                )
            raw_rev = int(hdr[0])
            cp_rev = int(hdr[1])

            cp_row = conn.execute(
                f"""
                SELECT checkpoint_revision, raw_revision, covered_through_turn,
                       raw_prefix_digest, summary_text, key_points_json,
                       rule_version, model_id, is_legacy
                FROM {_CHECKPOINTS_TABLE}
                WHERE subject = {p} AND conversation_id = {p}
                """,
                (subject, conversation_id),
            ).fetchone()

            valid_checkpoint: ChatSummaryCheckpoint | None = None
            corrupt_ignored = False
            uncovered: tuple[ChatTurnRecord, ...] | None = None
            all_turns_cache: tuple[ChatTurnRecord, ...] | None = None

            if cp_row is not None:
                try:
                    c_rev = int(cp_row[0])
                    c_raw_rev = int(cp_row[1])
                    covered_to = int(cp_row[2])
                    stored_digest = str(cp_row[3])
                    raw_summary = str(cp_row[4])
                    raw_points = json.loads(str(cp_row[5]))
                    rule_version = str(cp_row[6])
                    model_id = str(cp_row[7]) if cp_row[7] is not None else None
                    is_legacy = bool(cp_row[8])
                    summary_clean, points_clean = validate_checkpoint_bounds(
                        raw_summary, raw_points
                    )
                    if is_legacy and covered_to == 0:
                        uncovered = self._read_turns_after(conn, subject, conversation_id, 0)
                    else:
                        if covered_to <= 0 or covered_to > raw_rev:
                            raise ValueError("checkpoint covered_through_turn out of range")
                        anchor_row = conn.execute(
                            f"""
                            SELECT chain_digest, legacy_prefix_digest
                            FROM {_TURN_ANCHORS_TABLE}
                            WHERE subject = {p} AND conversation_id = {p} AND turn_index = {p}
                            """,
                            (subject, conversation_id, covered_to),
                        ).fetchone()
                        anchor_verified = False
                        anchor_mismatch = False
                        if anchor_row is not None:
                            anchor_chain = f"{PREFIX_CHAIN_DIGEST_PREFIX}{anchor_row[0]}"
                            anchor_legacy = (
                                str(anchor_row[1]) if anchor_row[1] is not None else None
                            )
                            if is_legacy:
                                anchor_verified = True
                            elif stored_digest.startswith(PREFIX_CHAIN_DIGEST_PREFIX):
                                if stored_digest == anchor_chain:
                                    anchor_verified = True
                                else:
                                    anchor_mismatch = True
                            elif anchor_legacy is not None:
                                if stored_digest == anchor_legacy:
                                    anchor_verified = True
                                else:
                                    anchor_mismatch = True
                        if anchor_mismatch:
                            raise ValueError("raw_prefix_digest mismatch")
                        if anchor_verified:
                            tail_turns = self._read_turns_after(
                                conn, subject, conversation_id, covered_to
                            )
                            expected_tail = raw_rev - covered_to
                            tail_contiguous = len(tail_turns) == expected_tail and (
                                not tail_turns
                                or (
                                    tail_turns[0].turn_index == covered_to + 1
                                    and tail_turns[-1].turn_index == raw_rev
                                )
                            )
                            if tail_contiguous:
                                uncovered = tail_turns
                        if uncovered is None:
                            # Fallback for legacy databases without anchors or unindexed legacy digests.
                            all_turns_cache = self._read_turns_after(
                                conn, subject, conversation_id, 0
                            )
                            if covered_to > len(all_turns_cache):
                                raise ValueError("checkpoint covered_through_turn out of range")
                            prefix_turns = tuple(
                                t for t in all_turns_cache if t.turn_index <= covered_to
                            )
                            if (
                                len(prefix_turns) != covered_to
                                or prefix_turns[-1].turn_index != covered_to
                            ):
                                raise ValueError("non-contiguous raw prefix")
                            if not is_legacy:
                                expected_digest = (
                                    advance_prefix_chain_digest(None, prefix_turns)
                                    if stored_digest.startswith(PREFIX_CHAIN_DIGEST_PREFIX)
                                    else compute_raw_prefix_digest(prefix_turns)
                                )
                                if stored_digest != expected_digest:
                                    raise ValueError("raw_prefix_digest mismatch")
                            uncovered = tuple(
                                t for t in all_turns_cache if t.turn_index > covered_to
                            )
                    valid_checkpoint = ChatSummaryCheckpoint(
                        checkpoint_revision=c_rev,
                        raw_revision=c_raw_rev,
                        covered_through_turn=covered_to,
                        raw_prefix_digest=stored_digest,
                        summary=summary_clean,
                        key_points=points_clean,
                        rule_version=rule_version,
                        model_id=model_id,
                        is_legacy=is_legacy,
                    )
                except Exception as exc:
                    logger.warning(
                        "[chat_history] ignoring invalid summary checkpoint: error_type=%s",
                        type(exc).__name__,
                    )
                    corrupt_ignored = True
                    valid_checkpoint = None
                    uncovered = None

            covered_through = (
                valid_checkpoint.covered_through_turn if valid_checkpoint is not None else 0
            )
            if uncovered is None:
                uncovered = (
                    all_turns_cache
                    if all_turns_cache is not None
                    else self._read_turns_after(conn, subject, conversation_id, 0)
                )
            messages: list[dict[str, str]] = []
            if valid_checkpoint is not None:
                messages.append(
                    format_summary_background_message(
                        valid_checkpoint.summary,
                        valid_checkpoint.key_points,
                        covered_through_turn=valid_checkpoint.covered_through_turn,
                        is_legacy=valid_checkpoint.is_legacy,
                    )
                )
            for turn in uncovered:
                messages.append({"role": "user", "content": turn.user_message})
                messages.append({"role": "assistant", "content": turn.assistant_message})

            prefix_digest = (
                valid_checkpoint.raw_prefix_digest
                if valid_checkpoint is not None
                else compute_raw_prefix_digest(())
            )
            return ChatModelView(
                subject=subject,
                conversation_id=conversation_id,
                raw_revision=raw_rev,
                checkpoint_revision=cp_rev,
                covered_through_turn=covered_through,
                raw_prefix_digest=prefix_digest,
                checkpoint=valid_checkpoint,
                uncovered_turns=uncovered,
                messages=messages,
                corrupt_checkpoint_ignored=corrupt_ignored,
            )

    async def read_model_view(self, subject: str, conversation_id: str) -> ChatModelView:
        return await self._run_thread(self._read_model_view_sync, subject, conversation_id)

    def _put_summary_checkpoint_sync(
        self,
        *,
        subject: str,
        conversation_id: str,
        expected_raw_revision: int,
        expected_checkpoint_revision: int,
        covered_through_turn: int,
        raw_prefix_digest: str,
        checkpoint: ChatSummaryCheckpoint,
    ) -> bool:
        summary_clean, points_clean = validate_checkpoint_bounds(
            checkpoint.summary, checkpoint.key_points
        )
        now = float(self._clock())
        p = self._p()
        with self._transaction(write=True) as conn:
            hdr = conn.execute(
                f"""
                SELECT raw_revision, checkpoint_revision
                FROM {_CONVERSATIONS_TABLE}
                WHERE subject = {p} AND conversation_id = {p}
                """ + (" FOR UPDATE" if self.is_postgres else ""),
                (subject, conversation_id),
            ).fetchone()
            if hdr is None:
                return False
            actual_raw_rev, actual_cp_rev = int(hdr[0]), int(hdr[1])
            if (
                actual_raw_rev != expected_raw_revision
                or actual_cp_rev != expected_checkpoint_revision
            ):
                return False
            if covered_through_turn <= 0 or covered_through_turn > actual_raw_rev:
                return False
            anchor_row = conn.execute(
                f"""
                SELECT chain_digest, legacy_prefix_digest
                FROM {_TURN_ANCHORS_TABLE}
                WHERE subject = {p} AND conversation_id = {p} AND turn_index = {p}
                """,
                (subject, conversation_id, covered_through_turn),
            ).fetchone()

            actual_digest: str
            if raw_prefix_digest.startswith(PREFIX_CHAIN_DIGEST_PREFIX):
                if anchor_row is not None:
                    expected_chain = f"{PREFIX_CHAIN_DIGEST_PREFIX}{anchor_row[0]}"
                    if expected_chain != raw_prefix_digest:
                        return False
                    actual_digest = expected_chain
                else:
                    prefix_rows = conn.execute(
                        f"""
                        SELECT turn_index, user_message, assistant_message, request_key, created_at
                        FROM {_TURNS_TABLE}
                        WHERE subject = {p} AND conversation_id = {p} AND turn_index <= {p}
                        ORDER BY turn_index ASC
                        """,
                        (subject, conversation_id, covered_through_turn),
                    ).fetchall()
                    prefix_turns = tuple(
                        ChatTurnRecord(
                            turn_index=int(r[0]),
                            user_message=str(r[1]),
                            assistant_message=str(r[2]),
                            request_key=str(r[3]),
                            created_at=float(r[4]),
                        )
                        for r in prefix_rows
                    )
                    if (
                        len(prefix_turns) != covered_through_turn
                        or prefix_turns[-1].turn_index != covered_through_turn
                    ):
                        return False
                    actual_digest = advance_prefix_chain_digest(None, prefix_turns)
                    if actual_digest != raw_prefix_digest:
                        return False
            elif anchor_row is not None and anchor_row[1] is not None:
                if str(anchor_row[1]) != raw_prefix_digest:
                    return False
                actual_digest = str(anchor_row[1])
            else:
                prefix_rows = conn.execute(
                    f"""
                    SELECT turn_index, user_message, assistant_message, request_key, created_at
                    FROM {_TURNS_TABLE}
                    WHERE subject = {p} AND conversation_id = {p} AND turn_index <= {p}
                    ORDER BY turn_index ASC
                    """,
                    (subject, conversation_id, covered_through_turn),
                ).fetchall()
                prefix_turns = tuple(
                    ChatTurnRecord(
                        turn_index=int(r[0]),
                        user_message=str(r[1]),
                        assistant_message=str(r[2]),
                        request_key=str(r[3]),
                        created_at=float(r[4]),
                    )
                    for r in prefix_rows
                )
                if (
                    len(prefix_turns) != covered_through_turn
                    or prefix_turns[-1].turn_index != covered_through_turn
                ):
                    return False
                actual_digest = compute_raw_prefix_digest(prefix_turns)
                if actual_digest != raw_prefix_digest:
                    return False
                if anchor_row is not None:
                    conn.execute(
                        f"""
                        UPDATE {_TURN_ANCHORS_TABLE}
                        SET legacy_prefix_digest = {p}
                        WHERE subject = {p} AND conversation_id = {p} AND turn_index = {p}
                        """,
                        (actual_digest, subject, conversation_id, covered_through_turn),
                    )

            new_cp_rev = actual_cp_rev + 1
            points_json = json.dumps(list(points_clean), ensure_ascii=False)
            conn.execute(
                f"""
                INSERT INTO {_CHECKPOINTS_TABLE}
                    (subject, conversation_id, checkpoint_revision, raw_revision,
                     covered_through_turn, raw_prefix_digest, summary_text,
                     key_points_json, rule_version, model_id, is_legacy, updated_at)
                VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p})
                ON CONFLICT (subject, conversation_id) DO UPDATE SET
                    checkpoint_revision = EXCLUDED.checkpoint_revision,
                    raw_revision = EXCLUDED.raw_revision,
                    covered_through_turn = EXCLUDED.covered_through_turn,
                    raw_prefix_digest = EXCLUDED.raw_prefix_digest,
                    summary_text = EXCLUDED.summary_text,
                    key_points_json = EXCLUDED.key_points_json,
                    rule_version = EXCLUDED.rule_version,
                    model_id = EXCLUDED.model_id,
                    is_legacy = EXCLUDED.is_legacy,
                    updated_at = EXCLUDED.updated_at
                """,
                (
                    subject,
                    conversation_id,
                    new_cp_rev,
                    actual_raw_rev,
                    covered_through_turn,
                    actual_digest,
                    summary_clean,
                    points_json,
                    checkpoint.rule_version,
                    checkpoint.model_id,
                    1 if checkpoint.is_legacy else 0,
                    now,
                ),
            )
            conn.execute(
                f"""
                UPDATE {_CONVERSATIONS_TABLE}
                SET checkpoint_revision = {p}, updated_at = {p}
                WHERE subject = {p} AND conversation_id = {p}
                """,
                (new_cp_rev, now, subject, conversation_id),
            )
            return True

    async def put_summary_checkpoint(
        self,
        *,
        subject: str,
        conversation_id: str,
        expected_raw_revision: int,
        expected_checkpoint_revision: int,
        covered_through_turn: int,
        raw_prefix_digest: str,
        checkpoint: ChatSummaryCheckpoint,
    ) -> bool:
        return await self._run_thread(
            lambda: self._put_summary_checkpoint_sync(
                subject=subject,
                conversation_id=conversation_id,
                expected_raw_revision=expected_raw_revision,
                expected_checkpoint_revision=expected_checkpoint_revision,
                covered_through_turn=covered_through_turn,
                raw_prefix_digest=raw_prefix_digest,
                checkpoint=checkpoint,
            )
        )


_T = TypeVar("_T")


class ChatTurnLeaseKeeper:
    """Keep a fenced ``ChatTurnClaim`` alive across slow phases via ``renew_turn``.

    Combines periodic background heartbeats with serialized phase-boundary
    ``renew_now()`` calls. Any renewal failure records ownership loss, cancels
    the active guarded await promptly, and stops stale commits. Exiting the
    context always cancels and reaps all internal tasks.
    """

    def __init__(
        self,
        store: ChatHistoryStore,
        claim: ChatTurnClaim,
        *,
        interval_seconds: float | None = None,
    ) -> None:
        self._store = store
        self._claim = claim
        lease_window = float(
            getattr(store, "lease_seconds", getattr(store, "_lease_seconds", 120.0))
        )
        if interval_seconds is not None:
            if not math.isfinite(interval_seconds) or interval_seconds <= 0:
                raise ValueError("interval_seconds must be positive")
            self._interval_seconds = interval_seconds
        else:
            self._interval_seconds = max(0.001, min(lease_window / 3.0, 30.0))
        self._renew_lock = asyncio.Lock()
        self._stop_event = asyncio.Event()
        self._lost_event = asyncio.Event()
        self._lost_error: Exception | None = None
        self._task: asyncio.Task[None] | None = None
        self.renew_count: int = 0

    @property
    def claim(self) -> ChatTurnClaim:
        return self._claim

    @property
    def lost_error(self) -> Exception | None:
        return self._lost_error

    def raise_if_lost(self) -> None:
        if self._lost_error is not None:
            raise self._lost_error

    def _mark_lost(self, exc: Exception) -> None:
        if self._lost_error is None:
            self._lost_error = exc
        self._lost_event.set()

    async def renew_now(self) -> ChatTurnClaim:
        """Perform one serialized, lock-verified lease renewal via ``store.renew_turn``."""
        async with self._renew_lock:
            if self._lost_error is not None:
                raise self._lost_error
            if self._stop_event.is_set():
                return self._claim
            try:
                renewed = await self._store.renew_turn(self._claim)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._mark_lost(exc)
                raise
            if renewed is None:
                exc = ChatHistoryConflictError(
                    "conversation_busy",
                    "当前请求租约已失效，无法续租，请重新发送",
                )
                self._mark_lost(exc)
                raise exc
            self._claim = renewed
            self.renew_count += 1
            return renewed

    async def _heartbeat_loop(self) -> None:
        while not self._stop_event.is_set() and self._lost_error is None:
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=self._interval_seconds,
                )
                return
            except asyncio.TimeoutError:
                pass
            if self._stop_event.is_set() or self._lost_error is not None:
                return
            try:
                await self.renew_now()
            except asyncio.CancelledError:
                raise
            except Exception:
                return

    async def start(self) -> "ChatTurnLeaseKeeper":
        if self._task is None and not self._stop_event.is_set():
            self._task = asyncio.create_task(self._heartbeat_loop())
        return self

    async def stop(self) -> None:
        self._stop_event.set()
        task = self._task
        self._task = None
        if task is None:
            return
        if not task.done():
            task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            if not task.done():
                raise
        except Exception:
            pass

    async def __aenter__(self) -> "ChatTurnLeaseKeeper":
        return await self.start()

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.stop()

    async def run(self, awaitable: Awaitable[_T]) -> _T:
        """Await ``awaitable`` while aborting immediately if lease ownership is lost."""
        if self._lost_error is not None:
            if inspect.iscoroutine(awaitable):
                awaitable.close()
            raise self._lost_error

        op_task: asyncio.Task[_T] = asyncio.ensure_future(awaitable)
        lost_waiter: asyncio.Task[bool] = asyncio.create_task(self._lost_event.wait())
        try:
            done, _ = await asyncio.wait(
                {op_task, lost_waiter},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if op_task in done:
                if self._lost_error is not None:
                    if not op_task.cancelled():
                        try:
                            op_task.exception()
                        except BaseException:
                            pass
                    raise self._lost_error
                return op_task.result()

            op_task.cancel()
            try:
                await op_task
            except BaseException:
                pass
            assert self._lost_error is not None
            raise self._lost_error
        except BaseException:
            if not op_task.done():
                op_task.cancel()
                try:
                    await op_task
                except BaseException:
                    pass
            raise
        finally:
            if not lost_waiter.done():
                lost_waiter.cancel()
            try:
                await lost_waiter
            except BaseException:
                pass


chat_history_store = ChatHistoryStore.from_environment()
