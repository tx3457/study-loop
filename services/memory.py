"""
Memory Banks

学习状态与事件按用途分 bank 存储：

  Semantic Layer（长期画像）:
    - preferences    用户偏好（题型、难度倾向、学习风格）
    - mastery        per-document EMA 掌握度
    - weak_points    薄弱知识点（带时间戳，最近 20 条）

  Episodic Layer（短期事件）:
    - session_briefs 单次答题摘要
    - session_sources 不可变单次摘要原件（归档后的可追溯依据）
    - error_log      每个错题的详细记录（不聚合）
    - decision_log   Adapt Agent / Critic 的决策记录（why this difficulty/topic）

API 分两层：
  低层（通用）: read_bank_state / write_bank_state / append_bank_event / list_bank_events
  高层（语义）: update_mastery / append_weak_points / append_session_brief / ...

向后兼容：
  - get_user_profile / get_user_sessions 继续工作（聚合多个 bank）
  - write_episodic_memory / update_semantic_memory 内部分发到对应 bank
  - 首次读旧 profile 命名空间时自动迁移到新 bank（一次性）
"""

import asyncio
import copy
import hashlib
import json
import logging
import math
import os
import threading
import time
import uuid
import weakref
from collections import Counter
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import TypeVar

from dotenv import load_dotenv

from models.grader import GradingReport
from models.quiz import Question

load_dotenv(Path(__file__).parent.parent / ".env")

logger = logging.getLogger(__name__)

# 归档阈值：session_briefs 超过此值时把最老的一半聚合归档
ARCHIVE_THRESHOLD = 10
# weak_points 最多保留多少条（最新优先）
WEAK_POINTS_MAX = 20
# ASCII "STUDYMEM" encoded as a positive signed bigint. PostgresStore.setup()
# creates indexes concurrently, so the cross-worker lock must be session-level
# and held by a separate autocommit connection for the full migration call.
_POSTGRES_STORE_SETUP_LOCK_ID = 0x53545544594D454D
_POSTGRES_STORE_SETUP_LOCK_TIMEOUT_ENV = "MEMORY_STORE_SETUP_LOCK_TIMEOUT_SECONDS"
_POSTGRES_STORE_SETUP_LOCK_TIMEOUT_DEFAULT_SECONDS = 300.0
_POSTGRES_STORE_SETUP_LOCK_POLL_SECONDS = 0.05
_POSTGRES_CONNECT_TIMEOUT_ENV = "MEMORY_STORE_PG_CONNECT_TIMEOUT_SECONDS"
_POSTGRES_CONNECT_TIMEOUT_DEFAULT_SECONDS = 5.0
_POSTGRES_LOCK_TIMEOUT_ENV = "MEMORY_STORE_PG_LOCK_TIMEOUT_MS"
_POSTGRES_LOCK_TIMEOUT_DEFAULT_MS = 5_000
_POSTGRES_STATEMENT_TIMEOUT_ENV = "MEMORY_STORE_PG_STATEMENT_TIMEOUT_MS"
_POSTGRES_STATEMENT_TIMEOUT_DEFAULT_MS = 30_000
_POSTGRES_SETUP_STATEMENT_TIMEOUT_ENV = (
    "MEMORY_STORE_PG_SETUP_STATEMENT_TIMEOUT_SECONDS"
)
_POSTGRES_SETUP_STATEMENT_TIMEOUT_DEFAULT_SECONDS = 300.0
_POSTGRES_TCP_USER_TIMEOUT_ENV = "MEMORY_STORE_PG_TCP_USER_TIMEOUT_MS"
_POSTGRES_TCP_USER_TIMEOUT_DEFAULT_MS = 30_000
_POSTGRES_IO_WAIT_TIMEOUT_ENV = "MEMORY_STORE_PG_IO_WAIT_TIMEOUT_SECONDS"
_POSTGRES_IO_WAIT_TIMEOUT_DEFAULT_SECONDS = 30.0
_POSTGRES_CANCEL_DRAIN_TIMEOUT_ENV = (
    "MEMORY_STORE_PG_CANCEL_DRAIN_TIMEOUT_SECONDS"
)
_POSTGRES_CANCEL_DRAIN_TIMEOUT_DEFAULT_SECONDS = 35.0
_POSTGRES_MAX_MILLISECONDS = 2_147_483_647
_POSTGRES_SESSION_ARCHIVE_LOCK_TIMEOUT_ENV = (
    "MEMORY_SESSION_ARCHIVE_LOCK_TIMEOUT_SECONDS"
)
_POSTGRES_SESSION_ARCHIVE_LOCK_TIMEOUT_DEFAULT_SECONDS = 10.0
_POSTGRES_SESSION_ARCHIVE_LOCK_POLL_SECONDS = 0.02
_MEMORY_COMMIT_CANCEL_DRAIN_TIMEOUT_SECONDS = 15.0
_MEMORY_COMMIT_SHUTDOWN_DRAIN_TIMEOUT_ENV = (
    "MEMORY_COMMIT_SHUTDOWN_DRAIN_TIMEOUT_SECONDS"
)
_MEMORY_COMMIT_SHUTDOWN_DRAIN_TIMEOUT_SECONDS = 15.0
_MEMORY_SNAPSHOT_WAIT_TIMEOUT_ENV = "MEMORY_SNAPSHOT_WAIT_TIMEOUT_SECONDS"
_MEMORY_SNAPSHOT_WAIT_TIMEOUT_SECONDS = 5.0
_WRONG_QUESTION_SOURCE_PREFIX = "wrong-question:"
_STORE_LOCK = threading.RLock()
_MEMORY_COMMIT_LIFECYCLE_LOCK = threading.RLock()
_MEMORY_COMMITS_ACCEPTING = True
_ACTIVE_MEMORY_COMMITS: set[asyncio.Task] = set()
_BACKGROUND_MEMORY_COMMITS: set[asyncio.Task] = set()
_BACKGROUND_STORE_IO: set[asyncio.Task] = set()
_ACTIVE_MEMORY_COMMIT_EVENTS: dict[object, tuple[asyncio.AbstractEventLoop, asyncio.Event]] = {}
_ACTIVE_TASK_MUTATING_TOKENS: dict[asyncio.Task, object] = {}
_MUTATING_MEMORY_COMMITS: set[object] = set()
_ACTIVE_MEMORY_COMMIT_SPECS: dict[object, dict] = {}
_STORE_IO_GATES_LOCK = threading.Lock()
_STORE_IO_GATES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_T = TypeVar("_T")


class MemorySessionConflictError(ValueError):
    """A session identity was reused for different immutable grading evidence."""


class MemoryCommitShuttingDownError(RuntimeError):
    """Raised when a new learner-memory commit is rejected during application shutdown."""


class MemoryShutdownTimeoutError(TimeoutError):
    """Raised when shutdown drain times out while learner-memory commits remain incomplete."""

    def __init__(
        self,
        message: str,
        *,
        pending_count: int = 0,
        pending_commits: list[dict] | None = None,
        pending_path: str | None = None,
        snapshot_preserved: bool = True,
    ) -> None:
        self.pending_count = pending_count
        self.pending_commits = list(pending_commits or [])
        self.pending_path = pending_path
        self.snapshot_preserved = snapshot_preserved
        super().__init__(message)


@dataclass(frozen=True)
class _PostgresConnectionConfig:
    connect_timeout_seconds: float
    lock_timeout_ms: int
    statement_timeout_ms: int
    setup_statement_timeout_seconds: float
    tcp_user_timeout_ms: int
    io_wait_timeout_seconds: float
    cancel_drain_timeout_seconds: float


class PostgresStoreSetupLockTimeoutError(TimeoutError):
    """Another worker did not finish learner-memory schema setup in time."""


class PostgresSessionArchiveLockTimeoutError(TimeoutError):
    """Another worker did not release a user's learner-memory lock in time."""


class PostgresStoreIOWaitTimeoutError(TimeoutError):
    """The process-local learner-memory Store remained busy for too long."""


def _positive_float_environment(name: str, default: float) -> float:
    source = os.getenv(name, str(default))
    try:
        value = float(source)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a positive number") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number")
    return value


def _positive_milliseconds_environment(name: str, default: int) -> int:
    source = os.getenv(name, str(default))
    try:
        value = int(source)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a positive integer") from None
    if not 0 < value <= _POSTGRES_MAX_MILLISECONDS:
        raise ValueError(
            f"{name} must be a positive integer no greater than "
            f"{_POSTGRES_MAX_MILLISECONDS}"
        )
    return value


def _postgres_connection_config() -> _PostgresConnectionConfig:
    """Read and validate every PostgreSQL bound before opening a connection."""
    return _PostgresConnectionConfig(
        connect_timeout_seconds=_positive_float_environment(
            _POSTGRES_CONNECT_TIMEOUT_ENV,
            _POSTGRES_CONNECT_TIMEOUT_DEFAULT_SECONDS,
        ),
        lock_timeout_ms=_positive_milliseconds_environment(
            _POSTGRES_LOCK_TIMEOUT_ENV,
            _POSTGRES_LOCK_TIMEOUT_DEFAULT_MS,
        ),
        statement_timeout_ms=_positive_milliseconds_environment(
            _POSTGRES_STATEMENT_TIMEOUT_ENV,
            _POSTGRES_STATEMENT_TIMEOUT_DEFAULT_MS,
        ),
        setup_statement_timeout_seconds=_positive_float_environment(
            _POSTGRES_SETUP_STATEMENT_TIMEOUT_ENV,
            _POSTGRES_SETUP_STATEMENT_TIMEOUT_DEFAULT_SECONDS,
        ),
        tcp_user_timeout_ms=_positive_milliseconds_environment(
            _POSTGRES_TCP_USER_TIMEOUT_ENV,
            _POSTGRES_TCP_USER_TIMEOUT_DEFAULT_MS,
        ),
        io_wait_timeout_seconds=_positive_float_environment(
            _POSTGRES_IO_WAIT_TIMEOUT_ENV,
            _POSTGRES_IO_WAIT_TIMEOUT_DEFAULT_SECONDS,
        ),
        cancel_drain_timeout_seconds=_positive_float_environment(
            _POSTGRES_CANCEL_DRAIN_TIMEOUT_ENV,
            _POSTGRES_CANCEL_DRAIN_TIMEOUT_DEFAULT_SECONDS,
        ),
    )


def _bounded_postgres_conninfo(
    database_url: str,
    *,
    setup: bool = False,
    config: _PostgresConnectionConfig | None = None,
) -> str:
    """Merge safety limits without discarding caller connection options.

    Explicit DATABASE_URL options have the same precedence they had under
    libpq. PGOPTIONS is used only when the DSN did not specify options. A
    service-file-only DSN is rejected unless options are made explicit because
    psycopg's public static parser cannot expose hidden service-file options.
    """
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    config = config or _postgres_connection_config()
    try:
        parameters = conninfo_to_dict(database_url)
    except Exception:
        raise ValueError(
            "PostgreSQL learner-memory DATABASE_URL is invalid"
        ) from None
    explicit_options = parameters.get("options")
    environment_options = os.getenv("PGOPTIONS")
    service_configured = bool(parameters.get("service") or os.getenv("PGSERVICE"))
    if service_configured and explicit_options is None and not environment_options:
        raise ValueError(
            "PostgreSQL service DSNs must expose connection options through "
            "DATABASE_URL or PGOPTIONS so learner-memory safety limits can be "
            "merged without silently discarding service-file options"
        )
    # libpq service-file options are opaque to the public static parser.
    # Explicit DSN options keep normal precedence; explicit PGOPTIONS is
    # therefore treated as the caller-authoritative replacement when a
    # service profile is involved.
    existing_options = (
        str(explicit_options)
        if explicit_options is not None
        else (environment_options or "")
    ).strip()
    statement_timeout_ms = config.statement_timeout_ms
    if setup:
        statement_timeout_ms = max(
            1,
            math.ceil(config.setup_statement_timeout_seconds * 1000),
        )
        if statement_timeout_ms > _POSTGRES_MAX_MILLISECONDS:
            raise ValueError(
                f"{_POSTGRES_SETUP_STATEMENT_TIMEOUT_ENV} is too large for PostgreSQL"
            )
    bounded_options = " ".join(
        part
        for part in (
            existing_options,
            f"-c lock_timeout={config.lock_timeout_ms}",
            f"-c statement_timeout={statement_timeout_ms}",
        )
        if part
    )
    try:
        return make_conninfo(
            database_url,
            connect_timeout=max(1, math.ceil(config.connect_timeout_seconds)),
            tcp_user_timeout=config.tcp_user_timeout_ms,
            options=bounded_options,
        )
    except Exception:
        raise ValueError(
            "PostgreSQL learner-memory DATABASE_URL is invalid"
        ) from None


def _postgres_store_setup_lock_timeout_seconds() -> float:
    return _positive_float_environment(
        _POSTGRES_STORE_SETUP_LOCK_TIMEOUT_ENV,
        _POSTGRES_STORE_SETUP_LOCK_TIMEOUT_DEFAULT_SECONDS,
    )


def _postgres_session_archive_lock_timeout_seconds() -> float:
    return _positive_float_environment(
        _POSTGRES_SESSION_ARCHIVE_LOCK_TIMEOUT_ENV,
        _POSTGRES_SESSION_ARCHIVE_LOCK_TIMEOUT_DEFAULT_SECONDS,
    )


def _store_prefix_index_state(connection) -> tuple[str, str, bool, bool] | None:
    """Locate the upstream index in the schema of the visible Store table."""
    row = connection.execute(
        """
        SELECT
            table_namespace.nspname,
            index_class.relname,
            index_state.indisvalid,
            index_state.indisready
        FROM pg_catalog.pg_index AS index_state
        JOIN pg_catalog.pg_class AS table_class
          ON table_class.oid = index_state.indrelid
        JOIN pg_catalog.pg_class AS index_class
          ON index_class.oid = index_state.indexrelid
        JOIN pg_catalog.pg_namespace AS table_namespace
          ON table_namespace.oid = table_class.relnamespace
        WHERE table_class.oid = pg_catalog.to_regclass('store')
          AND index_class.relnamespace = table_class.relnamespace
          AND index_class.relname = 'store_prefix_idx'
        """
    ).fetchone()
    if row is None:
        return None
    return str(row[0]), str(row[1]), bool(row[2]), bool(row[3])


def _drop_invalid_store_prefix_index(connection) -> bool:
    state = _store_prefix_index_state(connection)
    if state is None or (state[2] and state[3]):
        return False
    from psycopg import sql

    schema_name, index_name, _, _ = state
    connection.execute(
        sql.SQL("DROP INDEX CONCURRENTLY IF EXISTS {}.{}").format(
            sql.Identifier(schema_name),
            sql.Identifier(index_name),
        )
    )
    return True


def _ensure_valid_store_prefix_index(connection) -> None:
    state = _store_prefix_index_state(connection)
    if state is None:
        connection.execute(
            """
            CREATE INDEX CONCURRENTLY IF NOT EXISTS store_prefix_idx
            ON store USING btree (prefix text_pattern_ops)
            """
        )
        state = _store_prefix_index_state(connection)
    if state is None or not state[2] or not state[3]:
        raise RuntimeError("PostgreSQL learner-memory index is missing or invalid")


def _setup_postgres_store(
    store,
    database_url: str,
    *,
    config: _PostgresConnectionConfig | None = None,
) -> None:
    import psycopg

    config = config or _postgres_connection_config()
    timeout_seconds = _postgres_store_setup_lock_timeout_seconds()
    setup_conninfo = _bounded_postgres_conninfo(
        database_url,
        setup=True,
        config=config,
    )
    # Closing this dedicated connection releases the session-level advisory
    # lock on both success and failure. Non-blocking attempts are required:
    # a blocking advisory-lock query keeps a transaction active while waiting,
    # which makes CREATE INDEX CONCURRENTLY wait for that transaction.
    with psycopg.connect(setup_conninfo, autocommit=True) as connection:
        deadline = time.monotonic() + timeout_seconds
        while True:
            acquired = connection.execute(
                "SELECT pg_try_advisory_lock(%s)",
                (_POSTGRES_STORE_SETUP_LOCK_ID,),
            ).fetchone()
            if acquired and acquired[0]:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                unit = "second" if timeout_seconds == 1 else "seconds"
                raise PostgresStoreSetupLockTimeoutError(
                    f"Timed out after {timeout_seconds:g} {unit} waiting for "
                    "PostgreSQL learner-memory schema lock; another worker may "
                    "still be initializing it. Increase "
                    f"{_POSTGRES_STORE_SETUP_LOCK_TIMEOUT_ENV} or initialize "
                    "the store before starting workers."
                )
            time.sleep(min(_POSTGRES_STORE_SETUP_LOCK_POLL_SECONDS, remaining))
        try:
            _drop_invalid_store_prefix_index(connection)
            store.setup()
            # Migration v1 uses CREATE INDEX CONCURRENTLY IF NOT EXISTS. A
            # cancelled build can leave an invalid index which IF NOT EXISTS
            # would otherwise mistake for success on the next cold start.
            _ensure_valid_store_prefix_index(connection)
        except BaseException:
            try:
                _drop_invalid_store_prefix_index(connection)
            except BaseException as cleanup_error:
                logger.error(
                    "learner-memory setup cleanup failed: error_type=%s",
                    type(cleanup_error).__name__,
                )
            raise


def _enter_postgres_store(
    store_context,
    database_url: str,
    *,
    config: _PostgresConnectionConfig | None = None,
):
    store = store_context.__enter__()
    try:
        _setup_postgres_store(store, database_url, config=config)
    except BaseException as exc:
        try:
            store_context.__exit__(type(exc), exc, exc.__traceback__)
        except BaseException as cleanup_error:
            logger.error(
                "learner-memory setup context cleanup failed: error_type=%s",
                type(cleanup_error).__name__,
            )
        raise
    return store


def _initialize_postgres_store(store_type, database_url: str):
    """Run bounded migrations on a temporary connection, then open runtime Store."""
    config = _postgres_connection_config()
    setup_context = store_type.from_conn_string(
        _bounded_postgres_conninfo(database_url, setup=True, config=config)
    )
    _enter_postgres_store(
        setup_context,
        database_url,
        config=config,
    )
    try:
        setup_context.__exit__(None, None, None)
    except BaseException:
        # A close failure means the setup connection's final state is unknown;
        # fail the cold start instead of opening the long-lived Store anyway.
        raise

    runtime_context = store_type.from_conn_string(
        _bounded_postgres_conninfo(database_url, config=config)
    )
    try:
        runtime_store = runtime_context.__enter__()
    except BaseException as exc:
        try:
            runtime_context.__exit__(type(exc), exc, exc.__traceback__)
        except BaseException as cleanup_error:
            logger.error(
                "learner-memory runtime context cleanup failed: error_type=%s",
                type(cleanup_error).__name__,
            )
        raise
    return runtime_context, runtime_store


# ── Store 后端选择（有 DATABASE_URL 走 PG，否则用内存）──
DATABASE_URL = os.getenv("DATABASE_URL")

if DATABASE_URL:
    from langgraph.store.postgres import PostgresStore

    _store_ctx, store = _initialize_postgres_store(PostgresStore, DATABASE_URL)
else:
    from langgraph.store.memory import InMemoryStore

    store = InMemoryStore()


def _store_access_lock():
    """本地 Store/快照共享锁；PostgreSQL 并发由数据库和 advisory lock 管理。"""
    return _STORE_LOCK if not DATABASE_URL else nullcontext()


def _store_io_gate() -> asyncio.Lock:
    """Return a loop-local gate; production owns one long-lived Uvicorn loop."""
    loop = asyncio.get_running_loop()
    with _STORE_IO_GATES_LOCK:
        gate = _STORE_IO_GATES.get(loop)
        if gate is None:
            gate = asyncio.Lock()
            _STORE_IO_GATES[loop] = gate
        return gate


def _consume_store_io_result(task: asyncio.Task, operation_name: str) -> None:
    try:
        task.result()
    except asyncio.CancelledError:
        logger.warning(
            "learner-memory store worker cancelled: operation=%s",
            operation_name,
        )
    except BaseException as exc:
        logger.error(
            "learner-memory store worker failed: operation=%s error_type=%s",
            operation_name,
            type(exc).__name__,
        )


def _track_background_store_io(
    task: asyncio.Task,
    gate: asyncio.Lock,
    operation_name: str,
) -> None:
    """Keep the single-flight gate until an uncancellable worker truly exits."""
    _BACKGROUND_STORE_IO.add(task)

    def on_done(completed: asyncio.Task) -> None:
        _BACKGROUND_STORE_IO.discard(completed)
        _consume_store_io_result(completed, operation_name)
        if gate.locked():
            gate.release()

    task.add_done_callback(on_done)


def _release_late_store_io_gate(
    acquire_task: asyncio.Task,
    gate: asyncio.Lock,
) -> None:
    """Release a gate acquired at the same instant its waiter was cancelled."""

    def on_done(completed: asyncio.Task) -> None:
        try:
            acquired = completed.result()
        except asyncio.CancelledError:
            return
        except BaseException as exc:
            logger.error(
                "learner-memory Store gate acquisition failed: error_type=%s",
                type(exc).__name__,
            )
            return
        if acquired and gate.locked():
            gate.release()

    acquire_task.add_done_callback(on_done)


async def _acquire_store_io_gate(
    gate: asyncio.Lock,
    timeout_seconds: float,
) -> None:
    """Acquire without leaking a late lock across timeout/cancellation races."""
    acquire_task = asyncio.create_task(gate.acquire())
    try:
        acquired = await asyncio.wait_for(
            asyncio.shield(acquire_task),
            timeout=timeout_seconds,
        )
    except BaseException:
        acquire_task.cancel()
        _release_late_store_io_gate(acquire_task, gate)
        raise
    if not acquired:
        raise RuntimeError("PostgreSQL learner-memory Store gate was not acquired")


async def _drain_cancelled_store_io(
    task: asyncio.Task,
    timeout_seconds: float,
) -> bool:
    """Drain repeated cancellation against one absolute deadline."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_seconds
    while not task.done():
        remaining = deadline - loop.time()
        if remaining <= 0:
            return False
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=remaining)
        except asyncio.CancelledError:
            continue
        except asyncio.TimeoutError:
            return task.done()
        except BaseException:
            return True
    return True


async def _run_store_io(
    operation: Callable[[], _T],
    *,
    operation_name: str,
) -> _T:
    """Run synchronous PostgreSQL Store I/O with bounded single-flight pressure."""
    if not DATABASE_URL:
        return operation()

    config = _postgres_connection_config()
    gate = _store_io_gate()
    try:
        await _acquire_store_io_gate(
            gate,
            config.io_wait_timeout_seconds,
        )
    except asyncio.TimeoutError:
        raise PostgresStoreIOWaitTimeoutError(
            "Timed out waiting for the PostgreSQL learner-memory Store"
        ) from None

    handed_off = False
    try:
        worker = asyncio.create_task(asyncio.to_thread(operation))
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError as cancellation:
            completed = await _drain_cancelled_store_io(
                worker,
                config.cancel_drain_timeout_seconds,
            )
            if completed:
                _consume_store_io_result(worker, operation_name)
            else:
                _track_background_store_io(worker, gate, operation_name)
                handed_off = True
                logger.warning(
                    "cancelled request stopped waiting for learner-memory Store I/O; "
                    "operation=%s",
                    operation_name,
                )
            raise cancellation
    finally:
        if not handed_off and gate.locked():
            gate.release()


# ── 核心学习状态与事件的命名空间 ──────────────────────────────────────────
SEMANTIC_BANKS = ("preferences", "mastery", "weak_points")
EPISODIC_BANKS = ("session_briefs", "session_sources", "error_log", "decision_log")
TOOL_GRADE_EVENTS_BANK = "tool_grade_events"
TOOL_GRADE_EVENT_PREFIX = "tge_"


def _bank_ns(user_id: str, bank: str) -> tuple:
    return ("users", user_id, bank)


def probe_learner_memory_readiness() -> None:
    """Read through the learner-memory Store instance used by requests."""
    with _store_access_lock():
        store.search(("system", "readiness", "probe"), limit=1)


def _now_iso() -> str:
    return datetime.now().isoformat()


def _session_archive_lock_id(user_id: str) -> int:
    """为每个用户生成稳定的负数 advisory-lock id，与 schema 锁隔离。"""
    digest = hashlib.sha256(
        f"study-loop:session-archive:{user_id}".encode("utf-8")
    ).digest()
    value = int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)
    return -(value or 1)


def _search_all_items(
    namespace: tuple,
    *,
    event_filter: dict | None = None,
    batch_size: int = 100,
) -> list:
    """分页读取完整 namespace，避免 Store 默认只返回 10 条。"""
    with _store_access_lock():
        items = []
        offset = 0
        while True:
            batch = store.search(
                namespace,
                filter=event_filter,
                limit=batch_size,
                offset=offset,
            )
            items.extend(batch)
            if len(batch) < batch_size:
                return items
            offset += len(batch)


# ═══════════════════════════════════════════════════════════════════════════
# 低层通用 API
# ═══════════════════════════════════════════════════════════════════════════
def _read_bank_state_sync(user_id: str, bank: str) -> dict | None:
    with _store_access_lock():
        item = store.get(_bank_ns(user_id, bank), "current")
    return copy.deepcopy(item.value) if item else None


def _write_bank_state_sync(user_id: str, bank: str, payload: dict) -> None:
    with _store_access_lock():
        store.put(_bank_ns(user_id, bank), "current", copy.deepcopy(payload))


async def read_bank_state(user_id: str, bank: str) -> dict | None:
    """读 semantic bank 的完整状态（统一 key='current'）。"""
    return await _run_store_io(
        lambda: _read_bank_state_sync(user_id, bank),
        operation_name="read_bank_state",
    )


async def write_bank_state(user_id: str, bank: str, payload: dict) -> None:
    """覆盖写 semantic bank。"""
    await _run_store_io(
        lambda: _write_bank_state_sync(user_id, bank, payload),
        operation_name="write_bank_state",
    )


async def mutate_bank_state(
    user_id: str,
    bank: str,
    mutator: Callable[[dict | None], tuple[dict, _T]],
) -> _T:
    """Atomically read/modify/write one user's bank.

    PostgreSQL workers share the existing per-user advisory lock; the local
    fallback uses the snapshot/store RLock. The mutator must be synchronous and
    side-effect free apart from changing the returned state.
    """

    result: list[_T] = []

    def operation() -> None:
        with _store_access_lock():
            current = _read_bank_state_sync(user_id, bank)
            before = copy.deepcopy(current)
            updated, value = mutator(copy.deepcopy(current))
            if updated != before:
                _write_bank_state_sync(user_id, bank, updated)
            result.append(value)

    if DATABASE_URL:
        await _run_store_io(
            lambda: _run_with_postgres_session_archive_lock(
                user_id,
                DATABASE_URL,
                operation,
            ),
            operation_name="mutate_bank_state",
        )
    else:
        operation()
    return result[0]


async def append_bank_event(user_id: str, bank: str, key: str, payload: dict) -> None:
    """append 单条事件到 episodic bank。"""
    stored_payload = copy.deepcopy(payload)
    stored_payload.setdefault("timestamp", _now_iso())

    def operation() -> None:
        with _store_access_lock():
            store.put(_bank_ns(user_id, bank), key, stored_payload)

    await _run_store_io(operation, operation_name="append_bank_event")


async def get_bank_events(user_id: str, bank: str, keys: list[str]) -> dict[str, dict]:
    """按 key 批量读取 episodic bank 的事件；不存在的 key 不出现在结果里。"""
    namespace = _bank_ns(user_id, bank)

    def operation() -> dict[str, dict]:
        found: dict[str, dict] = {}
        with _store_access_lock():
            for key in keys:
                item = store.get(namespace, key)
                if item is not None:
                    found[key] = copy.deepcopy(item.value)
        return found

    return await _run_store_io(operation, operation_name="get_bank_events")


async def delete_bank_events(user_id: str, bank: str, keys: list[str]) -> None:
    """按 key 批量删除 episodic bank 的事件；不存在的 key 直接跳过。"""
    namespace = _bank_ns(user_id, bank)

    def operation() -> None:
        with _store_access_lock():
            for key in keys:
                store.delete(namespace, key)

    await _run_store_io(operation, operation_name="delete_bank_events")


async def list_bank_events(user_id: str, bank: str, limit: int = 50) -> list[dict]:
    """读 episodic bank 全部事件，按 timestamp 倒序，截到 limit。"""
    if limit <= 0:
        return []
    results = await _run_store_io(
        lambda: _search_all_items(_bank_ns(user_id, bank)),
        operation_name="list_bank_events",
    )
    items = [copy.deepcopy(r.value) for r in results]
    items.sort(key=lambda x: x.get("timestamp", x.get("date", "")), reverse=True)
    return items[:limit]


# ═══════════════════════════════════════════════════════════════════════════
# 高层语义 API（semantic banks）
# ═══════════════════════════════════════════════════════════════════════════
async def get_preferences(user_id: str) -> dict:
    return await read_bank_state(user_id, "preferences") or {}


async def update_preferences(user_id: str, patch: dict) -> None:
    """partial update：只覆盖 patch 里的字段，其他保留。"""
    def apply_patch(current: dict | None) -> tuple[dict, None]:
        updated = current or {}
        updated.update(copy.deepcopy(patch))
        updated["last_updated"] = _now_iso()
        return updated, None

    await mutate_bank_state(user_id, "preferences", apply_patch)


async def get_mastery(user_id: str, document_id: str | None = None):
    """document_id=None 返回整个 dict，否则返回单个 doc 的 mastery（None 表示无数据）。"""
    state = await read_bank_state(user_id, "mastery") or {}
    if document_id is not None:
        return state.get(document_id)
    state.pop("_applied_sessions", None)
    state.pop("_score_events", None)
    state.pop("_score_baselines", None)
    return state


def _update_mastery_sync(
    user_id: str,
    document_id: str,
    current_score: float,
    *,
    session_id: str | None = None,
    observed_at: str | None = None,
) -> float:
    """单行状态内同时保存 EMA 和已应用 session，令部分失败后的重试幂等。"""
    state = _read_bank_state_sync(user_id, "mastery") or {}
    applied_by_document = copy.deepcopy(state.get("_applied_sessions") or {})
    applied_sessions = list(applied_by_document.get(document_id) or [])
    if session_id and session_id in applied_sessions:
        existing = state.get(document_id)
        return float(existing) if isinstance(existing, (int, float)) else current_score

    events_by_document = copy.deepcopy(state.get("_score_events") or {})
    events = events_by_document.setdefault(document_id, {})
    baselines = dict(state.get("_score_baselines") or {})
    if document_id not in baselines:
        baselines[document_id] = state.get(document_id)
    resolved_observed_at = observed_at
    if resolved_observed_at is None and session_id:
        source = store.get(_bank_ns(user_id, "session_sources"), session_id)
        resolved_observed_at = source.value.get("timestamp") if source else None
    events[session_id or f"direct:{uuid.uuid4().hex}"] = {
        "score": current_score, "timestamp": resolved_observed_at or _now_iso(),
    }
    # 保留旧画像作为基线；新观察按原件时间重放，迟到提交不能改写 EMA 的顺序。
    new_val = baselines[document_id]
    for _, event in sorted(events.items(), key=lambda item: (item[1]["timestamp"], item[0])):
        score = event["score"]
        new_val = score if new_val is None else round(new_val * 0.6 + score * 0.4, 3)
    state[document_id] = new_val
    state["_score_events"] = events_by_document
    state["_score_baselines"] = baselines
    if session_id:
        applied_sessions.append(session_id)
        applied_by_document[document_id] = applied_sessions
        state["_applied_sessions"] = applied_by_document
    state["last_updated"] = _now_iso()
    _write_bank_state_sync(user_id, "mastery", state)
    return new_val


async def update_mastery(user_id: str, document_id: str, current_score: float) -> float:
    """EMA: new = old * 0.6 + current * 0.4。返回新 mastery 值。"""
    if DATABASE_URL:
        result: list[float] = []

        def operation() -> None:
            result.append(
                _update_mastery_sync(user_id, document_id, current_score)
            )

        await _run_store_io(
            lambda: _run_with_postgres_session_archive_lock(
                user_id,
                DATABASE_URL,
                operation,
            ),
            operation_name="update_mastery",
        )
        return result[0]
    return _update_mastery_sync(user_id, document_id, current_score)


async def _read_concept_state_safe(user_id: str) -> dict | None:
    try:
        from services.concept_identity import get_concept_identity_state

        return await get_concept_identity_state(user_id)
    except Exception:
        return None


def _canonicalize_active_weak_points(
    entries: list[dict],
    concept_state: dict | None,
) -> list[tuple[str | None, str]]:
    """Collapse active weak points that share a confirmed same-document concept alias."""
    from services.memory_weak_points import canonicalize_active_weak_points

    return canonicalize_active_weak_points(entries, concept_state)


async def get_weak_points(user_id: str, document_id: str | None = None) -> list[str]:
    """返回薄弱点字符串列表（最新在前）。

    document_id=None → 返回全部文档的薄弱点（兼容未指定文档范围的调用）。
    document_id 给定 → 只返回「该文档」+「无文档标记的 legacy 通用」薄弱点。
    """
    state = await read_bank_state(user_id, "weak_points") or {}
    points = state.get("points", [])
    if document_id is not None:
        # 缺失 document_id 字段的旧条目 e.get() 返回 None，视为「通用」一并返回
        points = [e for e in points if e.get("document_id") in (document_id, None)]
    concept_state = await _read_concept_state_safe(user_id)
    return [point for _, point in _canonicalize_active_weak_points(points, concept_state)]


def _append_weak_points_sync(
    user_id: str,
    new_points: list[str],
    document_id: str | None = None,
    *,
    session_id: str | None = None,
    observed_at: str | None = None,
) -> None:
    """记录本次观察，按会话去重；重复出错刷新近度并保留来源。"""
    state = _read_bank_state_sync(user_id, "weak_points") or {"points": []}
    applied = list(state.get("_applied_sessions") or [])
    if session_id and session_id in applied:
        return
    existing = state.get("points", [])
    resolved_observed_at = observed_at
    if resolved_observed_at is None and session_id:
        source = store.get(_bank_ns(user_id, "session_sources"), session_id)
        resolved_observed_at = source.value.get("timestamp") if source else None
    ts = resolved_observed_at or _now_iso()
    same_doc = [e for e in existing if e.get("document_id") == document_id]
    other_doc = [e for e in existing if e.get("document_id") != document_id]
    by_point = {e["point"]: e for e in same_doc if e.get("point")}
    observations = list(dict.fromkeys(p.strip() for p in new_points if p and p.strip()))
    refreshed = []
    for point in observations:
        previous = by_point.get(point, {})
        if (previous.get("status") == "resolved"
                and previous.get("resolved_at", "") >= ts):
            continue
        by_point.pop(point, None)
        sources = list(previous.get("source_session_ids") or [])
        if session_id:
            sources.append(session_id)
        updated = {
            "point": point,
            "document_id": document_id,
            "first_seen": min(previous.get("first_seen") or previous.get("ts") or ts, ts),
            "last_seen": max(previous.get("last_seen") or previous.get("ts") or ts, ts),
            "ts": max(previous.get("last_seen") or previous.get("ts") or ts, ts),
            "occurrences": previous.get("occurrences", 1 if previous else 0) + 1,
            "source_session_ids": sources,
            "status": "active",
        }
        if previous.get("resolution_session_ids"):
            updated["resolution_session_ids"] = previous["resolution_session_ids"]
        refreshed.append(updated)
    merged = sorted(refreshed + list(by_point.values()),
                    key=lambda entry: entry.get("last_seen") or entry.get("ts", ""),
                    reverse=True)
    state["points"] = merged[:WEAK_POINTS_MAX] + other_doc
    if session_id:
        applied.append(session_id)
        state["_applied_sessions"] = applied
    state["last_updated"] = max(str(state.get("last_updated") or ""), ts)
    _write_bank_state_sync(user_id, "weak_points", state)


async def append_weak_points(user_id: str, new_points: list[str],
                             document_id: str | None = None) -> None:
    if DATABASE_URL:
        await _run_store_io(
            lambda: _run_with_postgres_session_archive_lock(
                user_id,
                DATABASE_URL,
                lambda: _append_weak_points_sync(
                    user_id,
                    new_points,
                    document_id,
                ),
            ),
            operation_name="append_weak_points",
        )
        return
    _append_weak_points_sync(user_id, new_points, document_id)


async def get_prioritized_weak_points(user_id: str, document_id: str | None = None,
                                      limit: int = 10) -> list[str]:
    """按 recency（ts 倒序）加权排序薄弱点，近期错的优先召回（importance/decay 思想）。

    与 get_weak_points 的区别（后者继续保持原有调用语义）：
      - 显式按时间戳倒序，越近期的盲点越靠前（记忆"时间衰减"——老盲点权重低）
      - 截到 limit，供召回/画像卡用（避免一次塞太多薄弱点稀释信号）
    使用零成本的时间近度规则。
    """
    state = await read_bank_state(user_id, "weak_points") or {}
    points = state.get("points", [])
    if document_id is not None:
        points = [e for e in points if e.get("document_id") in (document_id, None)]
    points = sorted(points, key=lambda e: e.get("last_seen") or e.get("ts", ""), reverse=True)
    concept_state = await _read_concept_state_safe(user_id)
    return [point for _, point in _canonicalize_active_weak_points(points, concept_state)][:limit]


async def get_scoped_weak_point_entries(
    user_id: str,
    document_id: str | None = None,
    *,
    global_only: bool = False,
) -> list[dict] | None:
    """Return recency-ordered active weak points with document provenance, counts, and recency.

    Returns ``None`` when the user has no ``weak_points`` bank state at all.
    When ``document_id`` is given, returns that document's active points plus
    unscoped legacy points (tagged ``document`` vs ``legacy``). When
    ``global_only`` is true (and ``document_id`` is None), returns only
    unscoped legacy points so per-document points never leak into global views.
    """
    from services.memory_weak_points import build_scoped_weak_point_entries

    await _maybe_migrate_legacy(user_id)
    state = await read_bank_state(user_id, "weak_points")
    if state is None:
        return None
    points = state.get("points", [])
    concept_state = await _read_concept_state_safe(user_id)
    return build_scoped_weak_point_entries(
        points,
        concept_state,
        document_id=document_id,
        global_only=global_only,
    )


# ═══════════════════════════════════════════════════════════════════════════
# 高层语义 API（episodic banks）
# ═══════════════════════════════════════════════════════════════════════════
def _preserve_session_source_sync(user_id: str, key: str, brief: dict) -> None:
    """原始观察只写一次；工作视图和归档摘要可以引用它。调用方持有用户锁。"""
    namespace = _bank_ns(user_id, "session_sources")
    key = str(brief.get("session_id") or key)
    if store.get(namespace, key) is None:
        store.put(namespace, key, copy.deepcopy(brief))


def _report_sha256(report: GradingReport) -> str:
    payload = json.dumps(report.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _questions_sha256(questions: list[Question] | None) -> str:
    payload = [q.model_dump(mode="json") for q in questions] if questions is not None else None
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _source_error_ids(questions: list[Question] | None) -> dict[str, str]:
    return {
        str(index): question.source.removeprefix(_WRONG_QUESTION_SOURCE_PREFIX)
        for index, question in enumerate(questions or [])
        if question.source.startswith(_WRONG_QUESTION_SOURCE_PREFIX)
    }


def _check_learning_report_sync(
    user_id: str, report: GradingReport, document_id: str,
    questions: list[Question] | None = None,
    *,
    check_questions: bool = False,
    session_origin: str | None = None,
    question_provenance=None,
) -> dict | None:
    """拒绝冲突的会话重放；原件先落地时，派生状态也必须服从该原件。"""
    with _store_access_lock():
        source = store.get(_bank_ns(user_id, "session_sources"), report.session_id)
        if source is None:
            source = store.get(_bank_ns(user_id, "session_briefs"), report.session_id)
        if source is None:
            return None
        value = source.value
        conflict = value.get("document_id") != document_id
        if value.get("report_sha256"):
            conflict |= value["report_sha256"] != _report_sha256(report)
        else:
            # 旧摘要只能核验其仍保留的字段，不能声称验证了已丢失的答案细节。
            conflict |= value.get("correct_rate") != report.score
            conflict |= value.get("total_questions", report.total) != report.total
            if "knowledge_gaps" in value:
                retained_gaps = sorted(gap.strip() for gap in value["knowledge_gaps"] if gap)
                report_gaps = sorted(g.knowledge_gap.strip() for g in report.grades
                                     if not g.is_correct and g.knowledge_gap)
                conflict |= retained_gaps != report_gaps
        if check_questions and value.get("questions_sha256"):
            conflict |= value["questions_sha256"] != _questions_sha256(questions)
        elif (
            check_questions
            and questions is not None
            and "source_error_ids" in value
            and value.get("review_observations_version") is None
        ):
            conflict |= value["source_error_ids"] != _source_error_ids(questions)
        if check_questions and "provenance_sha256" in value:
            expected_prov_sha = (
                question_provenance.provenance_sha256
                if question_provenance is not None
                else None
            )
            conflict |= value.get("provenance_sha256") != expected_prov_sha
        if (
            check_questions
            and "session_origin" in value
            and session_origin is not None
        ):
            conflict |= value.get("session_origin") != session_origin
        if conflict:
            raise MemorySessionConflictError("learning session conflicts with retained evidence")
        return copy.deepcopy(value)


def _append_session_brief_sync(user_id: str, brief: dict) -> None:
    key = brief.get("session_id") or f"sess_{uuid.uuid4().hex[:12]}"
    namespace = _bank_ns(user_id, "session_briefs")
    source_namespace = _bank_ns(user_id, "session_sources")
    with _store_access_lock():
        from services.memory_summaries import (
            apply_session_to_summaries_sync,
            ensure_session_applied_to_summaries_sync,
            finish_session_summary_write_sync,
            prepare_session_summary_write_sync,
        )

        # session_id 是不可变事件键：请求重试不能覆盖归档线程已经读取的值，
        # 否则 archive 写入旧统计后会删除刚覆盖的新值。
        existing = store.get(namespace, key)
        if brief.get("session_id") and existing is not None:
            _preserve_session_source_sync(user_id, key, existing.value)
            ensure_session_applied_to_summaries_sync(user_id, existing.value, has_source=True)
            return
        if brief.get("session_id"):
            # 已归档会话的迟到重试不应重新变成 raw brief 并重复计数。
            archives = _search_all_items(
                namespace,
                event_filter={"type": "archive"},
            )
            if any(key in (item.value.get("session_ids") or []) for item in archives):
                source = store.get(source_namespace, key)
                if source is not None and isinstance(source.value, dict):
                    ensure_session_applied_to_summaries_sync(user_id, source.value, has_source=True)
                return
        source = store.get(source_namespace, key)
        stored_brief = copy.deepcopy(source.value if source else brief)
        stored_brief.setdefault("timestamp", _now_iso())
        write_token = prepare_session_summary_write_sync(user_id, stored_brief)
        _preserve_session_source_sync(user_id, key, stored_brief)
        store.put(namespace, key, stored_brief)
        write_token = finish_session_summary_write_sync(user_id, stored_brief, write_token)
        apply_session_to_summaries_sync(
            user_id,
            stored_brief,
            has_source=True,
            write_token=write_token,
        )


async def append_session_brief(user_id: str, brief: dict) -> None:
    if DATABASE_URL:
        # 与归档共用同一个跨进程锁，使“查重→写入”和“扫描→归档→删除”
        # 不会在多个 worker 间交错。阻塞的 psycopg 调用在线程中执行，不冻结
        # FastAPI 事件循环；上层 commit_learning_memory 会在请求取消时等待提交收尾。
        await _run_store_io(
            lambda: _run_with_postgres_session_archive_lock(
                user_id,
                DATABASE_URL,
                lambda: _append_session_brief_sync(user_id, brief),
            ),
            operation_name="append_session_brief",
        )
        return
    _append_session_brief_sync(user_id, brief)


def _append_error_sync(user_id: str, error: dict) -> None:
    key = error.get("error_id") or f"err_{uuid.uuid4().hex[:12]}"
    namespace = _bank_ns(user_id, "error_log")
    with _store_access_lock():
        # error_id identifies the original mistake. Retries and later failed
        # practice attempts must not rewrite that event, especially after a
        # successful practice has added the monotonic resolution fields.
        if store.get(namespace, key) is not None:
            return
        payload = {**copy.deepcopy(error), "error_id": key}
        payload.setdefault("timestamp", _now_iso())
        store.put(namespace, key, payload)


async def append_error(user_id: str, error: dict) -> None:
    if DATABASE_URL:
        await _run_store_io(
            lambda: _run_with_postgres_session_archive_lock(
                user_id,
                DATABASE_URL,
                lambda: _append_error_sync(user_id, error),
            ),
            operation_name="append_error",
        )
        return
    _append_error_sync(user_id, error)


def _resolve_error_sync(
    user_id: str,
    error_id: str,
    resolved_session_id: str,
    *,
    expected_document_id: str | None = None,
) -> bool:
    namespace = _bank_ns(user_id, "error_log")
    with _store_access_lock():
        item = store.get(namespace, error_id)
        if item is None:
            return False
        if (
            expected_document_id is not None
            and item.value.get("document_id") != expected_document_id
        ):
            return False
        payload = copy.deepcopy(item.value)
        resolution_source = store.get(
            _bank_ns(user_id, "session_sources"), resolved_session_id,
        )
        resolution_time = resolution_source.value.get("timestamp") if resolution_source else None
        if not resolution_time and payload.get("resolved_session_id") == resolved_session_id:
            resolution_time = payload.get("resolved_at")
        resolution_time = resolution_time or _now_iso()
        changed_error = False
        if not payload.get("resolved_at"):
            payload.update(
                resolved_at=resolution_time,
                resolved_session_id=resolved_session_id,
            )
            changed_error = True
        if resolution_time > (payload.get("last_resolved_at") or ""):
            payload.update(last_resolved_at=resolution_time,
                           last_resolved_session_id=resolved_session_id)
            changed_error = True
        if changed_error:
            store.put(namespace, error_id, payload)
        # 重试仍修复薄弱点投影：上次可能在 error_log 写入后中断。
        point = (payload.get("knowledge_gap") or "").strip()
        document_id = payload.get("document_id")
        if point:
            from services.concept_identity import (
                equivalent_point_names,
                get_concept_identity_state_sync,
            )

            concept_state = get_concept_identity_state_sync(user_id)
            equiv_names = equivalent_point_names(
                concept_state, document_id=document_id, point=point,
            )
            doc_errors = _search_all_items(
                namespace, event_filter={"document_id": document_id},
            )
            unresolved_exact = any(
                not item.value.get("resolved_at")
                and (item.value.get("knowledge_gap") or "").strip() == point
                for item in doc_errors
            )
            unresolved_group = any(
                not item.value.get("resolved_at")
                and (item.value.get("knowledge_gap") or "").strip() in equiv_names
                for item in doc_errors
            )
            target_points = (
                equiv_names
                if not unresolved_group
                else ({point} if not unresolved_exact else set())
            )
            if target_points:
                state = _read_bank_state_sync(user_id, "weak_points") or {}
                changed = False
                for entry in state.get("points", []):
                    resolutions = list(entry.get("resolution_session_ids") or [])
                    if (entry.get("document_id") == document_id
                            and entry.get("point") in target_points
                            and entry.get("status") != "resolved"
                            and resolved_session_id not in resolutions
                            and (not resolution_time
                                 or (entry.get("last_seen") or entry.get("ts") or "")
                                 <= resolution_time)):
                        resolutions.append(resolved_session_id)
                        entry.update(
                            status="resolved",
                            resolved_at=resolution_time or _now_iso(),
                            resolved_session_id=resolved_session_id,
                            resolved_error_id=error_id,
                            resolution_session_ids=resolutions,
                        )
                        changed = True
                if changed:
                    state["last_updated"] = _now_iso()
                    _write_bank_state_sync(user_id, "weak_points", state)
    return True


async def resolve_error(
    user_id: str,
    error_id: str,
    resolved_session_id: str,
    *,
    expected_document_id: str | None = None,
) -> bool:
    """把重练答对的错题标为已解决，同时保留原始事件供审计。"""
    if DATABASE_URL:
        result: list[bool] = []

        def operation() -> None:
            result.append(
                _resolve_error_sync(
                    user_id,
                    error_id,
                    resolved_session_id,
                    expected_document_id=expected_document_id,
                )
            )

        await _run_store_io(
            lambda: _run_with_postgres_session_archive_lock(
                user_id,
                DATABASE_URL,
                operation,
            ),
            operation_name="resolve_error",
        )
        return result[0]
    return _resolve_error_sync(
        user_id,
        error_id,
        resolved_session_id,
        expected_document_id=expected_document_id,
    )


async def append_decision(user_id: str, decision: dict) -> None:
    """Adapt/Critic 决策记录。formatted: {agent: str, decision: str, rationale: str, ...}"""
    key = decision.get("decision_id") or f"dec_{uuid.uuid4().hex[:12]}"
    await append_bank_event(user_id, "decision_log", key, decision)


async def list_errors(user_id: str, document_id: str | None = None, limit: int = 50) -> list[dict]:
    """未解决错题：在存储层按文档过滤，分页读取后再按时间排序。"""
    if limit <= 0:
        return []

    event_filter = {"document_id": document_id} if document_id is not None else None
    results = await _run_store_io(
        lambda: _search_all_items(
            _bank_ns(user_id, "error_log"),
            event_filter=event_filter,
            batch_size=max(100, limit),
        ),
        operation_name="list_errors",
    )
    items = [
        {
            **copy.deepcopy(result.value),
            # 升级前 payload 没有 error_id；注入真实 store key 才能在
            # 重练答对时回写同一条记录，而不是生成无法解析的展示 ID。
            "error_id": result.value.get("error_id") or result.key,
        }
        for result in results
        if not result.value.get("resolved_at")
    ]

    items.sort(
        key=lambda item: item.get("timestamp", item.get("date", "")),
        reverse=True,
    )
    return items[:limit]


# ═══════════════════════════════════════════════════════════════════════════
# 兼容 API：内部委托到语义 bank
# ═══════════════════════════════════════════════════════════════════════════
def _maybe_migrate_legacy_sync(user_id: str) -> None:
    """将 legacy profile / sessions 命名空间幂等迁移到语义 bank，使用独立完成标记。"""
    from services.memory_summaries import invalidate_summaries_for_migration_sync

    migration_ns = _bank_ns(user_id, "legacy_migration")
    with _store_access_lock():
        # 快速路径：仅信任独立迁移完成标记，不以派生缓存（如全局摘要）代替迁移凭证。
        marker = store.get(migration_ns, "current")
        if (
            marker is not None
            and isinstance(marker.value, dict)
            and marker.value.get("status") == "done"
        ):
            return

        # 1. legacy profile → mastery + weak_points（按字段幂等补齐，支持半迁移恢复）
        legacy_profile = store.get(("users", user_id, "profile"), "profile")
        if legacy_profile and isinstance(legacy_profile.value, dict) and legacy_profile.value:
            v = legacy_profile.value
            if v.get("topic_mastery"):
                existing_mastery = _read_bank_state_sync(user_id, "mastery")
                if existing_mastery is None:
                    _write_bank_state_sync(
                        user_id,
                        "mastery",
                        {
                            **v["topic_mastery"],
                            "last_updated": v.get("last_updated", _now_iso()),
                        },
                    )
                else:
                    changed = False
                    for doc_key, val in v["topic_mastery"].items():
                        if doc_key not in existing_mastery:
                            existing_mastery[doc_key] = val
                            changed = True
                    if changed:
                        existing_mastery.setdefault(
                            "last_updated", v.get("last_updated", _now_iso())
                        )
                        _write_bank_state_sync(user_id, "mastery", existing_mastery)
            if v.get("weak_points"):
                existing_wp = _read_bank_state_sync(user_id, "weak_points")
                ts = _now_iso()
                if existing_wp is None:
                    _write_bank_state_sync(
                        user_id,
                        "weak_points",
                        {
                            "points": [{"point": p, "ts": ts} for p in v["weak_points"]],
                            "last_updated": ts,
                        },
                    )
                else:
                    points = list(existing_wp.get("points") or [])
                    existing_names = {
                        e.get("point")
                        for e in points
                        if isinstance(e, dict) and e.get("point")
                    }
                    added = [
                        {"point": p, "ts": ts}
                        for p in v["weak_points"]
                        if p and p not in existing_names
                    ]
                    if added:
                        existing_wp["points"] = points + added
                        existing_wp["last_updated"] = existing_wp.get("last_updated") or ts
                        _write_bank_state_sync(user_id, "weak_points", existing_wp)

        # 2. legacy sessions → session_briefs（按 key/session_id 幂等迁移）
        legacy_sessions = _search_all_items(("users", user_id, "sessions"))
        affected_docs: set[str] = set()
        for r in legacy_sessions:
            val = r.value if isinstance(r.value, dict) else {}
            sid = str(val.get("session_id") or r.key)
            doc_id = val.get("document_id")
            if isinstance(doc_id, str) and doc_id:
                affected_docs.add(doc_id)
            if (
                store.get(_bank_ns(user_id, "session_briefs"), r.key) is None
                and store.get(_bank_ns(user_id, "session_sources"), sid) is None
            ):
                store.put(_bank_ns(user_id, "session_briefs"), r.key, copy.deepcopy(r.value))

        # 若存在旧会话，令此前可能产生的空摘要或旧摘要失效，确保下次读取重建。
        if legacy_sessions:
            invalidate_summaries_for_migration_sync(user_id, affected_docs)

        store.put(
            migration_ns,
            "current",
            {
                "version": 1,
                "status": "done",
                "migrated_profile": bool(legacy_profile and legacy_profile.value),
                "migrated_sessions": len(legacy_sessions),
                "completed_at": _now_iso(),
            },
        )


async def _maybe_migrate_legacy(user_id: str) -> None:
    if DATABASE_URL:
        await _run_store_io(
            lambda: _run_with_postgres_session_archive_lock(
                user_id,
                DATABASE_URL,
                lambda: _maybe_migrate_legacy_sync(user_id),
            ),
            operation_name="migrate_legacy_memory",
        )
        return
    _maybe_migrate_legacy_sync(user_id)


def _count_sessions(results: list) -> int:
    """按真实会话数统计；archive 物理上是一条，但代表多次会话。"""
    session_ids: set[str] = set()
    legacy_archive_count = 0
    for result in results:
        value = result.value
        if value.get("type") == "archive":
            archived_ids = value.get("session_ids")
            if archived_ids:
                session_ids.update(str(item) for item in archived_ids)
            else:
                count = value.get("session_count", 0)
                if isinstance(count, int) and not isinstance(count, bool):
                    legacy_archive_count += max(count, 0)
            continue
        session_ids.add(str(value.get("session_id") or result.key))
    return len(session_ids) + legacy_archive_count


def _average_session_score(results: list) -> float | None:
    """按归档所代表的会话数加权，且忽略 crash-window 的 raw 重复项。"""
    seen_ids: set[str] = set()
    weighted_score = 0.0
    scored_count = 0

    archives = sorted(
        (result for result in results if result.value.get("type") == "archive"),
        key=lambda result: result.key,
    )
    for result in archives:
        value = result.value
        rate = value.get("avg_correct_rate")
        if not isinstance(rate, (int, float)) or isinstance(rate, bool):
            continue
        archived_ids = [str(item) for item in (value.get("session_ids") or [])]
        if archived_ids:
            new_ids = [item for item in archived_ids if item not in seen_ids]
            seen_ids.update(archived_ids)
            weight = len(new_ids)
        else:
            count = value.get("session_count", 0)
            weight = count if isinstance(count, int) and not isinstance(count, bool) else 0
        weighted_score += float(rate) * max(weight, 0)
        scored_count += max(weight, 0)

    for result in results:
        value = result.value
        if value.get("type") == "archive":
            continue
        session_id = str(value.get("session_id") or result.key)
        if session_id in seen_ids:
            continue
        rate = value.get("correct_rate")
        if isinstance(rate, (int, float)) and not isinstance(rate, bool):
            weighted_score += float(rate)
            scored_count += 1
        seen_ids.add(session_id)

    return round(weighted_score / scored_count, 3) if scored_count else None


def _brief_sort_key(brief: dict) -> tuple[str, str, str]:
    timestamp = brief.get("timestamp") or ""
    return (brief.get("date") or timestamp[:10], timestamp,
            str(brief.get("session_id") or ""))


def _get_session_briefs_sync(user_id: str, document_id: str | None = None) -> list[dict]:
    """按来源 ID 合并原件与尚未归档的旧记录，不从旧统计摘要编造细节。"""
    with _store_access_lock():
        sources = _search_all_items(_bank_ns(user_id, "session_sources"))
        working = _search_all_items(_bank_ns(user_id, "session_briefs"))
        by_id = {}
        for item in working + sources:
            value = item.value
            if value.get("type") == "archive":
                continue
            if document_id is not None and value.get("document_id") != document_id:
                continue
            by_id[str(value.get("session_id") or item.key)] = copy.deepcopy(value)
    return sorted(by_id.values(), key=_brief_sort_key, reverse=True)


async def get_session_briefs(
    user_id: str, document_id: str | None = None, limit: int = 200,
) -> list[dict]:
    """召回有原始依据的单次学习记录，包括新归档引用的原件。"""
    await _maybe_migrate_legacy(user_id)
    items = await _run_store_io(
        lambda: _get_session_briefs_sync(user_id, document_id),
        operation_name="get_session_briefs",
    )
    return items[:max(0, limit)]


async def get_user_session_count(user_id: str, document_id: str | None = None) -> int:
    """全局计数包含旧归档；文档计数只统计仍有原始依据的记录。

    优先读取有界可重建摘要（命中时 0 次全历史扫描），摘要异常时回退原始证据。
    """
    from services.memory_summaries import (
        get_or_rebuild_doc_summary,
        get_or_rebuild_global_summary,
    )

    await _maybe_migrate_legacy(user_id)
    if document_id is not None:
        try:
            doc_summary = await get_or_rebuild_doc_summary(user_id, document_id)
            return int(doc_summary.get("session_count", 0))
        except Exception as exc:
            logger.warning(
                "[memory] doc summary read failed; falling back to raw scan error_type=%s",
                type(exc).__name__,
            )
            return await _run_store_io(
                lambda: len(_get_session_briefs_sync(user_id, document_id)),
                operation_name="get_document_session_count",
            )
    try:
        global_summary = await get_or_rebuild_global_summary(user_id)
        return int(global_summary.get("total_sessions", 0))
    except Exception as exc:
        logger.warning(
            "[memory] global summary read failed; falling back to raw scan error_type=%s",
            type(exc).__name__,
        )
        return await _run_store_io(
            lambda: _count_sessions(
                _search_all_items(_bank_ns(user_id, "session_briefs"))
                + _search_all_items(_bank_ns(user_id, "session_sources"))
            ),
            operation_name="get_user_session_count",
        )


async def get_user_profile(user_id: str) -> dict | None:
    """兼容 API：聚合 preferences + mastery + weak_points + session count。"""
    from services.memory_summaries import get_or_rebuild_global_summary

    await _maybe_migrate_legacy(user_id)

    prefs = await get_preferences(user_id)
    mastery_state = (await read_bank_state(user_id, "mastery") or {}).copy()
    mastery_state.pop("last_updated", None)
    mastery_state.pop("_applied_sessions", None)
    mastery_state.pop("_score_events", None)
    mastery_state.pop("_score_baselines", None)
    wp = await get_weak_points(user_id)
    try:
        global_summary = await get_or_rebuild_global_summary(user_id)
        session_count = int(global_summary.get("total_sessions", 0))
        average_correct_rate = global_summary.get("average_correct_rate")
    except Exception as exc:
        logger.warning(
            "[memory] profile summary read failed; falling back to raw scan error_type=%s",
            type(exc).__name__,
        )
        session_results = await _run_store_io(
            lambda: (_search_all_items(_bank_ns(user_id, "session_briefs"))
                     + _search_all_items(_bank_ns(user_id, "session_sources"))),
            operation_name="get_user_profile_sessions",
        )
        session_count = _count_sessions(session_results)
        average_correct_rate = _average_session_score(session_results)

    if not (prefs or mastery_state or wp or session_count):
        return None

    return {
        "user_id": user_id,
        "topic_mastery": mastery_state,
        "weak_points": wp,
        "total_sessions": session_count,
        "average_correct_rate": average_correct_rate,
        "preferences": prefs,
        "last_updated": prefs.get("last_updated") or _now_iso(),
    }


async def get_user_sessions(user_id: str) -> list[dict]:
    """兼容 API：从 session_briefs bank 读取，按日期倒序。"""
    await _maybe_migrate_legacy(user_id)
    results = await _run_store_io(
        lambda: (_search_all_items(_bank_ns(user_id, "session_briefs"))
                 + _search_all_items(_bank_ns(user_id, "session_sources"))),
        operation_name="get_user_sessions",
    )
    archived_ids = {
        str(session_id)
        for result in results
        if result.value.get("type") == "archive"
        for session_id in (result.value.get("session_ids") or [])
    }
    archives = [copy.deepcopy(result.value) for result in results
                if result.value.get("type") == "archive"]
    raw = {
        str(result.value.get("session_id") or result.key): copy.deepcopy(result.value)
        for result in results if result.value.get("type") != "archive"
        and str(result.value.get("session_id") or result.key) not in archived_ids
    }
    items = archives + list(raw.values())
    items.sort(key=_brief_sort_key, reverse=True)
    return items[:200]


def _verify_session_provenance_sync(
    user_id: str,
    document_id: str,
    session_origin: str,
    questions: list[Question] | None,
    question_provenance,
) -> tuple[object, dict[str, str], dict[str, dict]]:
    """Verify server-side wrong-question/concept provenance against error_log.

    Model-authored ``Question.source`` prefixes are NEVER trusted on standard
    sessions. On server-marked ``wrong_question`` sessions, every referenced
    source error must belong to the same user and document in ``error_log``.
    """
    verified_source_error_ids: dict[str, str] = {}
    verified_errors_by_id: dict[str, dict] = {}
    effective_provenance = question_provenance

    with _store_access_lock():
        error_ns = _bank_ns(user_id, "error_log")
        if session_origin == "wrong_question":
            if (
                question_provenance is not None
                and question_provenance.subject == user_id
                and question_provenance.document_id == document_id
                and question_provenance.origin == "wrong_question"
            ):
                for entry in question_provenance.entries:
                    if entry.kind != "wrong_question" or not entry.source_error_id:
                        continue
                    if questions is not None and not (0 <= entry.question_index < len(questions)):
                        continue
                    err_item = store.get(error_ns, entry.source_error_id)
                    if err_item is None or err_item.value.get("document_id") != document_id:
                        continue
                    verified_source_error_ids[str(entry.question_index)] = entry.source_error_id
                    verified_errors_by_id[entry.source_error_id] = copy.deepcopy(err_item.value)
            elif question_provenance is None and questions is not None:
                # Backward-compatible path for in-flight pre-Stage-C server-marked
                # wrong_question sessions: still require matching error_log ownership,
                # document_id, and question/answer identity.
                from models.session import QuestionProvenanceEntry, QuestionProvenanceSidecar

                inferred_entries = []
                for idx, question in enumerate(questions):
                    if not question.source.startswith(_WRONG_QUESTION_SOURCE_PREFIX):
                        continue
                    err_id = question.source.removeprefix(_WRONG_QUESTION_SOURCE_PREFIX).strip()
                    if not err_id:
                        continue
                    err_item = store.get(error_ns, err_id)
                    if (
                        err_item is None
                        or err_item.value.get("document_id") != document_id
                        or err_item.value.get("question") != question.question
                        or err_item.value.get("correct_answer") != question.answer
                    ):
                        continue
                    verified_source_error_ids[str(idx)] = err_id
                    verified_errors_by_id[err_id] = copy.deepcopy(err_item.value)
                    inferred_entries.append(
                        QuestionProvenanceEntry(
                            question_index=idx,
                            kind="wrong_question",
                            source_error_id=err_id,
                        )
                    )
                if inferred_entries:
                    effective_provenance = QuestionProvenanceSidecar.build(
                        subject=user_id,
                        document_id=document_id,
                        origin="wrong_question",
                        entries=inferred_entries,
                    )
    return effective_provenance, verified_source_error_ids, verified_errors_by_id


def _legacy_error_already_resolved_by_session_sync(
    user_id: str,
    error_id: str,
    document_id: str,
    session_id: str,
) -> bool:
    with _store_access_lock():
        item = store.get(_bank_ns(user_id, "error_log"), error_id)
        if item is None or item.value.get("document_id") != document_id:
            return False
        return (
            item.value.get("resolved_session_id") == session_id
            or item.value.get("last_resolved_session_id") == session_id
        )


async def write_episodic_memory(
    user_id: str,
    report: GradingReport,
    document_id: str,
    questions: list[Question] | None = None,
    *,
    session_origin: str = "standard",
    question_provenance=None,
) -> None:
    """兼容 API：写入 session_briefs（聚合摘要）+ error_log（每错题单条）。"""
    from services.srs import REVIEW_RULE_VERSION, build_session_review_observations

    if session_origin not in {"standard", "wrong_question"}:
        raise ValueError(f"unsupported session_origin: {session_origin!r}")

    observed_at = _now_iso()
    review_date = observed_at[:10] if len(observed_at) >= 10 else date.today().isoformat()
    effective_provenance, verified_source_error_ids, verified_errors_by_id = await _run_store_io(
        lambda: _verify_session_provenance_sync(
            user_id,
            document_id,
            session_origin,
            questions,
            question_provenance,
        ),
        operation_name="verify_session_provenance",
    )
    review_observations, unprovable_count = build_session_review_observations(
        user_id=user_id,
        document_id=document_id,
        session_origin=session_origin,
        report=report,
        questions=questions,
        question_provenance=effective_provenance,
        verified_errors_by_id=verified_errors_by_id,
        observed_at=observed_at,
        review_date=review_date,
    )
    if unprovable_count:
        logger.info(
            "[memory] skipped unprovable review attributions: session_id=%s count=%d",
            report.session_id,
            unprovable_count,
        )

    knowledge_gaps = [g.knowledge_gap for g in report.grades
                      if not g.is_correct and g.knowledge_gap]
    await append_session_brief(user_id, {
        "session_id": report.session_id,
        "document_id": document_id,
        "date": review_date,
        "timestamp": observed_at,
        "correct_rate": report.score,
        "total_questions": report.total,
        "knowledge_gaps": knowledge_gaps,
        "report_sha256": _report_sha256(report),
        "questions_sha256": _questions_sha256(questions),
        "source_error_ids": verified_source_error_ids,
        "session_origin": session_origin,
        "provenance_sha256": (
            question_provenance.provenance_sha256
            if question_provenance is not None
            else None
        ),
        "review_observations_version": REVIEW_RULE_VERSION,
        "review_date": review_date,
        "review_observations": review_observations,
        "unprovable_attribution_count": unprovable_count,
        "question_type": (
            questions[0].type if questions and len({q.type for q in questions}) == 1 else None
        ),
    })
    try:
        retained_source = await _run_store_io(
            lambda: _check_learning_report_sync(
                user_id,
                report,
                document_id,
                questions,
                check_questions=True,
                session_origin=session_origin,
                question_provenance=question_provenance,
            ),
            operation_name="check_episodic_report",
        )
    except MemorySessionConflictError:
        # 兼容的 episodic-only API 对已有 session 是 no-op，不能处理重放的新正文。
        # 公共提交和 semantic API 会拒绝该冲突，阻止产生矛盾画像。
        return

    is_stage_c_source = bool(
        retained_source and retained_source.get("review_observations_version") is not None
    )
    retained_error_ids = (retained_source or {}).get("source_error_ids") or {}

    # 每个错题单独入 error_log（便于错题本 / 间隔重复）
    for g in report.grades:
        question = (
            questions[g.index]
            if questions is not None and 0 <= g.index < len(questions)
            else None
        )
        source_error_id = retained_error_ids.get(str(g.index))

        if g.is_correct:
            if source_error_id:
                if not is_stage_c_source:
                    # Legacy retained session without Stage-C provenance: preserve
                    # historical conclusions, do not add new unprovable resolutions.
                    already_resolved = await _run_store_io(
                        lambda eid=source_error_id: _legacy_error_already_resolved_by_session_sync(
                            user_id, eid, document_id, report.session_id
                        ),
                        operation_name="check_legacy_error_resolution",
                    )
                    if not already_resolved:
                        continue
                resolved = await resolve_error(
                    user_id,
                    source_error_id,
                    report.session_id,
                    expected_document_id=document_id,
                )
                if not resolved:
                    logger.warning(
                        "重练已答对，但源错题不存在或归属不匹配: user=%s error_id=%s",
                        user_id,
                        source_error_id,
                    )
            continue

        await append_error(user_id, {
            # error_id 对应原始错题事件：报告重试与重练仍答错都保持同一条，
            # 只有答对后的 resolve_error 会单调追加解决状态。
            "error_id": source_error_id or f"{report.session_id}:{g.index}",
            "session_id": report.session_id,
            "question_index": g.index,
            "document_id": document_id,
            "question": g.question,
            "options": question.options if question else None,
            "question_type": question.type if question else "short_answer",
            "user_answer": g.user_answer,
            "correct_answer": g.correct_answer,
            "explanation": (
                question.explanation
                if question
                else (g.ai_feedback or g.knowledge_gap or "")
            ),
            "knowledge_gap": g.knowledge_gap,
            "source_error_id": source_error_id,
        })

TOOL_GRADE_EVENT_DIGEST_VERSION = 2


def _tool_grade_event_digest_v1(
    user_id: str,
    document_id: str,
    score: float,
    gaps: list[str],
    grade_digest: str,
) -> str:
    canonical = json.dumps(
        {
            "user_id": user_id,
            "document_id": document_id,
            "score": round(float(score), 3),
            "gaps": [str(g).strip() for g in gaps if g and str(g).strip()],
            "grade_digest": grade_digest,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _tool_grade_event_digest(
    user_id: str,
    document_id: str,
    score: float,
    gaps: list[str],
    grade_digest: str,
    *,
    event_id: str | None = None,
    observed_at: str | None = None,
    logical_session_id: str | None = None,
    grade_call_id: str | None = None,
    version: int = TOOL_GRADE_EVENT_DIGEST_VERSION,
) -> str:
    if version == 1:
        return _tool_grade_event_digest_v1(
            user_id,
            document_id,
            score,
            gaps,
            grade_digest,
        )
    if isinstance(version, bool) or version != TOOL_GRADE_EVENT_DIGEST_VERSION:
        raise ValueError(f"unsupported tool grade event digest version: {version!r}")
    canonical = json.dumps(
        {
            "version": TOOL_GRADE_EVENT_DIGEST_VERSION,
            "event_id": event_id,
            "user_id": user_id,
            "document_id": document_id,
            "logical_session_id": logical_session_id,
            "grade_call_id": grade_call_id,
            "observed_at": observed_at,
            "score": round(float(score), 3),
            "gaps": [str(g).strip() for g in gaps if g and str(g).strip()],
            "grade_digest": grade_digest,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _tool_grade_event_conflicts_with_existing(
    existing: dict,
    *,
    event_id: str,
    user_id: str,
    document_id: str,
    normalized_score: float,
    cleaned_gaps: list[str],
    grade_digest: str,
    observed_at: str,
    logical_session_id: str,
    grade_call_id: str,
    payload_digest_v2: str,
) -> bool:
    """Validate immutable single-question provenance against retained v2 or legacy v1 events."""
    if (
        existing.get("user_id") != user_id
        or existing.get("document_id") != document_id
        or existing.get("event_id") not in (None, event_id)
    ):
        return True
    if "grade_digest" in existing and existing.get("grade_digest") != grade_digest:
        return True

    raw_version = existing.get("payload_digest_version")
    if raw_version is None or (not isinstance(raw_version, bool) and raw_version == 1):
        # Legacy v1 event: check v1 digest plus every retained provenance field.
        v1_digest = _tool_grade_event_digest_v1(
            user_id,
            document_id,
            normalized_score,
            cleaned_gaps,
            grade_digest,
        )
        if existing.get("payload_digest") != v1_digest:
            return True
        for field_name, incoming_value in (
            ("logical_session_id", logical_session_id),
            ("grade_call_id", grade_call_id),
            ("observed_at", observed_at),
        ):
            stored_value = existing.get(field_name)
            if stored_value is not None and stored_value != incoming_value:
                return True
        return False

    if isinstance(raw_version, bool) or raw_version != TOOL_GRADE_EVENT_DIGEST_VERSION:
        return True

    return (
        existing.get("payload_digest") != payload_digest_v2
        or existing.get("logical_session_id") != logical_session_id
        or existing.get("grade_call_id") != grade_call_id
        or existing.get("observed_at") != observed_at
    )


def _apply_tool_grade_event_record_sync(user_id: str, record: dict) -> dict:
    """Apply one persisted pending tool_grade_event record idempotently inside the user lock."""
    event_id = str(record["event_id"])
    document_id = str(record["document_id"])
    score = float(record["score"])
    gaps = list(record.get("gaps") or [])
    observed_at = str(record["observed_at"])

    mastery = _update_mastery_sync(
        user_id,
        document_id,
        score,
        session_id=event_id,
        observed_at=observed_at,
    )
    if gaps:
        _append_weak_points_sync(
            user_id,
            gaps,
            document_id,
            session_id=event_id,
            observed_at=observed_at,
        )
    response = {
        "user_id": user_id,
        "document_id": document_id,
        "score": round(float(score), 3),
        "mastery": mastery,
        "weak_points_added": gaps,
        "mode": "memory_bank_update",
        "event_id": event_id,
    }
    completed = {
        **copy.deepcopy(record),
        "status": "complete",
        "response": copy.deepcopy(response),
        "completed_at": _now_iso(),
    }
    store.put(_bank_ns(user_id, TOOL_GRADE_EVENTS_BANK), event_id, completed)
    return response


def _repair_pending_tool_grade_events_sync(
    user_id: str,
    *,
    skip_event_id: str | None = None,
) -> int:
    """Repair any pending single-question grade events for this user using stored immutable payloads."""
    namespace = _bank_ns(user_id, TOOL_GRADE_EVENTS_BANK)
    items = _search_all_items(namespace, event_filter={"status": "pending"})
    pending = [
        item.value
        for item in items
        if isinstance(item.value, dict)
        and item.value.get("status") == "pending"
        and item.key != skip_event_id
    ]
    if not pending:
        return 0
    pending.sort(
        key=lambda rec: (str(rec.get("observed_at") or ""), str(rec.get("event_id") or ""))
    )
    repaired = 0
    for record in pending:
        _apply_tool_grade_event_record_sync(user_id, record)
        repaired += 1
    return repaired


def _commit_tool_grade_event_sync(
    *,
    user_id: str,
    document_id: str,
    score: float,
    gaps: list[str],
    event_id: str,
    grade_digest: str,
    observed_at: str,
    logical_session_id: str,
    grade_call_id: str,
) -> dict:
    if not isinstance(event_id, str) or not event_id.startswith(TOOL_GRADE_EVENT_PREFIX):
        raise ValueError("tool grade event_id must carry the tge_ prefix")
    if not isinstance(observed_at, str) or not observed_at.strip():
        raise ValueError("tool grade event requires an initial observed_at timestamp")
    if not isinstance(logical_session_id, str):
        raise ValueError("tool grade event requires a logical_session_id string")
    if not isinstance(grade_call_id, str):
        raise ValueError("tool grade event requires a grade_call_id string")
    if not isinstance(grade_digest, str):
        raise ValueError("tool grade event requires a grade_digest string")

    cleaned_gaps = [str(g).strip() for g in gaps if g and str(g).strip()]
    normalized_score = 0.0 if float(score) == 0 else float(score)
    payload_digest = _tool_grade_event_digest(
        user_id,
        document_id,
        normalized_score,
        cleaned_gaps,
        grade_digest,
        event_id=event_id,
        observed_at=observed_at,
        logical_session_id=logical_session_id,
        grade_call_id=grade_call_id,
        version=TOOL_GRADE_EVENT_DIGEST_VERSION,
    )
    namespace = _bank_ns(user_id, TOOL_GRADE_EVENTS_BANK)

    with _store_access_lock():
        existing_item = store.get(namespace, event_id)
        if existing_item is not None:
            existing = copy.deepcopy(existing_item.value)
            if _tool_grade_event_conflicts_with_existing(
                existing,
                event_id=event_id,
                user_id=user_id,
                document_id=document_id,
                normalized_score=normalized_score,
                cleaned_gaps=cleaned_gaps,
                grade_digest=grade_digest,
                observed_at=observed_at,
                logical_session_id=logical_session_id,
                grade_call_id=grade_call_id,
                payload_digest_v2=payload_digest,
            ):
                raise MemorySessionConflictError(
                    "tool grade event conflicts with retained event payload"
                )
            if existing.get("status") == "complete" and isinstance(
                existing.get("response"), dict
            ):
                return copy.deepcopy(existing["response"])
            _repair_pending_tool_grade_events_sync(user_id, skip_event_id=event_id)
            return _apply_tool_grade_event_record_sync(user_id, existing)

        # Repair any earlier pending events before admitting a new write; if
        # repair fails, fail closed so new conflicting writes cannot advance.
        _repair_pending_tool_grade_events_sync(user_id, skip_event_id=event_id)

        pending_record = {
            "event_id": event_id,
            "user_id": user_id,
            "document_id": document_id,
            "logical_session_id": logical_session_id,
            "grade_call_id": grade_call_id,
            "score": round(normalized_score, 3),
            "gaps": cleaned_gaps,
            "grade_digest": grade_digest,
            "payload_digest_version": TOOL_GRADE_EVENT_DIGEST_VERSION,
            "payload_digest": payload_digest,
            "observed_at": observed_at,
            "status": "pending",
            "response": None,
        }
        store.put(namespace, event_id, pending_record)
        return _apply_tool_grade_event_record_sync(user_id, pending_record)


async def commit_tool_grade_event(
    *,
    user_id: str,
    document_id: str,
    score: float,
    gaps: list[str],
    event_id: str,
    grade_digest: str,
    observed_at: str,
    logical_session_id: str,
    grade_call_id: str,
    persist_fn: Callable[[], Awaitable[bool]] | None = None,
) -> dict:
    """Commit one single-question tool grade event with provenance, idempotency, and B1 durability."""
    if not isinstance(event_id, str) or not event_id.startswith(TOOL_GRADE_EVENT_PREFIX):
        raise ValueError("tool grade event_id must carry the tge_ prefix")
    if not isinstance(observed_at, str) or not observed_at.strip():
        raise ValueError("tool grade event requires an initial observed_at timestamp")
    if not isinstance(logical_session_id, str):
        raise ValueError("tool grade event requires a logical_session_id string")
    if not isinstance(grade_call_id, str):
        raise ValueError("tool grade event requires a grade_call_id string")
    if not isinstance(grade_digest, str):
        raise ValueError("tool grade event requires a grade_digest string")

    cleaned_gaps = [str(g).strip() for g in gaps if g and str(g).strip()]
    normalized_score = 0.0 if float(score) == 0 else float(score)
    pending_spec = {
        "kind": "tool_grade_event",
        "commit_id": event_id,
        "user_id": user_id,
        "document_id": document_id,
        "event_id": event_id,
        "score": round(normalized_score, 3),
        "gaps": cleaned_gaps,
        "grade_digest": grade_digest,
        "observed_at": observed_at,
        "logical_session_id": logical_session_id,
        "grade_call_id": grade_call_id,
        "started_at": _now_iso(),
    }

    async with track_memory_commit(pending_spec=pending_spec) as commit_token:
        _mark_memory_commit_mutating(commit_token, True)
        try:
            if DATABASE_URL:
                result: list[dict] = []

                def operation() -> None:
                    result.append(
                        _commit_tool_grade_event_sync(
                            user_id=user_id,
                            document_id=document_id,
                            score=score,
                            gaps=gaps,
                            event_id=event_id,
                            grade_digest=grade_digest,
                            observed_at=observed_at,
                            logical_session_id=logical_session_id,
                            grade_call_id=grade_call_id,
                        )
                    )

                await _run_store_io(
                    lambda: _run_with_postgres_session_archive_lock(
                        user_id,
                        DATABASE_URL,
                        operation,
                    ),
                    operation_name="commit_tool_grade_event",
                )
                response = result[0]
            else:
                response = _commit_tool_grade_event_sync(
                    user_id=user_id,
                    document_id=document_id,
                    score=score,
                    gaps=gaps,
                    event_id=event_id,
                    grade_digest=grade_digest,
                    observed_at=observed_at,
                    logical_session_id=logical_session_id,
                    grade_call_id=grade_call_id,
                )
        finally:
            _mark_memory_commit_mutating(commit_token, False)

        await ensure_durable_memory_persistence(persist_fn=persist_fn)
        return response


def _update_semantic_memory_sync(
    user_id: str,
    report: GradingReport,
    document_id: str,
) -> None:
    """在一个用户级临界区中提交幂等 mastery 与可重试 weak-points。"""
    with _store_access_lock():
        _repair_pending_tool_grade_events_sync(user_id)
        source = _check_learning_report_sync(user_id, report, document_id)
        _update_mastery_sync(
            user_id,
            document_id,
            report.score,
            session_id=report.session_id,
        )
        new_gaps = []
        for grade in report.grades:
            if grade.is_correct or not grade.knowledge_gap:
                continue
            error = store.get(
                _bank_ns(user_id, "error_log"),
                (source or {}).get("source_error_ids", {}).get(str(grade.index))
                or f"{report.session_id}:{grade.index}",
            )
            observed_at = (source or {}).get("timestamp") or ""
            resolved_at = (
                error.value.get("last_resolved_at") or error.value.get("resolved_at")
            ) if error else None
            if not resolved_at or (observed_at and observed_at > resolved_at):
                new_gaps.append(grade.knowledge_gap)
        if new_gaps:
            _append_weak_points_sync(
                user_id, new_gaps, document_id, session_id=report.session_id,
            )


async def update_semantic_memory(user_id: str, report: GradingReport, document_id: str) -> None:
    """更新 mastery（按 session 幂等）并追加 weak_points。"""
    if DATABASE_URL:
        await _run_store_io(
            lambda: _run_with_postgres_session_archive_lock(
                user_id,
                DATABASE_URL,
                lambda: _update_semantic_memory_sync(user_id, report, document_id),
            ),
            operation_name="update_semantic_memory",
        )
        return
    _update_semantic_memory_sync(user_id, report, document_id)


def _memory_snapshot_wait_timeout_seconds() -> float:
    raw_env = os.getenv(_MEMORY_SNAPSHOT_WAIT_TIMEOUT_ENV)
    if raw_env is not None and raw_env.strip():
        try:
            value = float(raw_env)
        except (TypeError, ValueError):
            raise ValueError(
                f"{_MEMORY_SNAPSHOT_WAIT_TIMEOUT_ENV} must be a non-negative number"
            ) from None
        if not math.isfinite(value) or value < 0:
            raise ValueError(
                f"{_MEMORY_SNAPSHOT_WAIT_TIMEOUT_ENV} must be a non-negative number"
            )
        return value
    value = float(_MEMORY_SNAPSHOT_WAIT_TIMEOUT_SECONDS)
    if not math.isfinite(value) or value < 0:
        raise ValueError(
            f"{_MEMORY_SNAPSHOT_WAIT_TIMEOUT_ENV} must be a non-negative number"
        )
    return value


def _notify_snapshot_coordinator() -> None:
    from services.memory_snapshot_coordinator import snapshot_coordinator

    snapshot_coordinator.notify_commits_changed()


async def persist_memory_snapshot(
    *,
    wait_timeout_seconds: float | None = None,
    strict: bool = False,
) -> bool:
    """Flush local state, optionally propagating the specific persistence failure."""
    from services.memory_persist import SnapshotPersistenceError, persist_snapshot_detailed

    if DATABASE_URL:
        return False
    timeout = (
        _memory_snapshot_wait_timeout_seconds()
        if wait_timeout_seconds is None
        else float(wait_timeout_seconds)
    )
    try:
        result = await persist_snapshot_detailed(wait_timeout_seconds=timeout)
    except Exception as exc:
        if strict:
            raise
        logger.warning("Snapshot failed: error_type=%s", type(exc).__name__)
        return False
    if strict and not result.persisted:
        raise SnapshotPersistenceError(
            result.status, f"learner-memory snapshot was not persisted ({result.status})"
        ) from result.error
    return result.persisted


async def ensure_durable_memory_persistence(
    *,
    persist_fn: Callable[[], Awaitable[bool]] | None = None,
) -> None:
    """Require a confirmed local flush. PostgreSQL persists each Store operation."""
    from services.memory_persist import SnapshotPersistenceError

    saved = await persist_memory_snapshot(strict=True) if persist_fn is None else await persist_fn()
    if not DATABASE_URL and not saved:
        raise SnapshotPersistenceError(
            "persistence_failed", "learner-memory snapshot was not persisted"
        )


def _prune_finished_commit_tasks_unlocked() -> bool:
    had_mutating = bool(_MUTATING_MEMORY_COMMITS)
    for task_set in (
        _ACTIVE_MEMORY_COMMITS,
        _BACKGROUND_MEMORY_COMMITS,
        _BACKGROUND_STORE_IO,
    ):
        for task in list(task_set):
            if task.done() or task.get_loop().is_closed():
                task_set.discard(task)
                mutating_token = _ACTIVE_TASK_MUTATING_TOKENS.pop(task, None)
                if mutating_token is not None:
                    _MUTATING_MEMORY_COMMITS.discard(mutating_token)
                _MUTATING_MEMORY_COMMITS.discard(task)
                _ACTIVE_MEMORY_COMMIT_SPECS.pop(task, None)
    for token, (ev_loop, ev) in list(_ACTIVE_MEMORY_COMMIT_EVENTS.items()):
        if ev.is_set() or ev_loop.is_closed():
            _ACTIVE_MEMORY_COMMIT_EVENTS.pop(token, None)
            _MUTATING_MEMORY_COMMITS.discard(token)
            _ACTIVE_MEMORY_COMMIT_SPECS.pop(token, None)
    return had_mutating and not _MUTATING_MEMORY_COMMITS


def start_memory_commits() -> None:
    """Open a fresh memory-commit lifecycle; never reopen while timed-out commits still run."""
    global _MEMORY_COMMITS_ACCEPTING
    notify = False
    with _MEMORY_COMMIT_LIFECYCLE_LOCK:
        notify = _prune_finished_commit_tasks_unlocked()
        if _MEMORY_COMMITS_ACCEPTING:
            pass
        elif (
            _ACTIVE_MEMORY_COMMITS
            or _BACKGROUND_MEMORY_COMMITS
            or _BACKGROUND_STORE_IO
            or _ACTIVE_MEMORY_COMMIT_EVENTS
            or _MUTATING_MEMORY_COMMITS
        ):
            raise MemoryCommitShuttingDownError(
                "learner-memory commits are still draining from a previous shutdown"
            )
        else:
            _MEMORY_COMMITS_ACCEPTING = True
    if notify:
        _notify_snapshot_coordinator()


def _reset_memory_commit_lifecycle_for_tests() -> None:
    """Reset the admission gate between isolated test runs once prior loop tasks have ended."""
    global _MEMORY_COMMITS_ACCEPTING
    with _MEMORY_COMMIT_LIFECYCLE_LOCK:
        _prune_finished_commit_tasks_unlocked()
        if not (
            _ACTIVE_MEMORY_COMMITS
            or _BACKGROUND_MEMORY_COMMITS
            or _BACKGROUND_STORE_IO
            or _ACTIVE_MEMORY_COMMIT_EVENTS
            or _MUTATING_MEMORY_COMMITS
        ):
            _MEMORY_COMMITS_ACCEPTING = True
    _notify_snapshot_coordinator()


def is_accepting_memory_commits() -> bool:
    with _MEMORY_COMMIT_LIFECYCLE_LOCK:
        return _MEMORY_COMMITS_ACCEPTING


def has_incomplete_memory_commits() -> bool:
    """Return True while any learner-memory commit is mid-mutation before core state is consistent."""
    with _MEMORY_COMMIT_LIFECYCLE_LOCK:
        _prune_finished_commit_tasks_unlocked()
        return bool(_MUTATING_MEMORY_COMMITS)


def _mark_memory_commit_mutating(token: object, active: bool) -> None:
    notify = False
    with _MEMORY_COMMIT_LIFECYCLE_LOCK:
        if active:
            _MUTATING_MEMORY_COMMITS.add(token)
        else:
            had_token = token in _MUTATING_MEMORY_COMMITS
            _MUTATING_MEMORY_COMMITS.discard(token)
            notify = had_token and not _MUTATING_MEMORY_COMMITS
    if notify:
        _notify_snapshot_coordinator()


@asynccontextmanager
async def track_memory_commit(*, pending_spec: dict | None = None):
    """Admit and track a learner-memory write so shutdown drains it before the final snapshot."""
    done_event = asyncio.Event()
    token = object()
    loop = asyncio.get_running_loop()
    with _MEMORY_COMMIT_LIFECYCLE_LOCK:
        if not _MEMORY_COMMITS_ACCEPTING:
            raise MemoryCommitShuttingDownError(
                "learner-memory commit rejected because shutdown is in progress"
            )
        _ACTIVE_MEMORY_COMMIT_EVENTS[token] = (loop, done_event)
        if pending_spec is not None:
            _ACTIVE_MEMORY_COMMIT_SPECS[token] = copy.deepcopy(pending_spec)
    try:
        yield token
    finally:
        done_event.set()
        notify = False
        with _MEMORY_COMMIT_LIFECYCLE_LOCK:
            _ACTIVE_MEMORY_COMMIT_EVENTS.pop(token, None)
            had_token = token in _MUTATING_MEMORY_COMMITS
            _MUTATING_MEMORY_COMMITS.discard(token)
            notify = had_token and not _MUTATING_MEMORY_COMMITS
            _ACTIVE_MEMORY_COMMIT_SPECS.pop(token, None)
        if notify:
            _notify_snapshot_coordinator()


def _serialize_learning_memory_commit_spec(
    *,
    commit_id: str,
    user_id: str,
    report: GradingReport,
    document_id: str,
    questions: list[Question] | None,
    session_origin: str,
    question_provenance,
) -> dict:
    return {
        "kind": "learning_memory",
        "commit_id": commit_id,
        "user_id": user_id,
        "document_id": document_id,
        "session_id": report.session_id,
        "session_origin": session_origin,
        "report": report.model_dump(mode="json"),
        "questions": (
            [q.model_dump(mode="json") for q in questions]
            if questions is not None
            else None
        ),
        "question_provenance": (
            question_provenance.model_dump(mode="json")
            if question_provenance is not None and hasattr(question_provenance, "model_dump")
            else None
        ),
        "started_at": _now_iso(),
    }


async def _complete_memory_commit(
    operation: Awaitable[None] | Callable[[], Awaitable[None]],
    *,
    mutating_token: object | None = None,
    pending_spec: dict | None = None,
) -> None:
    """请求取消时仍等待已开始的记忆提交结束，再把取消信号交还调用方。"""
    with _MEMORY_COMMIT_LIFECYCLE_LOCK:
        if not _MEMORY_COMMITS_ACCEPTING:
            if not callable(operation):
                close = getattr(operation, "close", None)
                if callable(close):
                    close()
            raise MemoryCommitShuttingDownError(
                "learner-memory commit rejected because shutdown is in progress"
            )
        coro = operation() if callable(operation) else operation
        task = asyncio.create_task(coro)
        _ACTIVE_MEMORY_COMMITS.add(task)
        if mutating_token is not None:
            _ACTIVE_TASK_MUTATING_TOKENS[task] = mutating_token
            _MUTATING_MEMORY_COMMITS.add(mutating_token)
        if pending_spec is not None:
            _ACTIVE_MEMORY_COMMIT_SPECS[task] = copy.deepcopy(pending_spec)

        def on_active_done(completed: asyncio.Task) -> None:
            notify = False
            with _MEMORY_COMMIT_LIFECYCLE_LOCK:
                _ACTIVE_MEMORY_COMMITS.discard(completed)
                _ACTIVE_TASK_MUTATING_TOKENS.pop(completed, None)
                if mutating_token is not None:
                    had_token = mutating_token in _MUTATING_MEMORY_COMMITS
                    _MUTATING_MEMORY_COMMITS.discard(mutating_token)
                    notify = had_token and not _MUTATING_MEMORY_COMMITS
                _ACTIVE_MEMORY_COMMIT_SPECS.pop(completed, None)
            if notify:
                _notify_snapshot_coordinator()

        task.add_done_callback(on_active_done)

    try:
        await asyncio.shield(task)
        return
    except asyncio.CancelledError as cancellation:
        # shield 防止外层取消传播给提交任务。连续取消也只延后响应取消，不能把
        # learner memory 轻易留在“session 已写、mastery 未写”的半提交状态。
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _MEMORY_COMMIT_CANCEL_DRAIN_TIMEOUT_SECONDS
        while not task.done():
            remaining = deadline - loop.time()
            if remaining <= 0:
                _track_background_memory_commit(task)
                logger.warning(
                    "cancelled request stopped waiting for learner-memory commit "
                    "after %.0fs; commit continues in background",
                    _MEMORY_COMMIT_CANCEL_DRAIN_TIMEOUT_SECONDS,
                )
                raise cancellation
            try:
                await asyncio.wait_for(
                    asyncio.shield(task),
                    timeout=remaining,
                )
            except asyncio.CancelledError:
                continue
            except asyncio.TimeoutError:
                continue
        if task.cancelled():
            raise cancellation
        task.result()  # 若提交自身失败，优先暴露真实写入错误。
        raise cancellation


def _track_background_memory_commit(task: asyncio.Task) -> None:
    """保留超时后的提交任务，并消费异常，避免任务被回收或静默告警。"""
    with _MEMORY_COMMIT_LIFECYCLE_LOCK:
        _BACKGROUND_MEMORY_COMMITS.add(task)

    def on_done(completed: asyncio.Task) -> None:
        with _MEMORY_COMMIT_LIFECYCLE_LOCK:
            _BACKGROUND_MEMORY_COMMITS.discard(completed)
        try:
            completed.result()
        except asyncio.CancelledError:
            logger.warning("background learner-memory commit was cancelled")
        except Exception as exc:
            logger.error(
                "background learner-memory commit failed: error_type=%s",
                type(exc).__name__,
            )

    task.add_done_callback(on_done)


async def shutdown_memory_commits(
    *,
    timeout_seconds: float | None = None,
    persist_fn: Callable[[], Awaitable[bool]] | None = None,
    snapshot_path_override: str | None = None,
) -> bool:
    """Close commit admission, wait for started commits, and flush final snapshot safely.

    If in-flight or background commits do not finish within the bounded timeout:
    - Do NOT overwrite the last reliable snapshot file on disk.
    - Persist recoverable pending commit specs to the sidecar file (local mode only).
    - Raise ``MemoryShutdownTimeoutError`` so shutdown explicitly reports incompleteness.
    """
    global _MEMORY_COMMITS_ACCEPTING
    import services.memory_persist as memory_persist

    if timeout_seconds is None:
        raw_env = os.getenv(_MEMORY_COMMIT_SHUTDOWN_DRAIN_TIMEOUT_ENV)
        if raw_env is not None and raw_env.strip():
            timeout = _positive_float_environment(
                _MEMORY_COMMIT_SHUTDOWN_DRAIN_TIMEOUT_ENV,
                _MEMORY_COMMIT_SHUTDOWN_DRAIN_TIMEOUT_SECONDS,
            )
        else:
            timeout = float(_MEMORY_COMMIT_SHUTDOWN_DRAIN_TIMEOUT_SECONDS)
    else:
        timeout = float(timeout_seconds)
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout_seconds must be a finite non-negative number")

    with _MEMORY_COMMIT_LIFECYCLE_LOCK:
        _MEMORY_COMMITS_ACCEPTING = False

    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    local_snapshot_mode = not DATABASE_URL and memory_persist._is_inmemory()

    while True:
        with _MEMORY_COMMIT_LIFECYCLE_LOCK:
            _prune_finished_commit_tasks_unlocked()
            active_tasks = [
                task
                for task in (
                    _ACTIVE_MEMORY_COMMITS
                    | _BACKGROUND_MEMORY_COMMITS
                    | _BACKGROUND_STORE_IO
                )
                if not task.done()
            ]
            active_events = [
                (ev_loop, ev)
                for ev_loop, ev in _ACTIVE_MEMORY_COMMIT_EVENTS.values()
                if not ev.is_set()
            ]
            still_mutating = bool(_MUTATING_MEMORY_COMMITS)

        if not active_tasks and not active_events and not still_mutating:
            break

        remaining = deadline - loop.time()
        if remaining <= 0:
            with _MEMORY_COMMIT_LIFECYCLE_LOCK:
                _prune_finished_commit_tasks_unlocked()
                pending_specs = [
                    copy.deepcopy(spec)
                    for spec in _ACTIVE_MEMORY_COMMIT_SPECS.values()
                ]
                pending_count = max(
                    len(pending_specs),
                    len(
                        {
                            t
                            for t in (
                                _ACTIVE_MEMORY_COMMITS
                                | _BACKGROUND_MEMORY_COMMITS
                                | _BACKGROUND_STORE_IO
                            )
                            if not t.done()
                        }
                    )
                    + sum(
                        1
                        for _, ev in _ACTIVE_MEMORY_COMMIT_EVENTS.values()
                        if not ev.is_set()
                    ),
                )
            pending_path: str | None = None
            if local_snapshot_mode and pending_specs:
                pending_path = await asyncio.to_thread(
                    memory_persist.save_pending_commits,
                    pending_specs,
                    snapshot_path_override,
                )
            logger.error(
                "[memory] shutdown commit drain timed out after %.3fs; "
                "pending_count=%d recoverable_specs=%d snapshot_preserved=True",
                timeout,
                pending_count,
                len(pending_specs),
            )
            raise MemoryShutdownTimeoutError(
                f"Timed out after {timeout:g}s waiting for {pending_count} learner-memory "
                "commit(s) to finish before shutdown; last reliable snapshot was preserved",
                pending_count=pending_count,
                pending_commits=pending_specs,
                pending_path=pending_path,
                snapshot_preserved=True,
            )

        same_loop_tasks = [task for task in active_tasks if task.get_loop() is loop]
        event_waiters = [
            asyncio.create_task(ev.wait())
            for ev_loop, ev in active_events
            if ev_loop is loop
        ]
        wait_targets: list[asyncio.Task] = [*same_loop_tasks, *event_waiters]

        if wait_targets:
            has_cross_loop = (
                len(same_loop_tasks) < len(active_tasks)
                or len(event_waiters) < len(active_events)
            )
            wait_slice = min(remaining, 0.05) if has_cross_loop else remaining
            try:
                await asyncio.wait(
                    wait_targets,
                    timeout=wait_slice,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                for waiter in event_waiters:
                    if not waiter.done():
                        waiter.cancel()
                if event_waiters:
                    await asyncio.gather(*event_waiters, return_exceptions=True)
        else:
            await asyncio.sleep(min(0.01, remaining))

    if persist_fn is not None:
        snapshot_written = await persist_fn()
    else:
        snapshot_written = await memory_persist.persist_snapshot(snapshot_path_override)

    if local_snapshot_mode and not snapshot_written:
        raise RuntimeError("learner-memory final snapshot was not persisted")
    return bool(snapshot_written)


async def recover_pending_memory_commits(path: str | None = None) -> int:
    """Replay recoverable pending commits saved on a previous timed-out shutdown."""
    import services.memory_persist as memory_persist
    from models.session import QuestionProvenanceSidecar

    if DATABASE_URL or not memory_persist._is_inmemory():
        return 0
    pending = await asyncio.to_thread(memory_persist.load_pending_commits, path)
    if not pending:
        return 0

    recovered = 0
    for spec in pending:
        kind = spec.get("kind")
        if kind == "learning_memory":
            report = GradingReport.model_validate(spec["report"])
            raw_questions = spec.get("questions")
            questions = (
                [Question.model_validate(item) for item in raw_questions]
                if raw_questions is not None
                else None
            )
            raw_prov = spec.get("question_provenance")
            provenance = (
                QuestionProvenanceSidecar.model_validate(raw_prov)
                if raw_prov is not None
                else None
            )
            await commit_learning_memory(
                str(spec["user_id"]),
                report,
                str(spec["document_id"]),
                questions=questions,
                session_origin=str(spec.get("session_origin") or "standard"),
                question_provenance=provenance,
            )
            recovered += 1
        elif kind == "tool_grade_event":
            await commit_tool_grade_event(
                user_id=str(spec["user_id"]),
                document_id=str(spec["document_id"]),
                score=float(spec["score"]),
                gaps=list(spec.get("gaps") or []),
                event_id=str(spec["event_id"]),
                grade_digest=str(spec["grade_digest"]),
                observed_at=str(spec["observed_at"]),
                logical_session_id=str(spec["logical_session_id"]),
                grade_call_id=str(spec["grade_call_id"]),
            )
            recovered += 1
        else:
            raise memory_persist.SnapshotIntegrityError(
                "unsupported_pending_commit_kind",
                f"unsupported pending memory commit kind: {kind!r}",
            )

    if path is not None:
        persisted = await memory_persist.persist_snapshot(path)
        if not persisted:
            raise RuntimeError("recovered learner-memory snapshot was not persisted")

    await asyncio.to_thread(memory_persist.clear_pending_commits, path)
    return recovered


async def commit_learning_memory(
    user_id: str,
    report: GradingReport,
    document_id: str,
    *,
    questions: list[Question] | None = None,
    session_origin: str = "standard",
    question_provenance=None,
    after_write: Callable[[], Awaitable[None]] | None = None,
    on_core_written: Callable[[], None] | None = None,
) -> None:
    """完整提交 episodic + semantic + review_schedule，再归档并刷新本地快照。

    顺序严格遵循：校验原件 → 核心学习状态 → 调度写入 → 可选建议和归档 → 必要快照 → 完成标记。
    任一步骤（含调度写入与本地快照）失败时，不触发 ``on_core_written``。
    """
    from services.srs import apply_session_review_observations

    commit_id = f"lc_{uuid.uuid4().hex}"
    pending_spec = _serialize_learning_memory_commit_spec(
        commit_id=commit_id,
        user_id=user_id,
        report=report,
        document_id=document_id,
        questions=questions,
        session_origin=session_origin,
        question_provenance=question_provenance,
    )
    mutating_token = object()

    async def operation() -> None:
        try:
            await write_episodic_memory(
                user_id,
                report,
                document_id,
                questions=questions,
                session_origin=session_origin,
                question_provenance=question_provenance,
            )
            retained_source = await _run_store_io(
                lambda: _check_learning_report_sync(
                    user_id,
                    report,
                    document_id,
                    questions,
                    check_questions=True,
                    session_origin=session_origin,
                    question_provenance=question_provenance,
                ),
                operation_name="check_learning_report",
            )
            await update_semantic_memory(user_id, report, document_id)
            if (
                retained_source is not None
                and retained_source.get("review_observations_version") is not None
            ):
                observations = list(retained_source.get("review_observations") or [])
                if observations:
                    await apply_session_review_observations(
                        user_id,
                        report.session_id,
                        observations,
                        persist=False,
                    )
            question_types = {q.type for q in questions or []}
            try:
                await consolidate_session_extras(
                    user_id, report, document_id,
                    question_type=next(iter(question_types)) if len(question_types) == 1 else None,
                    session_id=report.session_id,
                    persist=False,
                )
            except Exception as exc:
                logger.warning(
                    "learner-memory optional consolidation failed: error_type=%s",
                    type(exc).__name__,
                )
            if after_write is not None:
                try:
                    await after_write()
                except Exception as exc:
                    logger.warning(
                        "learner-memory optional audit write failed: error_type=%s",
                        type(exc).__name__,
                    )
            await maybe_archive_session_briefs(user_id)
        finally:
            _mark_memory_commit_mutating(mutating_token, False)
        await ensure_durable_memory_persistence()
        if on_core_written is not None:
            on_core_written()

    await _complete_memory_commit(
        operation,
        mutating_token=mutating_token,
        pending_spec=pending_spec,
    )


async def consolidate_session_extras(user_id: str, report: GradingReport, document_id: str,
                                     history: list[dict] | None = None,
                                     question_type: str | None = None,
                                     session_id: str | None = None,
                                     *, persist: bool = True) -> dict:
    """按文档推断可修正的教学建议；不覆盖已保存设置，失败不阻断核心记忆。

    公共提交路径提供持久化屏障；兼容独立调用默认仍刷新快照。Tutor 的再次调用
    按 session 去重。没有可追溯 brief 的旧调用可使用传入 history，但不伪造来源。
    """
    from services.memory_context import build_profile_card
    from services.preference_learning import infer_preferences

    patch: dict = {}
    try:
        await _maybe_migrate_legacy(user_id)
        effective_session_id = session_id or report.session_id

        def apply_once(current: dict | None) -> tuple[dict, tuple[dict, bool]]:
            current = current or {}
            signals = copy.deepcopy(current.get("learning_signals") or {})
            previous = signals.get(document_id) or {}
            applied_sessions = list(previous.get("_applied_session_ids")
                                    or previous.get("source_session_ids") or [])
            if effective_session_id in applied_sessions:
                return current, ({}, False)
            # 优先读取该文档的有界摘要（命中时 0 次全历史扫描），异常或缺失时回退原件扫描。
            from services.memory_summaries import (
                DOC_SUMMARY_BANK,
                _is_valid_summary_header,
            )

            doc_sum_item = store.get(_bank_ns(user_id, DOC_SUMMARY_BANK), document_id)
            doc_summary = (
                doc_sum_item.value
                if doc_sum_item is not None and _is_valid_summary_header(doc_sum_item.value)
                else None
            )
            if doc_summary is not None:
                recent_window = list(doc_summary.get("recent_window") or [])
                briefs = recent_window[:3]
                evidence = [
                    {"score": brief.get("correct_rate"),
                     "knowledge_gaps": brief.get("knowledge_gaps") or []}
                    for brief in reversed(briefs)
                ] if briefs else history or []
                inferred = infer_preferences(
                    report, evidence, previous, question_type=question_type,
                )
                type_perf = copy.deepcopy(doc_summary.get("type_perf") or {})
                if type_perf:
                    inferred["type_perf"] = type_perf
                    eligible = {k: v for k, v in type_perf.items() if v["n"] >= 2}
                    inferred["strongest_type"] = (
                        max(eligible, key=lambda k: eligible[k]["avg"]) if eligible else None
                    )
                source_session_ids = [
                    b["session_id"]
                    for b in reversed(recent_window)
                    if b.get("session_id") and b.get("has_source")
                ]
            else:
                all_briefs = _get_session_briefs_sync(user_id, document_id)
                briefs = all_briefs[:3]
                evidence = [
                    {"score": brief.get("correct_rate"),
                     "knowledge_gaps": brief.get("knowledge_gaps") or []}
                    for brief in reversed(briefs)
                ] if briefs else history or []
                inferred = infer_preferences(
                    report, evidence, previous, question_type=question_type,
                )
                type_perf = {}
                for brief in reversed(all_briefs):
                    kind = brief.get("question_type")
                    if kind not in {"choice", "true_false", "short_answer"}:
                        continue
                    before = type_perf.get(kind)
                    score = brief["correct_rate"]
                    type_perf[kind] = {
                        "n": before["n"] + 1 if before else 1,
                        "avg": round(before["avg"] * 0.6 + score * 0.4, 3) if before else score,
                    }
                if type_perf:
                    inferred["type_perf"] = type_perf
                    eligible = {k: v for k, v in type_perf.items() if v["n"] >= 2}
                    inferred["strongest_type"] = (
                        max(eligible, key=lambda k: eligible[k]["avg"]) if eligible else None
                    )
                retained_ids = {
                    str(item.value.get("session_id") or item.key)
                    for item in _search_all_items(
                        _bank_ns(user_id, "session_sources"),
                        event_filter={"document_id": document_id},
                    )
                }
                source_session_ids = [
                    b["session_id"] for b in reversed(all_briefs)
                    if b.get("session_id") in retained_ids
                ]
            applied_sessions.append(effective_session_id)
            ts = _now_iso()
            signals[document_id] = {
                **previous, **inferred,
                "kind": "inferred",
                "document_id": document_id,
                "_applied_session_ids": applied_sessions,
                "source_session_ids": source_session_ids,
                "evidence_kind": "retained_history" if briefs else "legacy_history",
                "recent_session_ids": [b["session_id"] for b in reversed(briefs)
                                       if b.get("session_id")],
                "rule_version": 1,
                "last_updated": ts,
            }
            return {**current, "learning_signals": signals, "last_updated": ts}, (inferred, True)

        patch, _ = await mutate_bank_state(user_id, "preferences", apply_once)
    except Exception as e:
        logger.warning(
            "[consolidate] infer/update preferences 失败: error_type=%s",
            type(e).__name__,
        )

    try:
        card = await build_profile_card(user_id, document_id=document_id)
        if card:
            await update_preferences(user_id, {
                "profile_card": card, "profile_card_document_id": document_id,
            })
    except Exception as e:
        logger.warning(
            "[consolidate] build/store profile_card 失败: error_type=%s",
            type(e).__name__,
        )

    if persist:
        await persist_memory_snapshot()

    return patch


# ═══════════════════════════════════════════════════════════════════════════
# 归档（session_briefs 满了就把最旧的一半聚合）
# ═══════════════════════════════════════════════════════════════════════════
def _aggregate_episodes(episodes: list[tuple[str, dict]]) -> dict:
    values = [value for _, value in episodes]
    session_ids = [str(value.get("session_id") or key) for key, value in episodes]
    dates = sorted(value.get("date", "") for value in values if value.get("date"))
    avg_rate = round(
        sum(value.get("correct_rate", 0) for value in values) / len(values),
        3,
    )
    all_gaps = [
        gap
        for value in values
        for gap in value.get("knowledge_gaps", [])
    ]
    top_gaps = [gap for gap, _ in Counter(all_gaps).most_common(10)]
    period_start = dates[0] if dates else None
    period_end = dates[-1] if dates else None
    return {
        "type": "archive",
        "period": (
            f"{period_start} ~ {period_end}"
            if period_start and period_end
            else "unknown"
        ),
        "period_start": period_start,
        "period_end": period_end,
        # date 供现有历史排序使用，避免 archive 因缺 date 永远排在最前面。
        "date": period_end or "",
        "session_ids": session_ids,
        "session_count": len(session_ids),
        "avg_correct_rate": avg_rate,
        "top_knowledge_gaps": top_gaps,
        "total_questions": sum(value.get("total_questions", 0) for value in values),
        "timestamp": _now_iso(),
    }


def _archive_session_briefs_sync(user_id: str) -> None:
    """在进程内锁中执行归档，确保本地快照看到完整的前/后状态。"""
    with _store_access_lock():
        _archive_session_briefs_unlocked(user_id)


def _archive_session_briefs_unlocked(user_id: str) -> None:
    """执行一次归档；PostgreSQL 调用方还必须先持有该用户的 advisory lock。"""
    namespace = _bank_ns(user_id, "session_briefs")
    results = _search_all_items(namespace)
    archived_ids = {
        str(session_id)
        for result in results
        if result.value.get("type") == "archive"
        for session_id in (result.value.get("session_ids") or [])
    }
    raw_results = []
    for result in results:
        if result.value.get("type") == "archive":
            continue
        session_id = str(result.value.get("session_id") or result.key)
        # 旧版本写入的 raw brief 也必须在删除前留下原件。
        _preserve_session_source_sync(user_id, result.key, result.value)
        if session_id in archived_ids:
            # archive 先写后删；若上次进程在删除途中退出，这里完成清理。
            store.delete(namespace, result.key)
            continue
        raw_results.append(result)
    if len(raw_results) <= ARCHIVE_THRESHOLD:
        return

    sorted_results = sorted(
        raw_results,
        key=lambda result: (
            result.value.get("date") or "",
            result.value.get("timestamp") or "",
            result.key,
        ),
    )
    cutoff = len(sorted_results) // 2
    to_archive = sorted_results[:cutoff]

    episodes = [(result.key, result.value) for result in to_archive]
    archive_entry = _aggregate_episodes(episodes)
    archive_entry["source_bank"] = "session_sources"
    archive_entry["source_session_ids"] = archive_entry["session_ids"]
    digest = hashlib.sha256(
        "\x1f".join(archive_entry["session_ids"]).encode("utf-8")
    ).hexdigest()[:20]
    archive_key = f"archive_{digest}"
    store.put(namespace, archive_key, archive_entry)

    for result in to_archive:
        store.delete(namespace, result.key)


def _run_with_postgres_session_archive_lock(
    user_id: str,
    database_url: str,
    operation: Callable[[], None],
) -> None:
    """在用户级 PostgreSQL session lock 内执行 session 写入或归档。"""
    import psycopg

    lock_id = _session_archive_lock_id(user_id)
    timeout_seconds = _postgres_session_archive_lock_timeout_seconds()
    bounded_conninfo = _bounded_postgres_conninfo(database_url)
    # 使用独立直连而不是 Store 的池连接；with 退出会关闭 session，并在成功、
    # 异常两条路径上释放 session-level advisory lock。
    with psycopg.connect(
        bounded_conninfo,
        autocommit=True,
    ) as connection:
        deadline = time.monotonic() + timeout_seconds
        while True:
            acquired = connection.execute(
                "SELECT pg_try_advisory_lock(%s)",
                (lock_id,),
            ).fetchone()
            if acquired and acquired[0]:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise PostgresSessionArchiveLockTimeoutError(
                    f"Timed out after {timeout_seconds:g} seconds waiting for "
                    "learner-memory session/archive lock"
                )
            time.sleep(
                min(_POSTGRES_SESSION_ARCHIVE_LOCK_POLL_SECONDS, remaining)
            )
        operation()


def _archive_session_briefs_with_postgres_lock(
    user_id: str,
    database_url: str,
) -> bool:
    _run_with_postgres_session_archive_lock(
        user_id,
        database_url,
        lambda: _archive_session_briefs_sync(user_id),
    )
    return True


async def maybe_archive_session_briefs(user_id: str) -> None:
    if not DATABASE_URL:
        # 此路径内无 await，同一事件循环上的多个请求不会交错执行归档。
        _archive_session_briefs_sync(user_id)
        return

    try:
        await _run_store_io(
            lambda: _archive_session_briefs_with_postgres_lock(
                user_id,
                DATABASE_URL,
            ),
            operation_name="archive_session_briefs",
        )
    except Exception as exc:
        # 归档是有界压缩，不应让一次锁连接故障破坏已经写入的学习结果；
        # raw brief 会保留，并由后续请求或下次归档继续处理。
        logger.warning(
            "session brief 归档跳过: error_type=%s",
            type(exc).__name__,
        )
