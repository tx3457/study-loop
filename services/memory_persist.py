"""
本机记忆快照持久化（仅 InMemoryStore 兜底）。

问题：services/memory.py 无 DATABASE_URL 时用 InMemoryStore（进程内 dict），重启即丢，
跨会话记忆默认只在同一 server 进程内成立。
生产用 PostgresStore 本身持久，无需快照。

方案：
  - save_snapshot()：遍历 store.list_namespaces() + search(ns) 导出全部 bank 到 JSON，
    原子写（写临时文件 + os.replace 原子 rename，避免写一半崩溃腐坏旧快照）。
  - load_snapshot()：严格校验 v1 结构后在隔离 InMemoryStore 完整恢复，全部成功后才发布
    到 services.memory.store；发现损坏或 I/O 错误时抛出 SnapshotIntegrityError，阻止
    本地服务启动并用空数据覆盖原文件。
  - 仅 InMemoryStore 时启用；有 DATABASE_URL（PostgresStore）时 no-op（本身持久）。

路径 env MEMORY_SNAPSHOT_PATH（默认 ./.memory_snapshot.json，已加入 .gitignore）。
"""
import copy
import json
import logging
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from langgraph.store.memory import InMemoryStore

from services.memory_snapshot_coordinator import (
    SnapshotPersistenceError,
    SnapshotSaveResult,
    SnapshotSaveStatus,
    atomic_write_text,
    fsync_directory,
    snapshot_coordinator,
)

__all__ = [
    "SnapshotIntegrityError",
    "SnapshotLoadResult",
    "SnapshotPersistenceError",
    "SnapshotSaveResult",
    "SnapshotSaveStatus",
    "atomic_write_text",
    "clear_pending_commits",
    "fsync_directory",
    "load_pending_commits",
    "load_snapshot",
    "load_snapshot_detailed",
    "pending_commits_path",
    "persist_snapshot",
    "persist_snapshot_detailed",
    "save_pending_commits",
    "save_snapshot",
    "save_snapshot_detailed",
    "snapshot_coordinator",
    "snapshot_path",
]

logger = logging.getLogger(__name__)

_DEFAULT_PATH = str(Path(__file__).parent.parent / ".memory_snapshot.json")
_SNAPSHOT_VERSION = 1
_PENDING_COMMITS_VERSION = 1
_SNAPSHOT_LOCK = threading.Lock()
_PAGE_SIZE = 100


class SnapshotIntegrityError(RuntimeError):
    """Raised when a local learner-memory snapshot cannot be safely restored."""

    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        super().__init__(message)


@dataclass(frozen=True)
class SnapshotLoadResult:
    """Explicit outcome of loading the local learner-memory snapshot."""

    status: Literal["skipped_postgres", "missing", "loaded_empty", "loaded"]
    item_count: int


def snapshot_path() -> str:
    return os.getenv("MEMORY_SNAPSHOT_PATH") or _DEFAULT_PATH


def _is_inmemory() -> bool:
    """仅 InMemoryStore 时做快照；有 DATABASE_URL（PostgresStore）时本身持久 → no-op。"""
    return not os.getenv("DATABASE_URL")


def _all_namespaces(store) -> list[tuple]:
    namespaces = []
    offset = 0
    while True:
        batch = store.list_namespaces(limit=_PAGE_SIZE, offset=offset)
        namespaces.extend(batch)
        if len(batch) < _PAGE_SIZE:
            return namespaces
        offset += len(batch)


def _all_items(store, namespace: tuple) -> list:
    items = []
    offset = 0
    while True:
        batch = store.search(
            namespace,
            limit=_PAGE_SIZE,
            offset=offset,
        )
        items.extend(batch)
        if len(batch) < _PAGE_SIZE:
            return items
        offset += len(batch)


def _dump_and_write_snapshot(
    resolved_path: str,
    mark_dump_started: Callable[[int], None],
) -> SnapshotSaveResult:
    # 延迟导入避免与 memory.py 的模块级循环依赖。通过模块属性读取 memory.store，
    # 确保 load_snapshot 发布新 Store 后始终访问最新实例。
    import services.memory as memory

    with _SNAPSHOT_LOCK:
        if memory.has_incomplete_memory_commits():
            logger.warning(
                "[memory_persist] deferred snapshot while learner-memory commit is mid-flight"
            )
            return SnapshotSaveResult(status="deferred_mid_commit")

        try:
            with memory._STORE_LOCK:
                if memory.has_incomplete_memory_commits():
                    logger.warning(
                        "[memory_persist] deferred snapshot while learner-memory commit is mid-flight"
                    )
                    return SnapshotSaveResult(status="deferred_mid_commit")
                current_store = memory.store
                mark_dump_started(id(current_store))
                items: list[dict] = []
                for ns in _all_namespaces(current_store):
                    for it in _all_items(current_store, ns):
                        items.append(
                            {
                                "ns": list(it.namespace),
                                "key": it.key,
                                "value": copy.deepcopy(it.value),
                            }
                        )
                if memory.has_incomplete_memory_commits():
                    logger.warning(
                        "[memory_persist] aborted snapshot because a commit became active during dump"
                    )
                    return SnapshotSaveResult(status="deferred_mid_commit")
            # 值在写入 Store 时也会 deepcopy；拿到独立副本后即可释放锁，避免
            # JSON 编码大快照时阻塞事件循环里的下一次记忆写入。
            serialized = json.dumps(
                {"version": _SNAPSHOT_VERSION, "items": items},
                ensure_ascii=False,
            )
        except Exception as exc:
            logger.warning(
                "[memory_persist] dump store failed: error_type=%s",
                type(exc).__name__,
            )
            return SnapshotSaveResult(
                status="io_error",
                error_type=type(exc).__name__,
                error=exc,
            )

        try:
            atomic_write_text(
                resolved_path,
                serialized,
                prefix=".memsnap_",
                suffix=".tmp",
            )
            logger.info("[memory_persist] saved items count=%d", len(items))
            return SnapshotSaveResult(status="written", item_count=len(items))
        except Exception as exc:
            logger.warning(
                "[memory_persist] save_snapshot failed: error_type=%s",
                type(exc).__name__,
            )
            return SnapshotSaveResult(
                status="io_error",
                error_type=type(exc).__name__,
                error=exc,
            )


def save_snapshot_detailed(
    path: str | None = None,
    *,
    wait_timeout_seconds: float = 0.0,
) -> SnapshotSaveResult:
    """导出 InMemoryStore 全量数据到 JSON，显式区分 PG 跳过、并发暂缓、合并写入与真实 I/O 错误。"""
    if not _is_inmemory():
        return SnapshotSaveResult(status="skipped_postgres")

    import services.memory as memory

    resolved = path or snapshot_path()
    return snapshot_coordinator.save_sync(
        resolved,
        has_incomplete_commits=memory.has_incomplete_memory_commits,
        current_store_id=lambda: id(memory.store),
        dump_and_write=lambda mark_started: _dump_and_write_snapshot(resolved, mark_started),
        wait_timeout_seconds=wait_timeout_seconds,
    )


def save_snapshot(
    path: str | None = None,
    *,
    wait_timeout_seconds: float = 0.0,
) -> bool:
    """导出 InMemoryStore 全量数据到 JSON（原子写 + fsync）。返回是否已确认落盘。"""
    return save_snapshot_detailed(
        path,
        wait_timeout_seconds=wait_timeout_seconds,
    ).persisted


async def persist_snapshot_detailed(
    path: str | None = None,
    *,
    wait_timeout_seconds: float = 0.0,
) -> SnapshotSaveResult:
    """异步协调并发快照并在线程中执行落盘，等待期间不持有存储锁、不做忙等。"""
    if not _is_inmemory():
        return SnapshotSaveResult(status="skipped_postgres")

    import services.memory as memory

    resolved = path or snapshot_path()
    return await snapshot_coordinator.save_async(
        resolved,
        has_incomplete_commits=memory.has_incomplete_memory_commits,
        current_store_id=lambda: id(memory.store),
        dump_and_write=lambda mark_started: _dump_and_write_snapshot(resolved, mark_started),
        wait_timeout_seconds=wait_timeout_seconds,
    )


async def persist_snapshot(
    path: str | None = None,
    *,
    wait_timeout_seconds: float = 0.0,
) -> bool:
    """在线程中协调并刷新快照，避免阻塞 FastAPI 事件循环。"""
    result = await persist_snapshot_detailed(
        path,
        wait_timeout_seconds=wait_timeout_seconds,
    )
    return result.persisted


def _validate_snapshot_payload(payload: object) -> list[tuple[tuple[str, ...], str, dict]]:
    """Validate v1 snapshot structure and composite key uniqueness."""
    if not isinstance(payload, dict):
        raise SnapshotIntegrityError(
            "invalid_payload_type",
            "memory snapshot root must be a JSON object",
        )
    version = payload.get("version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise SnapshotIntegrityError(
            "invalid_version_type",
            "memory snapshot version must be a strict integer",
        )
    if version != _SNAPSHOT_VERSION:
        raise SnapshotIntegrityError(
            "unsupported_version",
            f"unsupported memory snapshot version: {version}",
        )
    items = payload.get("items")
    if not isinstance(items, list):
        raise SnapshotIntegrityError(
            "invalid_items_type",
            "memory snapshot items must be a list",
        )

    validated: list[tuple[tuple[str, ...], str, dict]] = []
    seen_keys: set[tuple[tuple[str, ...], str]] = set()
    for index, rec in enumerate(items):
        if not isinstance(rec, dict):
            raise SnapshotIntegrityError(
                "invalid_item_type",
                f"memory snapshot item at index {index} must be an object",
            )
        raw_ns = rec.get("ns")
        if (
            not isinstance(raw_ns, list)
            or not raw_ns
            or any(not isinstance(seg, str) or not seg.strip() for seg in raw_ns)
        ):
            raise SnapshotIntegrityError(
                "invalid_namespace",
                f"memory snapshot item at index {index} has invalid namespace",
            )
        ns_tuple = tuple(raw_ns)
        key = rec.get("key")
        if not isinstance(key, str) or not key.strip():
            raise SnapshotIntegrityError(
                "invalid_key",
                f"memory snapshot item at index {index} has invalid key",
            )
        value = rec.get("value")
        if not isinstance(value, dict):
            raise SnapshotIntegrityError(
                "invalid_value",
                f"memory snapshot item at index {index} value must be an object",
            )
        composite = (ns_tuple, key)
        if composite in seen_keys:
            raise SnapshotIntegrityError(
                "duplicate_key",
                f"memory snapshot contains duplicate composite key at index {index}",
            )
        seen_keys.add(composite)
        validated.append((ns_tuple, key, value))

    return validated


def load_snapshot_detailed(path: str | None = None) -> SnapshotLoadResult:
    """Validate and atomically restore a local v1 snapshot into an isolated Store.

    Distinguishes PostgreSQL skip, missing file, valid empty v1 file, format
    corruption, I/O errors, and staging failures. Any corruption or I/O failure
    raises SnapshotIntegrityError without mutating the live Store or the file.
    """
    if not _is_inmemory():
        return SnapshotLoadResult(status="skipped_postgres", item_count=0)

    resolved = path or snapshot_path()
    with _SNAPSHOT_LOCK:
        if not os.path.exists(resolved):
            return SnapshotLoadResult(status="missing", item_count=0)

        try:
            with open(resolved, encoding="utf-8") as handle:
                raw_text = handle.read()
        except OSError as exc:
            logger.error(
                "[memory_persist] load_snapshot io failed: reason=io_error error_type=%s",
                type(exc).__name__,
            )
            raise SnapshotIntegrityError(
                "io_error",
                "failed to read local memory snapshot",
            ) from exc
        except UnicodeDecodeError as exc:
            logger.error(
                "[memory_persist] load_snapshot decode failed: reason=invalid_encoding"
            )
            raise SnapshotIntegrityError(
                "invalid_encoding",
                "local memory snapshot is not valid UTF-8",
            ) from exc

        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            logger.error(
                "[memory_persist] load_snapshot parse failed: reason=invalid_json"
            )
            raise SnapshotIntegrityError(
                "invalid_json",
                "local memory snapshot is not valid JSON",
            ) from exc

        try:
            records = _validate_snapshot_payload(payload)
        except SnapshotIntegrityError as exc:
            logger.error(
                "[memory_persist] load_snapshot validation failed: reason=%s",
                exc.reason,
            )
            raise

        staged = InMemoryStore()
        restored = 0
        try:
            for ns_tuple, key, value in records:
                staged.put(ns_tuple, key, copy.deepcopy(value))
                restored += 1
        except Exception as exc:
            logger.error(
                "[memory_persist] load_snapshot stage failed: reason=stage_put_failed restored=%d total=%d error_type=%s",
                restored,
                len(records),
                type(exc).__name__,
            )
            raise SnapshotIntegrityError(
                "stage_put_failed",
                "failed to stage memory snapshot into isolated store",
            ) from exc

        import services.memory as memory

        with memory._STORE_LOCK:
            memory.store = staged
        snapshot_coordinator.invalidate_path(resolved)

        status: Literal["loaded_empty", "loaded"] = (
            "loaded_empty" if restored == 0 else "loaded"
        )
        logger.info("[memory_persist] loaded items count=%d status=%s", restored, status)
        return SnapshotLoadResult(status=status, item_count=restored)


def load_snapshot(path: str | None = None) -> int:
    """启动时从 JSON 完整校验并原子回灌 InMemoryStore；坏快照抛出 SnapshotIntegrityError。"""
    return load_snapshot_detailed(path).item_count


def pending_commits_path(path: str | None = None) -> str:
    """Return the sidecar path used to record timed-out shutdown pending commits."""
    base = path or snapshot_path()
    return f"{base}.pending.json"


def _validate_pending_commits_payload(payload: object) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        raise SnapshotIntegrityError(
            "invalid_pending_payload_type",
            "pending memory commits root must be a JSON object",
        )
    version = payload.get("version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise SnapshotIntegrityError(
            "invalid_pending_version_type",
            "pending memory commits version must be a strict integer",
        )
    if version != _PENDING_COMMITS_VERSION:
        raise SnapshotIntegrityError(
            "unsupported_pending_version",
            f"unsupported pending memory commits version: {version}",
        )
    raw_commits = payload.get("pending_commits")
    if not isinstance(raw_commits, list):
        raise SnapshotIntegrityError(
            "invalid_pending_commits_type",
            "pending_commits must be a list",
        )

    validated: list[dict[str, Any]] = []
    for index, item in enumerate(raw_commits):
        if not isinstance(item, dict):
            raise SnapshotIntegrityError(
                "invalid_pending_commit_item",
                f"pending commit at index {index} must be an object",
            )
        kind = item.get("kind")
        user_id = item.get("user_id")
        document_id = item.get("document_id")
        if (
            kind not in {"learning_memory", "tool_grade_event"}
            or not isinstance(user_id, str)
            or not user_id.strip()
            or not isinstance(document_id, str)
            or not document_id.strip()
        ):
            raise SnapshotIntegrityError(
                "invalid_pending_commit_fields",
                f"pending commit at index {index} has invalid metadata",
            )
        if kind == "learning_memory" and not isinstance(item.get("report"), dict):
            raise SnapshotIntegrityError(
                "invalid_pending_learning_report",
                f"pending learning_memory commit at index {index} requires a report object",
            )
        if kind == "tool_grade_event" and (
            not isinstance(item.get("event_id"), str) or not str(item.get("event_id")).strip()
        ):
            raise SnapshotIntegrityError(
                "invalid_pending_tool_grade_event",
                f"pending tool_grade_event commit at index {index} requires an event_id",
            )
        validated.append(copy.deepcopy(item))
    return validated


def _pending_commit_dedupe_key(spec: dict[str, Any]) -> tuple[str, str]:
    kind = str(spec.get("kind") or "")
    if kind == "learning_memory":
        ident = str(spec.get("session_id") or spec.get("commit_id") or "")
    else:
        ident = str(spec.get("event_id") or spec.get("commit_id") or "")
    return kind, ident


def _load_pending_commits_unlocked(target: str) -> list[dict[str, Any]]:
    if not os.path.exists(target):
        return []
    try:
        with open(target, encoding="utf-8") as handle:
            raw_text = handle.read()
    except OSError as exc:
        raise SnapshotIntegrityError(
            "pending_io_error",
            "failed to read pending memory commits sidecar",
        ) from exc
    except UnicodeDecodeError as exc:
        raise SnapshotIntegrityError(
            "pending_invalid_encoding",
            "pending memory commits sidecar is not valid UTF-8",
        ) from exc
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise SnapshotIntegrityError(
            "pending_invalid_json",
            "pending memory commits sidecar is not valid JSON",
        ) from exc
    return _validate_pending_commits_payload(payload)


def save_pending_commits(
    pending_commits: list[dict[str, Any]],
    path: str | None = None,
) -> str | None:
    """Atomically save timed-out pending commits alongside (never over) the snapshot."""
    if not _is_inmemory() or not pending_commits:
        return None
    target = pending_commits_path(path)
    with _SNAPSHOT_LOCK:
        merged_by_key: dict[tuple[str, str], dict[str, Any]] = {}
        try:
            existing = _load_pending_commits_unlocked(target)
        except SnapshotIntegrityError as exc:
            logger.warning(
                "[memory_persist] existing pending commits sidecar unreadable; overwriting with fresh pending entries reason=%s",
                exc.reason,
            )
            existing = []
        for entry in existing:
            merged_by_key[_pending_commit_dedupe_key(entry)] = entry
        for entry in pending_commits:
            if isinstance(entry, dict):
                merged_by_key[_pending_commit_dedupe_key(entry)] = copy.deepcopy(entry)
        merged = list(merged_by_key.values())
        payload = {
            "version": _PENDING_COMMITS_VERSION,
            "timed_out_at": datetime.now(timezone.utc).isoformat(),
            "snapshot_preserved": True,
            "pending_commits": merged,
        }
        serialized = json.dumps(payload, ensure_ascii=False)
        atomic_write_text(target, serialized, prefix=".mempend_", suffix=".tmp")
        logger.warning(
            "[memory_persist] saved pending shutdown commits count=%d",
            len(merged),
        )
        return target


def load_pending_commits(path: str | None = None) -> list[dict[str, Any]]:
    """Load and validate any pending shutdown commits sidecar in local mode."""
    if not _is_inmemory():
        return []
    target = pending_commits_path(path)
    with _SNAPSHOT_LOCK:
        return _load_pending_commits_unlocked(target)


def clear_pending_commits(path: str | None = None) -> bool:
    """Remove the pending shutdown commits sidecar once recovery has persisted."""
    if not _is_inmemory():
        return False
    target = pending_commits_path(path)
    with _SNAPSHOT_LOCK:
        if os.path.exists(target):
            os.remove(target)
            return True
        return False
