"""Single-responsibility local snapshot coordination and atomic durable file I/O.

Boundaries:
  - Atomic file persistence: writes to a temp file in the target directory,
    flushes, fsyncs the file descriptor, atomically replaces the destination,
    and fsyncs the parent directory on POSIX platforms. Failures always clean
    up the temp file and propagate the real error.
  - Local snapshot coordination: waits with a bounded deadline (event-driven,
    zero busy-waiting, without holding Store or snapshot locks) while other
    learner-memory commits are mid-mutation, then coalesces concurrent callers
    onto one full-store dump and atomic write once their state is covered.
  - Explicit outcome separation: distinguishes PostgreSQL no-op, written,
    coalesced, mid-commit deferral, and real I/O failure.
"""

from __future__ import annotations

import asyncio
import errno
import math
import os
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

SnapshotSaveStatus = Literal[
    "skipped_postgres",
    "written",
    "coalesced",
    "deferred_mid_commit",
    "io_error",
]

_UNSUPPORTED_DIR_FSYNC_ERRNOS = frozenset(
    {
        errno.EINVAL,
        errno.EBADF,
        errno.ENOSYS,
        getattr(errno, "EOPNOTSUPP", -1),
        getattr(errno, "ENOTSUP", -1),
    }
)


class SnapshotPersistenceError(RuntimeError):
    """Raised when durable persistence of the local learner-memory snapshot fails."""

    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        super().__init__(message)


@dataclass(frozen=True)
class SnapshotSaveResult:
    """Explicit outcome of attempting to persist the local learner-memory snapshot."""

    status: SnapshotSaveStatus
    item_count: int = 0
    error_type: str | None = None
    error: BaseException | None = None

    @property
    def persisted(self) -> bool:
        return self.status in {"written", "coalesced"}


def fsync_directory(directory: str) -> None:
    """Sync the containing directory after os.replace on platforms that support it."""
    if os.name != "posix":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    dir_fd = os.open(directory, flags)
    try:
        os.fsync(dir_fd)
    except OSError as exc:
        if exc.errno in _UNSUPPORTED_DIR_FSYNC_ERRNOS:
            return
        raise
    finally:
        os.close(dir_fd)


def atomic_write_text(
    target_path: str,
    content: str,
    *,
    prefix: str = ".tmp_",
    suffix: str = ".tmp",
) -> None:
    """Atomically write UTF-8 text: same-dir temp -> flush -> fsync -> replace -> dir fsync."""
    directory = os.path.dirname(target_path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=directory, prefix=prefix, suffix=suffix)
    fd_owned_by_file = False
    try:
        handle = os.fdopen(fd, "w", encoding="utf-8")
        fd_owned_by_file = True
        with handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        if not fd_owned_by_file:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise
    fsync_directory(directory)


@dataclass
class _ActiveWrite:
    path: str
    store_id: int | None = None
    dump_ticket: int | None = None
    result: SnapshotSaveResult | None = None
    done: bool = False
    async_waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = field(
        default_factory=list
    )


@dataclass
class _PathState:
    next_ticket: int = 1
    active_write: _ActiveWrite | None = None
    last_written_dump_ticket: int = 0
    last_written_store_id: int | None = None
    last_written_item_count: int = 0


def _signal_async_waiters(
    waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]],
) -> None:
    for loop, event in waiters:
        if not loop.is_closed():
            try:
                loop.call_soon_threadsafe(event.set)
            except RuntimeError:
                pass


def _consume_task_exception(task: asyncio.Task) -> None:
    if not task.cancelled():
        try:
            task.exception()
        except BaseException:
            pass


class LocalSnapshotCoordinator:
    """Coordinates commit-quiescence waiting and single-flight coalesced snapshot flushes.

    Lock hierarchy (strict DAG, never inverted):
      _SNAPSHOT_LOCK -> _STORE_LOCK -> coordinator._lock -> _MEMORY_COMMIT_LIFECYCLE_LOCK
    ``notify_commits_changed()`` must always be invoked after releasing
    ``_MEMORY_COMMIT_LIFECYCLE_LOCK``.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._commit_cond = threading.Condition(self._lock)
        self._write_cond = threading.Condition(self._lock)
        self._commit_async_waiters: set[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()
        self._path_states: dict[str, _PathState] = {}

    def _get_path_state_unlocked(self, normalized_path: str) -> _PathState:
        state = self._path_states.get(normalized_path)
        if state is None:
            state = _PathState()
            self._path_states[normalized_path] = state
        return state

    def notify_commits_changed(self) -> None:
        """Wake all sync and async snapshot waiters observing commit quiescence."""
        with self._lock:
            self._commit_cond.notify_all()
            waiters = list(self._commit_async_waiters)
        _signal_async_waiters(waiters)

    def invalidate_path(self, resolved_path: str) -> None:
        """Invalidate coalescing watermarks after a snapshot load or store replacement."""
        normalized_path = os.path.abspath(resolved_path)
        with self._lock:
            state = self._path_states.get(normalized_path)
            if state is not None:
                state.last_written_store_id = None

    def _mark_dump_started(
        self,
        normalized_path: str,
        active_write: _ActiveWrite,
        store_id: int,
    ) -> None:
        with self._lock:
            path_state = self._get_path_state_unlocked(normalized_path)
            active_write.store_id = store_id
            active_write.dump_ticket = path_state.next_ticket

    def _finish_active_write(
        self,
        path_state: _PathState,
        active_write: _ActiveWrite,
        result: SnapshotSaveResult,
    ) -> None:
        with self._lock:
            active_write.result = result
            active_write.done = True
            if result.status == "written" and active_write.dump_ticket is not None:
                path_state.last_written_dump_ticket = active_write.dump_ticket
                path_state.last_written_store_id = active_write.store_id
                path_state.last_written_item_count = result.item_count
            if path_state.active_write is active_write:
                path_state.active_write = None
            self._write_cond.notify_all()
            waiters = list(active_write.async_waiters)
            active_write.async_waiters.clear()
        _signal_async_waiters(waiters)

    def _wait_for_commits_sync(
        self,
        has_incomplete_commits: Callable[[], bool],
        deadline: float,
    ) -> bool:
        with self._lock:
            while has_incomplete_commits():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._commit_cond.wait(timeout=remaining)
            return True

    async def _wait_for_commits_async(
        self,
        has_incomplete_commits: Callable[[], bool],
        deadline: float,
    ) -> bool:
        loop = asyncio.get_running_loop()
        while True:
            event = asyncio.Event()
            entry = (loop, event)
            with self._lock:
                if not has_incomplete_commits():
                    return True
                self._commit_async_waiters.add(entry)
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return not has_incomplete_commits()
                try:
                    await asyncio.wait_for(event.wait(), timeout=remaining)
                except asyncio.TimeoutError:
                    return not has_incomplete_commits()
            finally:
                with self._lock:
                    self._commit_async_waiters.discard(entry)

    def _run_leader_write(
        self,
        normalized_path: str,
        path_state: _PathState,
        leader_write: _ActiveWrite,
        dump_and_write: Callable[[Callable[[int], None]], SnapshotSaveResult],
    ) -> SnapshotSaveResult:
        def mark_started(store_id: int) -> None:
            self._mark_dump_started(normalized_path, leader_write, store_id)

        try:
            result = dump_and_write(mark_started)
        except BaseException as exc:
            err_res = SnapshotSaveResult(
                status="io_error",
                error_type=type(exc).__name__,
                error=exc,
            )
            self._finish_active_write(path_state, leader_write, err_res)
            raise
        self._finish_active_write(path_state, leader_write, result)
        return result

    @staticmethod
    def _validate_timeout(wait_timeout_seconds: float) -> float:
        timeout = float(wait_timeout_seconds)
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("wait_timeout_seconds must be a finite non-negative number")
        return timeout

    def save_sync(
        self,
        resolved_path: str,
        *,
        has_incomplete_commits: Callable[[], bool],
        current_store_id: Callable[[], int],
        dump_and_write: Callable[[Callable[[int], None]], SnapshotSaveResult],
        wait_timeout_seconds: float = 0.0,
    ) -> SnapshotSaveResult:
        """Synchronously coordinate commit-quiescence wait and coalesced snapshot write."""
        timeout = self._validate_timeout(wait_timeout_seconds)
        normalized_path = os.path.abspath(resolved_path)
        deadline = time.monotonic() + timeout if timeout > 0 else None
        if has_incomplete_commits() and deadline is None:
            return SnapshotSaveResult(status="deferred_mid_commit")

        with self._lock:
            path_state = self._get_path_state_unlocked(normalized_path)
            my_ticket = path_state.next_ticket
            path_state.next_ticket += 1

        while True:
            if has_incomplete_commits():
                if deadline is None or time.monotonic() >= deadline:
                    return SnapshotSaveResult(status="deferred_mid_commit")
                if not self._wait_for_commits_sync(has_incomplete_commits, deadline):
                    return SnapshotSaveResult(status="deferred_mid_commit")

            coalesced_count: int | None = None
            leader_write: _ActiveWrite | None = None
            wait_write: _ActiveWrite | None = None
            with self._lock:
                path_state = self._get_path_state_unlocked(normalized_path)
                if (
                    path_state.last_written_dump_ticket > my_ticket
                    and path_state.last_written_store_id == current_store_id()
                ):
                    coalesced_count = path_state.last_written_item_count
                elif path_state.active_write is None:
                    leader_write = _ActiveWrite(path=normalized_path)
                    path_state.active_write = leader_write
                else:
                    wait_write = path_state.active_write

            if coalesced_count is not None:
                if os.path.exists(normalized_path):
                    return SnapshotSaveResult(status="coalesced", item_count=coalesced_count)
                self.invalidate_path(normalized_path)
                continue

            if leader_write is not None:
                result = self._run_leader_write(
                    normalized_path,
                    path_state,
                    leader_write,
                    dump_and_write,
                )
                if result.status == "deferred_mid_commit":
                    if deadline is not None and time.monotonic() < deadline:
                        continue
                return result

            assert wait_write is not None
            with self._lock:
                while not wait_write.done:
                    self._write_cond.wait()
                completed = wait_write.result
                dump_ticket = wait_write.dump_ticket
                dump_store_id = wait_write.store_id

            if completed is None:
                continue
            covered = (
                dump_ticket is not None
                and my_ticket < dump_ticket
                and dump_store_id == current_store_id()
            )
            if covered:
                if completed.status == "written":
                    return SnapshotSaveResult(
                        status="coalesced",
                        item_count=completed.item_count,
                    )
                if completed.status == "io_error":
                    return completed
            if completed.status == "deferred_mid_commit":
                if deadline is not None and time.monotonic() < deadline:
                    continue
                return completed

    async def save_async(
        self,
        resolved_path: str,
        *,
        has_incomplete_commits: Callable[[], bool],
        current_store_id: Callable[[], int],
        dump_and_write: Callable[[Callable[[int], None]], SnapshotSaveResult],
        wait_timeout_seconds: float = 0.0,
    ) -> SnapshotSaveResult:
        """Asynchronously wait for commit quiescence without blocking threads and coalesce writes."""
        timeout = self._validate_timeout(wait_timeout_seconds)
        normalized_path = os.path.abspath(resolved_path)
        deadline = time.monotonic() + timeout if timeout > 0 else None
        if has_incomplete_commits() and deadline is None:
            return SnapshotSaveResult(status="deferred_mid_commit")

        with self._lock:
            path_state = self._get_path_state_unlocked(normalized_path)
            my_ticket = path_state.next_ticket
            path_state.next_ticket += 1

        while True:
            if has_incomplete_commits():
                if deadline is None or time.monotonic() >= deadline:
                    return SnapshotSaveResult(status="deferred_mid_commit")
                if not await self._wait_for_commits_async(has_incomplete_commits, deadline):
                    return SnapshotSaveResult(status="deferred_mid_commit")

            loop = asyncio.get_running_loop()
            coalesced_count: int | None = None
            leader_write: _ActiveWrite | None = None
            wait_write: _ActiveWrite | None = None
            wait_event: asyncio.Event | None = None

            with self._lock:
                path_state = self._get_path_state_unlocked(normalized_path)
                if (
                    path_state.last_written_dump_ticket > my_ticket
                    and path_state.last_written_store_id == current_store_id()
                ):
                    coalesced_count = path_state.last_written_item_count
                elif path_state.active_write is None:
                    leader_write = _ActiveWrite(path=normalized_path)
                    path_state.active_write = leader_write
                else:
                    wait_write = path_state.active_write
                    wait_event = asyncio.Event()
                    wait_write.async_waiters.append((loop, wait_event))

            if coalesced_count is not None:
                if os.path.exists(normalized_path):
                    return SnapshotSaveResult(status="coalesced", item_count=coalesced_count)
                self.invalidate_path(normalized_path)
                continue

            if leader_write is not None:
                try:
                    worker_task = asyncio.create_task(
                        asyncio.to_thread(
                            self._run_leader_write,
                            normalized_path,
                            path_state,
                            leader_write,
                            dump_and_write,
                        )
                    )
                except BaseException as exc:
                    self._finish_active_write(
                        path_state,
                        leader_write,
                        SnapshotSaveResult(
                            status="io_error",
                            error_type=type(exc).__name__,
                            error=exc,
                        ),
                    )
                    raise
                worker_task.add_done_callback(_consume_task_exception)
                result = await asyncio.shield(worker_task)
                if result.status == "deferred_mid_commit":
                    if deadline is not None and time.monotonic() < deadline:
                        continue
                return result

            assert wait_write is not None and wait_event is not None
            try:
                await wait_event.wait()
            finally:
                with self._lock:
                    try:
                        wait_write.async_waiters.remove((loop, wait_event))
                    except ValueError:
                        pass

            with self._lock:
                completed = wait_write.result
                dump_ticket = wait_write.dump_ticket
                dump_store_id = wait_write.store_id

            if completed is None:
                continue
            covered = (
                dump_ticket is not None
                and my_ticket < dump_ticket
                and dump_store_id == current_store_id()
            )
            if covered:
                if completed.status == "written":
                    return SnapshotSaveResult(
                        status="coalesced",
                        item_count=completed.item_count,
                    )
                if completed.status == "io_error":
                    return completed
            if completed.status == "deferred_mid_commit":
                if deadline is not None and time.monotonic() < deadline:
                    continue
                return completed


snapshot_coordinator = LocalSnapshotCoordinator()
