"""Bounded, owner-isolated developer execution traces for autonomous runs."""

from __future__ import annotations

import asyncio
import copy
import os
import re
import secrets
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from datetime import datetime, timezone


EXECUTION_TRACE_ENABLED_ENV = "STUDYLOOP_EXECUTION_TRACE_ENABLED"
TRACE_ID_HEADER = "X-StudyLoop-Trace-ID"
TRACE_ID_PATTERN = re.compile(r"^trc_[0-9a-f]{32}$")
_TOOL_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_TRUTHY_ENV_VALUES = {"1", "true", "yes", "on"}
_ALLOWED_STEP_STATUSES = {"ok", "error", "timeout", "blocked", "ambiguous", "cancelled"}
_TRACED_ENDPOINTS = {
    "/agent/autonomous": "autonomous",
    "/agent/autonomous/continue": "continue",
}

_active_trace: ContextVar["ActiveExecutionTrace | None"] = ContextVar(
    "studyloop_execution_trace", default=None
)


def execution_trace_enabled() -> bool:
    return os.getenv(EXECUTION_TRACE_ENABLED_ENV, "").strip().casefold() in _TRUTHY_ENV_VALUES


def _safe_tool_name(tool_name: str, *, registered: bool) -> str:
    if not registered:
        return "unregistered_tool"
    if isinstance(tool_name, str) and _TOOL_NAME_PATTERN.fullmatch(tool_name):
        return tool_name
    return "unknown_tool"


@dataclass(frozen=True)
class _StepEntry:
    tool_name: str
    status: str
    retries: int
    duration_ms: float
    start_offset_ms: float
    end_offset_ms: float


class ActiveExecutionTrace:
    """In-flight collector bound to a single authenticated autonomous request."""

    def __init__(
        self,
        *,
        trace_id: str,
        owner_id: str,
        endpoint: str,
        max_steps: int = 64,
        mono_clock=time.monotonic,
        wall_clock=time.time,
    ) -> None:
        self.trace_id = trace_id
        self.owner_id = owner_id
        self.endpoint = endpoint
        self._max_steps = max_steps
        self._mono_clock = mono_clock
        self._started_mono = mono_clock()
        self._started_wall = wall_clock()
        self._lock = threading.Lock()
        self._steps: list[_StepEntry] = []
        self._steps_truncated = False
        self._calls = 0
        self._calls_without_usage = 0
        self._chat_calls = 0
        self._partial_chat = False
        self._prompt_known = False
        self._completion_known = False
        self._attempts: list[dict] = []
        self._attempts_truncated = False
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._embedding_usage_calls = 0
        self._embedding_tokens = 0

    def record_model_usage(
        self,
        *,
        kind: str,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        embedding_tokens: int | None = None,
        has_usage: bool = False,
    ) -> None:
        with self._lock:
            self._calls += 1
            if kind != "embedding":
                self._chat_calls += 1
            if not has_usage:
                self._calls_without_usage += 1
                return
            if kind == "embedding":
                if embedding_tokens is None:
                    self._calls_without_usage += 1
                    return
                self._embedding_usage_calls += 1
                self._embedding_tokens += embedding_tokens
                return
            if prompt_tokens is None and completion_tokens is None:
                self._calls_without_usage += 1
                return
            self._partial_chat |= prompt_tokens is None or completion_tokens is None
            self._prompt_known |= prompt_tokens is not None
            self._completion_known |= completion_tokens is not None
            self._prompt_tokens += prompt_tokens or 0
            self._completion_tokens += completion_tokens or 0

    def record_attempt(self, kind: str, start: float, status: str):
        end = self._mono_clock()
        with self._lock:
            if len(self._attempts) >= self._max_steps:
                self._attempts_truncated = True
                return
            self._attempts.append(
                {
                    "kind": kind,
                    "status": status,
                    "start_offset_ms": round(max(0, start - self._started_mono) * 1000, 1),
                    "duration_ms": round(max(0, end - start) * 1000, 1),
                }
            )

    def record_tool_step(
        self,
        *,
        tool_name: str,
        status: str,
        retries: int = 0,
        duration_ms: float = 0.0,
        start_monotonic: float | None = None,
        end_monotonic: float | None = None,
        registered: bool = True,
    ) -> None:
        now = self._mono_clock()
        end_m = end_monotonic if end_monotonic is not None else now
        if start_monotonic is not None:
            start_m = start_monotonic
            dur_ms = max(0.0, (end_m - start_m) * 1000.0)
        else:
            dur_ms = max(0.0, float(duration_ms))
            start_m = end_m - (dur_ms / 1000.0)
        start_off = max(0.0, (start_m - self._started_mono) * 1000.0)
        end_off = max(start_off, (end_m - self._started_mono) * 1000.0)
        entry = _StepEntry(
            tool_name=_safe_tool_name(tool_name, registered=registered),
            status=status if status in _ALLOWED_STEP_STATUSES else "error",
            retries=max(0, int(retries)),
            duration_ms=round(dur_ms, 1),
            start_offset_ms=round(start_off, 1),
            end_offset_ms=round(end_off, 1),
        )
        with self._lock:
            if len(self._steps) >= self._max_steps:
                self._steps_truncated = True
                return
            self._steps.append(entry)

    def finalize(self, *, http_status: int | None, completed: bool) -> dict:
        wall_ms = round(max(0.0, (self._mono_clock() - self._started_mono) * 1000.0), 1)
        with self._lock:
            steps = list(self._steps)
            steps_truncated = self._steps_truncated
            calls = self._calls
            calls_without_usage = self._calls_without_usage
            attempts = list(self._attempts)
            attempts_truncated = self._attempts_truncated
            chat_calls = self._chat_calls
            partial_chat = self._partial_chat
            prompt_known = self._prompt_known
            completion_known = self._completion_known
            prompt_tokens = self._prompt_tokens
            completion_tokens = self._completion_tokens
            embedding_usage_calls = self._embedding_usage_calls
            embedding_tokens = self._embedding_tokens

        parallel_flags = [False] * len(steps)
        for i, a in enumerate(steps):
            if a.duration_ms <= 0:
                continue
            for j in range(i + 1, len(steps)):
                b = steps[j]
                if b.duration_ms <= 0:
                    continue
                if a.start_offset_ms < b.end_offset_ms and b.start_offset_ms < a.end_offset_ms:
                    parallel_flags[i] = True
                    parallel_flags[j] = True

        if calls == 0:
            usage_status = "none"
        elif calls_without_usage >= calls:
            usage_status = "unknown"
        elif calls_without_usage > 0 or partial_chat:
            usage_status = "partial"
        else:
            usage_status = "complete"

        if completed and http_status is not None and 200 <= http_status < 400:
            trace_status = "ok"
        elif not completed and (http_status is None or http_status < 400):
            trace_status = "incomplete"
        else:
            trace_status = "error"

        return {
            "trace_id": self.trace_id,
            "endpoint": self.endpoint,
            "status": trace_status,
            "http_status": http_status,
            "started_at": datetime.fromtimestamp(self._started_wall, timezone.utc)
            .isoformat()
            .replace("+00:00", "Z"),
            "wall_time_ms": wall_ms,
            "tool_time_sum_ms": round(sum(s.duration_ms for s in steps), 1),
            "has_parallel_steps": any(parallel_flags),
            "model_attempts": attempts,
            "attempts_truncated": attempts_truncated,
            "model_usage": {
                "chat_calls": chat_calls,
                "calls": calls,
                "calls_without_usage": calls_without_usage,
                "usage_status": usage_status,
                "prompt_tokens": prompt_tokens if prompt_known else None,
                "completion_tokens": completion_tokens if completion_known else None,
                "chat_tokens": (prompt_tokens + completion_tokens)
                if prompt_known and not partial_chat
                else None,
                "embedding_tokens": embedding_tokens if embedding_usage_calls > 0 else None,
            },
            "steps": [
                {
                    "tool_name": s.tool_name,
                    "status": s.status,
                    "retries": s.retries,
                    "duration_ms": s.duration_ms,
                    "start_offset_ms": s.start_offset_ms,
                    "end_offset_ms": s.end_offset_ms,
                    "parallel": parallel_flags[idx],
                }
                for idx, s in enumerate(steps)
            ],
            "steps_truncated": steps_truncated,
        }


class ExecutionTraceStore:
    """Bounded, TTL-expiring, owner-isolated in-memory trace store."""

    def __init__(
        self, *, max_entries: int = 128, ttl_seconds: float = 600.0, clock=time.monotonic
    ) -> None:
        self._max_entries = max(1, int(max_entries))
        self._ttl_seconds = max(1.0, float(ttl_seconds))
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[str, float, dict]] = OrderedDict()

    def _prune_locked(self, now: float) -> None:
        expired = [key for key, (_, expires_at, _) in self._entries.items() if expires_at <= now]
        for key in expired:
            self._entries.pop(key, None)

    def put(self, trace_id: str, *, owner_id: str, payload: dict) -> None:
        if not owner_id or not TRACE_ID_PATTERN.fullmatch(trace_id):
            return
        now = self._clock()
        with self._lock:
            self._prune_locked(now)
            self._entries[trace_id] = (owner_id, now + self._ttl_seconds, payload)
            self._entries.move_to_end(trace_id)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def get(self, trace_id: str, *, owner_id: str) -> dict | None:
        if (
            not owner_id
            or not isinstance(trace_id, str)
            or not TRACE_ID_PATTERN.fullmatch(trace_id)
        ):
            return None
        now = self._clock()
        with self._lock:
            self._prune_locked(now)
            entry = self._entries.get(trace_id)
            if entry is None or entry[0] != owner_id:
                return None
            return copy.deepcopy(entry[2])

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


execution_traces = ExecutionTraceStore()


def begin_request_trace(
    method: str | None,
    path: str | None,
    authorization: str | None,
) -> tuple[ActiveExecutionTrace | None, Token[ActiveExecutionTrace | None] | None]:
    """Start an execution trace for an authenticated autonomous POST request."""
    try:
        endpoint = _TRACED_ENDPOINTS.get(path or "") if method == "POST" else None
        if endpoint is None or not execution_trace_enabled():
            return None, None
        from services import auth as auth_service

        if not auth_service.auth_enabled():
            return None, None
        owner_id = auth_service.resolve_subject(authorization)
        if not owner_id:
            return None, None
        trace = ActiveExecutionTrace(
            trace_id=f"trc_{secrets.token_hex(16)}",
            owner_id=owner_id,
            endpoint=endpoint,
        )
        return trace, _active_trace.set(trace)
    except Exception:
        return None, None


def finish_request_trace(
    trace: ActiveExecutionTrace | None,
    token: Token[ActiveExecutionTrace | None] | None,
    *,
    http_status: int | None,
    completed: bool,
) -> None:
    """Finalize and store an active trace; never raises."""
    if token is not None:
        try:
            _active_trace.reset(token)
        except Exception:
            pass
    if trace is None or http_status in {401, 403}:
        return
    try:
        payload = trace.finalize(http_status=http_status, completed=completed)
        execution_traces.put(trace.trace_id, owner_id=trace.owner_id, payload=payload)
    except Exception:
        pass


def record_trace_model_usage(
    *,
    kind: str,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    embedding_tokens: int | None = None,
    has_usage: bool = False,
) -> None:
    trace = _active_trace.get()
    if trace is None:
        return
    try:
        trace.record_model_usage(
            kind=kind,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            embedding_tokens=embedding_tokens,
            has_usage=has_usage,
        )
    except Exception:
        pass


def record_trace_tool_step(
    *,
    tool_name: str,
    status: str,
    retries: int = 0,
    duration_ms: float = 0.0,
    start_monotonic: float | None = None,
    end_monotonic: float | None = None,
    registered: bool = True,
) -> None:
    trace = _active_trace.get()
    if trace is None:
        return
    try:
        trace.record_tool_step(
            tool_name=tool_name,
            status=status,
            retries=retries,
            duration_ms=duration_ms,
            start_monotonic=start_monotonic,
            end_monotonic=end_monotonic,
            registered=registered,
        )
    except Exception:
        pass


@contextmanager
def trace_model_attempt(kind: str | None):
    """Measure one SDK attempt, including timeouts. Never retain arguments or errors."""
    trace = _active_trace.get()
    if trace is None or kind not in {"chat", "structured", "embedding"}:
        yield
        return
    started = time.monotonic()
    status = "error"
    try:
        yield
        status = "ok"
    except TimeoutError:
        status = "timeout"
        raise
    except asyncio.CancelledError:
        status = "cancelled"
        raise
    finally:
        try:
            trace.record_attempt(kind, started, status)
        except Exception:
            pass
