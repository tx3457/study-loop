"""Pure calculation and deterministic selection helpers for session archiving."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

EpisodeEntry = tuple[str, dict[str, Any]]


@dataclass(frozen=True)
class SessionArchivePlan:
    """Deterministic plan produced from a snapshot of session_briefs entries."""

    raw_episodes: list[EpisodeEntry]
    stale_keys: list[str]
    to_archive: list[EpisodeEntry]


def archive_sort_key(episode: EpisodeEntry) -> tuple[str, str, str]:
    key, value = episode
    return (
        value.get("date") or "",
        value.get("timestamp") or "",
        key,
    )


def build_archive_key(session_ids: Sequence[str]) -> str:
    digest = hashlib.sha256("\x1f".join(session_ids).encode("utf-8")).hexdigest()[:20]
    return f"archive_{digest}"


def aggregate_episodes(
    episodes: Sequence[EpisodeEntry],
    *,
    timestamp: str,
) -> dict[str, Any]:
    values = [value for _, value in episodes]
    session_ids = [str(value.get("session_id") or key) for key, value in episodes]
    dates = sorted(value.get("date", "") for value in values if value.get("date"))
    avg_rate = round(
        sum(value.get("correct_rate", 0) for value in values) / len(values),
        3,
    )
    all_gaps = [gap for value in values for gap in value.get("knowledge_gaps", [])]
    top_gaps = [gap for gap, _ in Counter(all_gaps).most_common(10)]
    period_start = dates[0] if dates else None
    period_end = dates[-1] if dates else None
    return {
        "type": "archive",
        "period": (f"{period_start} ~ {period_end}" if period_start and period_end else "unknown"),
        "period_start": period_start,
        "period_end": period_end,
        # date 供现有历史排序使用，避免 archive 因缺 date 永远排在最前面。
        "date": period_end or "",
        "session_ids": session_ids,
        "session_count": len(session_ids),
        "avg_correct_rate": avg_rate,
        "top_knowledge_gaps": top_gaps,
        "total_questions": sum(value.get("total_questions", 0) for value in values),
        "timestamp": timestamp,
    }


def plan_session_archive(
    items: Sequence[EpisodeEntry],
    *,
    threshold: int,
) -> SessionArchivePlan:
    """Partition raw briefs, identify interrupted-archive leftovers, and pick records to archive."""
    archived_ids = {
        str(session_id)
        for _, value in items
        if value.get("type") == "archive"
        for session_id in (value.get("session_ids") or [])
    }
    raw_episodes: list[EpisodeEntry] = []
    stale_keys: list[str] = []
    active_raw: list[EpisodeEntry] = []
    for key, value in items:
        if value.get("type") == "archive":
            continue
        raw_episodes.append((key, value))
        session_id = str(value.get("session_id") or key)
        if session_id in archived_ids:
            stale_keys.append(key)
            continue
        active_raw.append((key, value))
    if len(active_raw) <= threshold:
        return SessionArchivePlan(raw_episodes, stale_keys, [])
    sorted_raw = sorted(active_raw, key=archive_sort_key)
    return SessionArchivePlan(
        raw_episodes,
        stale_keys,
        sorted_raw[: len(sorted_raw) // 2],
    )
