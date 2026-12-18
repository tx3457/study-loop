"""Stage H: Bounded, rebuildable global & per-document session summaries.

Eliminates O(N) full-history scans of ``session_sources`` / ``session_briefs`` on hot
read paths (``get_user_session_count``, ``get_user_profile``, ``build_returning_context``,
``consolidate_session_extras``) while maintaining exact parity with raw history:

- Strict bounded hot records: never stores unbounded session ID lists inside hot summaries
  (only ``recent_window`` <= 10 compact briefs and ``recent_session_ids`` <= 32 dedupe keys).
- Incremental O(1) append for normal in-order writes; out-of-order / late / conflicting
  writes set ``dirty=True`` and trigger a scoped rebuild on next read.
- CAS ``version`` check prevents a slow rebuild from overwriting newer incremental updates.
- Legacy pre-source archives without retained raw sources explicitly set
  ``legacy_archive_gap_unknown=True``.
- Cache read failures fall back cleanly to raw evidence while preserving Stage F controls.

Note on local snapshot write cost: when running without ``DATABASE_URL``, the local
``InMemoryStore`` JSON snapshot still serializes the full store on persist (O(N) write);
PostgreSQL persists only the updated rows.
"""

from __future__ import annotations

import copy
import logging
from datetime import datetime, timezone
from typing import Any

import services.memory as memory

logger = logging.getLogger(__name__)

GLOBAL_SUMMARY_BANK = "memory_summary_global"
DOC_SUMMARY_BANK = "memory_summary_doc"
SUMMARY_META_BANK = "memory_summary_meta"

SUMMARY_RULE_VERSION = 1
RECENT_WINDOW_SIZE = 10
RECENT_DEDUPE_WINDOW = 32
_MAX_GAPS_IN_COMPACT_BRIEF = 5
_MAX_REBUILD_ATTEMPTS = 3


def _meta_key(document_id: str | None) -> str:
    return "global" if document_id is None else f"doc:{document_id}"


def _get_source_generation_sync(user_id: str, document_id: str | None = None) -> int:
    ns = memory._bank_ns(user_id, SUMMARY_META_BANK)
    item = memory.store.get(ns, _meta_key(document_id))
    if item is not None and isinstance(item.value, dict):
        gen = item.value.get("generation", 0)
        if isinstance(gen, int) and not isinstance(gen, bool):
            return gen
    return 0


def _bump_source_generation_sync(user_id: str, document_id: str | None = None) -> int:
    ns = memory._bank_ns(user_id, SUMMARY_META_BANK)
    key = _meta_key(document_id)
    next_gen = _get_source_generation_sync(user_id, document_id) + 1
    memory.store.put(ns, key, {"generation": next_gen, "updated_at": _now_iso()})
    return next_gen


def _run_with_summary_lock(user_id: str, operation):
    """Cross-process CAS guard on PostgreSQL via per-user advisory lock; local RLock otherwise."""
    if memory.DATABASE_URL:
        result: list[Any] = []

        def _wrapped() -> None:
            with memory._store_access_lock():
                result.append(operation())

        memory._run_with_postgres_session_archive_lock(
            user_id,
            memory.DATABASE_URL,
            _wrapped,
        )
        return result[0]
    with memory._store_access_lock():
        return operation()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sort_key_list(brief: dict[str, Any]) -> list[str]:
    timestamp = str(brief.get("timestamp") or "")
    date_part = str(brief.get("date") or timestamp[:10])
    sid = str(brief.get("session_id") or "")
    return [date_part, timestamp, sid]


def _compact_brief(brief: dict[str, Any], *, has_source: bool = True) -> dict[str, Any]:
    """Bounded compact brief representation stored in hot summary recent_window."""
    gaps = [
        str(g).strip()[:160]
        for g in (brief.get("knowledge_gaps") or [])
        if isinstance(g, str) and g.strip()
    ][:_MAX_GAPS_IN_COMPACT_BRIEF]
    rate = brief.get("correct_rate")
    clean_rate = (
        float(rate)
        if isinstance(rate, (int, float)) and not isinstance(rate, bool)
        else None
    )
    return {
        "session_id": str(brief.get("session_id") or ""),
        "document_id": brief.get("document_id"),
        "date": str(brief.get("date") or str(brief.get("timestamp") or "")[:10]),
        "timestamp": str(brief.get("timestamp") or ""),
        "correct_rate": clean_rate,
        "question_type": brief.get("question_type"),
        "knowledge_gaps": gaps,
        "has_source": bool(has_source),
    }


def _is_valid_summary_header(summary: Any) -> bool:
    return (
        isinstance(summary, dict)
        and summary.get("rule_version") == SUMMARY_RULE_VERSION
        and not bool(summary.get("dirty"))
        and isinstance(summary.get("version"), int)
        and isinstance(summary.get("recent_window"), list)
    )


def _compute_global_summary_from_items(
    items: list,
    *,
    previous_version: int,
    source_generation: int = 0,
) -> dict[str, Any]:
    """Build exact global summary matching memory._count_sessions & _average_session_score."""
    total_sessions = memory._count_sessions(items)

    # Mirror _average_session_score exact weighting
    seen_ids: set[str] = set()
    source_ids: set[str] = set()
    raw_by_id: dict[str, tuple[dict[str, Any], bool]] = {}
    weighted_score = 0.0
    scored_count = 0
    legacy_archive_gap_unknown = False

    # First pass: note retained session_sources ids
    for item in items:
        ns = getattr(item, "namespace", ())
        val = item.value if isinstance(item.value, dict) else {}
        if len(ns) >= 3 and ns[2] == "session_sources" and val.get("type") != "archive":
            sid = str(val.get("session_id") or item.key)
            source_ids.add(sid)

    for item in items:
        val = item.value if isinstance(item.value, dict) else {}
        if val.get("type") == "archive":
            covered_ids = val.get("session_ids") or []
            if not covered_ids:
                # Pre-source legacy archive without individual session IDs
                legacy_archive_gap_unknown = True
                count = val.get("session_count")
                avg = val.get("avg_correct_rate")
                if (
                    isinstance(count, int)
                    and not isinstance(count, bool)
                    and count > 0
                    and isinstance(avg, (int, float))
                    and not isinstance(avg, bool)
                ):
                    weighted_score += float(avg) * count
                    scored_count += count
            else:
                if any(str(cid) not in source_ids for cid in covered_ids):
                    legacy_archive_gap_unknown = True
            continue

        sid = str(val.get("session_id") or item.key)
        is_src = sid in source_ids
        if sid not in raw_by_id or is_src:
            raw_by_id[sid] = (val, is_src)
        if sid in seen_ids:
            continue
        seen_ids.add(sid)
        rate = val.get("correct_rate")
        if isinstance(rate, (int, float)) and not isinstance(rate, bool):
            weighted_score += float(rate)
            scored_count += 1

    ordered = sorted(
        raw_by_id.values(),
        key=lambda pair: memory._brief_sort_key(pair[0]),
        reverse=True,
    )
    recent_window = [
        _compact_brief(brief, has_source=has_src)
        for brief, has_src in ordered[:RECENT_WINDOW_SIZE]
    ]
    recent_ids = [
        str(brief.get("session_id") or "")
        for brief, _ in ordered[:RECENT_DEDUPE_WINDOW]
        if brief.get("session_id")
    ]
    watermark = _sort_key_list(ordered[0][0]) if ordered else ["", "", ""]
    avg_rate = round(weighted_score / scored_count, 3) if scored_count else None

    return {
        "rule_version": SUMMARY_RULE_VERSION,
        "version": previous_version + 1,
        "source_generation": source_generation,
        "dirty": False,
        "total_sessions": total_sessions,
        "scored_count": scored_count,
        "weighted_score_sum": round(weighted_score, 6),
        "average_correct_rate": avg_rate,
        "legacy_archive_gap_unknown": legacy_archive_gap_unknown,
        "watermark_key": watermark,
        "recent_window": recent_window,
        "recent_session_ids": recent_ids,
        "updated_at": _now_iso(),
    }


def _compute_doc_summary_from_items(
    document_id: str,
    sources: list,
    working: list,
    *,
    previous_version: int,
    source_generation: int = 0,
) -> dict[str, Any]:
    """Build exact per-document summary with bounded recent_window and type_perf EMA."""
    source_ids: set[str] = set()
    by_id: dict[str, tuple[dict[str, Any], bool]] = {}

    for item in working:
        val = item.value if isinstance(item.value, dict) else {}
        if val.get("type") == "archive" or val.get("document_id") != document_id:
            continue
        sid = str(val.get("session_id") or item.key)
        by_id[sid] = (val, False)

    for item in sources:
        val = item.value if isinstance(item.value, dict) else {}
        if val.get("type") == "archive" or val.get("document_id") != document_id:
            continue
        sid = str(val.get("session_id") or item.key)
        source_ids.add(sid)
        by_id[sid] = (val, True)

    # Descending order matches _get_session_briefs_sync
    desc_ordered = sorted(
        by_id.values(),
        key=lambda pair: memory._brief_sort_key(pair[0]),
        reverse=True,
    )
    asc_ordered = list(reversed(desc_ordered))

    scored_count = 0
    weighted_score = 0.0
    type_perf: dict[str, dict[str, Any]] = {}
    for brief, _ in asc_ordered:
        rate = brief.get("correct_rate")
        if isinstance(rate, (int, float)) and not isinstance(rate, bool):
            f_rate = float(rate)
            weighted_score += f_rate
            scored_count += 1
            kind = brief.get("question_type")
            if kind in {"choice", "true_false", "short_answer"}:
                before = type_perf.get(kind)
                type_perf[kind] = {
                    "n": before["n"] + 1 if before else 1,
                    "avg": round(before["avg"] * 0.6 + f_rate * 0.4, 3) if before else f_rate,
                }

    recent_window = [
        _compact_brief(brief, has_source=has_src)
        for brief, has_src in desc_ordered[:RECENT_WINDOW_SIZE]
    ]
    recent_ids = [
        str(brief.get("session_id") or "")
        for brief, _ in desc_ordered[:RECENT_DEDUPE_WINDOW]
        if brief.get("session_id")
    ]
    watermark = _sort_key_list(desc_ordered[0][0]) if desc_ordered else ["", "", ""]
    avg_rate = round(weighted_score / scored_count, 3) if scored_count else None

    return {
        "document_id": document_id,
        "rule_version": SUMMARY_RULE_VERSION,
        "version": previous_version + 1,
        "source_generation": source_generation,
        "dirty": False,
        "session_count": len(desc_ordered),
        "scored_count": scored_count,
        "weighted_score_sum": round(weighted_score, 6),
        "average_correct_rate": avg_rate,
        "type_perf": type_perf,
        "watermark_key": watermark,
        "recent_window": recent_window,
        "recent_session_ids": recent_ids,
        "updated_at": _now_iso(),
    }


def commit_rebuilt_global_summary_sync(
    user_id: str,
    *,
    expected_version: int,
    summary: dict[str, Any],
    expected_generation: int | None = None,
) -> bool:
    """CAS write for rebuilt global summary so a slow rebuild never overwrites a newer version."""
    ns = memory._bank_ns(user_id, GLOBAL_SUMMARY_BANK)

    def _commit() -> bool:
        existing_item = memory.store.get(ns, "current")
        current_ver = (
            int(existing_item.value.get("version", 0))
            if existing_item and isinstance(existing_item.value, dict)
            else 0
        )
        if current_ver != expected_version:
            return False
        current_gen = _get_source_generation_sync(user_id, None)
        if expected_generation is not None and current_gen != expected_generation:
            return False
        payload = copy.deepcopy(summary)
        payload["version"] = current_ver + 1
        payload["source_generation"] = current_gen
        payload["dirty"] = False
        memory.store.put(ns, "current", payload)
        return True

    return _run_with_summary_lock(user_id, _commit)


def commit_rebuilt_doc_summary_sync(
    user_id: str,
    document_id: str,
    *,
    expected_version: int,
    summary: dict[str, Any],
    expected_generation: int | None = None,
) -> bool:
    """CAS write for rebuilt document summary so a slow rebuild never overwrites a newer version."""
    ns = memory._bank_ns(user_id, DOC_SUMMARY_BANK)

    def _commit() -> bool:
        existing_item = memory.store.get(ns, document_id)
        current_ver = (
            int(existing_item.value.get("version", 0))
            if existing_item and isinstance(existing_item.value, dict)
            else 0
        )
        if current_ver != expected_version:
            return False
        current_gen = _get_source_generation_sync(user_id, document_id)
        if expected_generation is not None and current_gen != expected_generation:
            return False
        payload = copy.deepcopy(summary)
        payload["version"] = current_ver + 1
        payload["source_generation"] = current_gen
        payload["dirty"] = False
        memory.store.put(ns, document_id, payload)
        return True

    return _run_with_summary_lock(user_id, _commit)


def _mark_summary_dirty_unlocked(ns: tuple, key: str) -> tuple[bool, int]:
    """Mark an existing summary dirty in-place and bump its version. Caller holds user lock."""
    item = memory.store.get(ns, key)
    if item is None or not isinstance(item.value, dict):
        return False, 0
    dirty_copy = copy.deepcopy(item.value)
    next_ver = int(dirty_copy.get("version", 0)) + 1
    dirty_copy["dirty"] = True
    dirty_copy["version"] = next_ver
    dirty_copy["updated_at"] = _now_iso()
    memory.store.put(ns, key, dirty_copy)
    return True, next_ver


def invalidate_summaries_for_migration_sync(
    user_id: str,
    document_ids: set[str] | list[str] = (),
) -> None:
    """Invalidate existing global & affected document summaries after legacy migration.

    Caller holds the user lock.
    """
    _bump_source_generation_sync(user_id, None)
    _mark_summary_dirty_unlocked(memory._bank_ns(user_id, GLOBAL_SUMMARY_BANK), "current")
    doc_ns = memory._bank_ns(user_id, DOC_SUMMARY_BANK)
    for doc_id in document_ids:
        if isinstance(doc_id, str) and doc_id:
            _bump_source_generation_sync(user_id, doc_id)
            _mark_summary_dirty_unlocked(doc_ns, doc_id)


def prepare_session_summary_write_sync(
    user_id: str,
    brief: dict[str, Any],
) -> dict[str, Any]:
    """Record recoverable dirty state & pre-write generation BEFORE persisting raw session sources.

    Caller holds the user lock (local RLock and PG advisory lock on PostgreSQL).
    """
    g_ns = memory._bank_ns(user_id, GLOBAL_SUMMARY_BANK)
    prev_g_gen = _get_source_generation_sync(user_id, None)
    g_item = memory.store.get(g_ns, "current")
    g_base = (
        copy.deepcopy(g_item.value)
        if g_item is not None
        and _is_valid_summary_header(g_item.value)
        and int(g_item.value.get("source_generation", 0)) == prev_g_gen
        else None
    )
    g_had_existing, g_dirty_ver = _mark_summary_dirty_unlocked(g_ns, "current")
    g_gen = _bump_source_generation_sync(user_id, None)

    doc_id = brief.get("document_id")
    valid_doc_id = doc_id if isinstance(doc_id, str) and doc_id else None
    d_base = None
    d_had_existing = False
    d_dirty_ver = 0
    d_gen = 0
    if valid_doc_id is not None:
        d_ns = memory._bank_ns(user_id, DOC_SUMMARY_BANK)
        prev_d_gen = _get_source_generation_sync(user_id, valid_doc_id)
        d_item = memory.store.get(d_ns, valid_doc_id)
        d_base = (
            copy.deepcopy(d_item.value)
            if d_item is not None
            and _is_valid_summary_header(d_item.value)
            and int(d_item.value.get("source_generation", 0)) == prev_d_gen
            else None
        )
        d_had_existing, d_dirty_ver = _mark_summary_dirty_unlocked(d_ns, valid_doc_id)
        d_gen = _bump_source_generation_sync(user_id, valid_doc_id)

    return {
        "global_base": g_base,
        "global_had_existing": g_had_existing,
        "global_dirty_version": g_dirty_ver,
        "global_generation": g_gen,
        "doc_id": valid_doc_id,
        "doc_base": d_base,
        "doc_had_existing": d_had_existing,
        "doc_dirty_version": d_dirty_ver,
        "doc_generation": d_gen,
    }


def finish_session_summary_write_sync(
    user_id: str,
    brief: dict[str, Any],
    write_token: dict[str, Any],
) -> dict[str, Any]:
    """Bump post-write source generation AFTER raw session sources/briefs are persisted.

    The pre/post double bump guarantees no concurrent reader can observe a generation
    without also observing the corresponding raw source.
    """
    updated = dict(write_token)
    updated["global_generation"] = _bump_source_generation_sync(user_id, None)
    doc_id = updated.get("doc_id")
    if isinstance(doc_id, str) and doc_id:
        updated["doc_generation"] = _bump_source_generation_sync(user_id, doc_id)
    return updated


def _apply_brief_to_global_sync(
    user_id: str,
    brief: dict[str, Any],
    *,
    has_source: bool,
    base_summary: dict[str, Any] | None = None,
    dirty_version: int | None = None,
    target_generation: int | None = None,
) -> None:
    ns = memory._bank_ns(user_id, GLOBAL_SUMMARY_BANK)
    if base_summary is not None:
        cur = copy.deepcopy(base_summary)
        base_ver = dirty_version if dirty_version is not None else int(cur.get("version", 0))
    else:
        if dirty_version is not None:
            # Summary existed and was already dirty/stale prior to this write; leave dirty.
            return
        item = memory.store.get(ns, "current")
        if item is None or not isinstance(item.value, dict):
            # Not yet built; let next read rebuild accurately (or leave absent)
            return
        cur = copy.deepcopy(item.value)
        if not _is_valid_summary_header(cur):
            cur["dirty"] = True
            cur["version"] = int(cur.get("version", 0)) + 1
            memory.store.put(ns, "current", cur)
            return
        base_ver = int(cur.get("version", 0))

    sid = str(brief.get("session_id") or "")
    recent_ids = list(cur.get("recent_session_ids") or [])
    new_key = _sort_key_list(brief)
    watermark = list(cur.get("watermark_key") or ["", "", ""])

    # Duplicate or out-of-order late arrival -> mark dirty for exact scoped rebuild
    if (sid and sid in recent_ids) or new_key < watermark:
        cur["dirty"] = True
        cur["version"] = base_ver + 1
        cur["updated_at"] = _now_iso()
        memory.store.put(ns, "current", cur)
        return

    # Normal in-order incremental O(1) update
    cur["total_sessions"] = int(cur.get("total_sessions", 0)) + 1
    rate = brief.get("correct_rate")
    if isinstance(rate, (int, float)) and not isinstance(rate, bool):
        scored_count = int(cur.get("scored_count", 0)) + 1
        weighted_sum = float(cur.get("weighted_score_sum", 0.0)) + float(rate)
        cur["scored_count"] = scored_count
        cur["weighted_score_sum"] = round(weighted_sum, 6)
        cur["average_correct_rate"] = round(weighted_sum / scored_count, 3)

    compact = _compact_brief(brief, has_source=has_source)
    window = [compact, *(cur.get("recent_window") or [])]
    window.sort(key=memory._brief_sort_key, reverse=True)
    cur["recent_window"] = window[:RECENT_WINDOW_SIZE]
    if sid:
        recent_ids = [sid, *[x for x in recent_ids if x != sid]][:RECENT_DEDUPE_WINDOW]
        cur["recent_session_ids"] = recent_ids
    cur["watermark_key"] = new_key
    cur["dirty"] = False
    cur["version"] = base_ver + 1
    cur["source_generation"] = (
        target_generation
        if target_generation is not None
        else _get_source_generation_sync(user_id, None)
    )
    cur["updated_at"] = _now_iso()
    memory.store.put(ns, "current", cur)


def _apply_brief_to_doc_sync(
    user_id: str,
    brief: dict[str, Any],
    *,
    has_source: bool,
    base_summary: dict[str, Any] | None = None,
    dirty_version: int | None = None,
    target_generation: int | None = None,
) -> None:
    doc_id = brief.get("document_id")
    if not isinstance(doc_id, str) or not doc_id:
        return
    ns = memory._bank_ns(user_id, DOC_SUMMARY_BANK)
    if base_summary is not None:
        cur = copy.deepcopy(base_summary)
        base_ver = dirty_version if dirty_version is not None else int(cur.get("version", 0))
    else:
        if dirty_version is not None:
            return
        item = memory.store.get(ns, doc_id)
        if item is None or not isinstance(item.value, dict):
            return
        cur = copy.deepcopy(item.value)
        if not _is_valid_summary_header(cur):
            cur["dirty"] = True
            cur["version"] = int(cur.get("version", 0)) + 1
            memory.store.put(ns, doc_id, cur)
            return
        base_ver = int(cur.get("version", 0))

    sid = str(brief.get("session_id") or "")
    recent_ids = list(cur.get("recent_session_ids") or [])
    new_key = _sort_key_list(brief)
    watermark = list(cur.get("watermark_key") or ["", "", ""])

    if (sid and sid in recent_ids) or new_key < watermark:
        cur["dirty"] = True
        cur["version"] = base_ver + 1
        cur["updated_at"] = _now_iso()
        memory.store.put(ns, doc_id, cur)
        return

    cur["session_count"] = int(cur.get("session_count", 0)) + 1
    rate = brief.get("correct_rate")
    if isinstance(rate, (int, float)) and not isinstance(rate, bool):
        f_rate = float(rate)
        scored_count = int(cur.get("scored_count", 0)) + 1
        weighted_sum = float(cur.get("weighted_score_sum", 0.0)) + f_rate
        cur["scored_count"] = scored_count
        cur["weighted_score_sum"] = round(weighted_sum, 6)
        cur["average_correct_rate"] = round(weighted_sum / scored_count, 3)
        kind = brief.get("question_type")
        if kind in {"choice", "true_false", "short_answer"}:
            tp = dict(cur.get("type_perf") or {})
            before = tp.get(kind)
            tp[kind] = {
                "n": before["n"] + 1 if before else 1,
                "avg": round(before["avg"] * 0.6 + f_rate * 0.4, 3) if before else f_rate,
            }
            cur["type_perf"] = tp

    compact = _compact_brief(brief, has_source=has_source)
    window = [compact, *(cur.get("recent_window") or [])]
    window.sort(key=memory._brief_sort_key, reverse=True)
    cur["recent_window"] = window[:RECENT_WINDOW_SIZE]
    if sid:
        recent_ids = [sid, *[x for x in recent_ids if x != sid]][:RECENT_DEDUPE_WINDOW]
        cur["recent_session_ids"] = recent_ids
    cur["watermark_key"] = new_key
    cur["dirty"] = False
    cur["version"] = base_ver + 1
    cur["source_generation"] = (
        target_generation
        if target_generation is not None
        else _get_source_generation_sync(user_id, doc_id)
    )
    cur["updated_at"] = _now_iso()
    memory.store.put(ns, doc_id, cur)


def apply_session_to_summaries_sync(
    user_id: str,
    brief: dict[str, Any],
    *,
    has_source: bool = True,
    write_token: dict[str, Any] | None = None,
) -> None:
    """Called inside memory._append_session_brief_sync under user lock.

    Each summary is updated independently; if either fails, the pre-write dirty mark
    and generation bump guarantee recovery on next read or replay.
    """
    try:
        if write_token is not None and write_token.get("global_had_existing"):
            _apply_brief_to_global_sync(
                user_id,
                brief,
                has_source=has_source,
                base_summary=write_token.get("global_base"),
                dirty_version=write_token.get("global_dirty_version"),
                target_generation=write_token.get("global_generation"),
            )
        else:
            _apply_brief_to_global_sync(user_id, brief, has_source=has_source)
    except Exception as exc:
        logger.warning(
            "[memory_summaries] incremental global summary update failed: error_type=%s",
            type(exc).__name__,
        )

    try:
        if write_token is not None and write_token.get("doc_had_existing"):
            _apply_brief_to_doc_sync(
                user_id,
                brief,
                has_source=has_source,
                base_summary=write_token.get("doc_base"),
                dirty_version=write_token.get("doc_dirty_version"),
                target_generation=write_token.get("doc_generation"),
            )
        else:
            _apply_brief_to_doc_sync(user_id, brief, has_source=has_source)
    except Exception as exc:
        logger.warning(
            "[memory_summaries] incremental doc summary update failed: error_type=%s",
            type(exc).__name__,
        )


def _summary_needs_repair(
    summary: Any,
    current_gen: int,
    brief: dict[str, Any],
) -> bool:
    if not _is_valid_summary_header(summary):
        return True
    if int(summary.get("source_generation", 0)) != current_gen:
        return True
    sid = str(brief.get("session_id") or "")
    recent_ids = summary.get("recent_session_ids") or []
    if sid and sid not in recent_ids:
        new_key = _sort_key_list(brief)
        watermark = list(summary.get("watermark_key") or ["", "", ""])
        if new_key >= watermark or len(recent_ids) < RECENT_DEDUPE_WINDOW:
            return True
    return False


def ensure_session_applied_to_summaries_sync(
    user_id: str,
    brief: dict[str, Any],
    *,
    has_source: bool = True,
) -> None:
    """Called on replay of an existing session brief under the caller's user lock.

    Verifies both global and document summaries reflect this session; repairs any
    dirty/stale summary directly under the already-held lock (avoiding nested PG locks).
    """
    _ = has_source
    g_ns = memory._bank_ns(user_id, GLOBAL_SUMMARY_BANK)
    g_item = memory.store.get(g_ns, "current")
    if g_item is not None:
        g_gen = _get_source_generation_sync(user_id, None)
        if _summary_needs_repair(g_item.value, g_gen, brief):
            try:
                cur_ver = (
                    int(g_item.value.get("version", 0))
                    if isinstance(g_item.value, dict)
                    else 0
                )
                items = (
                    memory._search_all_items(memory._bank_ns(user_id, "session_briefs"))
                    + memory._search_all_items(memory._bank_ns(user_id, "session_sources"))
                )
                rebuilt = _compute_global_summary_from_items(
                    items,
                    previous_version=cur_ver,
                    source_generation=g_gen,
                )
                memory.store.put(g_ns, "current", rebuilt)
            except Exception as exc:
                _mark_summary_dirty_unlocked(g_ns, "current")
                logger.warning(
                    "[memory_summaries] replay global summary repair failed: error_type=%s",
                    type(exc).__name__,
                )

    doc_id = brief.get("document_id")
    if isinstance(doc_id, str) and doc_id:
        d_ns = memory._bank_ns(user_id, DOC_SUMMARY_BANK)
        d_item = memory.store.get(d_ns, doc_id)
        if d_item is not None:
            d_gen = _get_source_generation_sync(user_id, doc_id)
            if _summary_needs_repair(d_item.value, d_gen, brief):
                try:
                    cur_ver = (
                        int(d_item.value.get("version", 0))
                        if isinstance(d_item.value, dict)
                        else 0
                    )
                    sources = memory._search_all_items(
                        memory._bank_ns(user_id, "session_sources"),
                        event_filter={"document_id": doc_id},
                    )
                    working = memory._search_all_items(
                        memory._bank_ns(user_id, "session_briefs"),
                        event_filter={"document_id": doc_id},
                    )
                    rebuilt = _compute_doc_summary_from_items(
                        doc_id,
                        sources,
                        working,
                        previous_version=cur_ver,
                        source_generation=d_gen,
                    )
                    memory.store.put(d_ns, doc_id, rebuilt)
                except Exception as exc:
                    _mark_summary_dirty_unlocked(d_ns, doc_id)
                    logger.warning(
                        "[memory_summaries] replay doc summary repair failed: error_type=%s",
                        type(exc).__name__,
                    )


def get_or_rebuild_global_summary_sync(user_id: str) -> dict[str, Any]:
    """Return bounded global summary in O(1) on cache hit; rebuild on miss/dirty with CAS guard."""
    memory._maybe_migrate_legacy_sync(user_id)
    ns = memory._bank_ns(user_id, GLOBAL_SUMMARY_BANK)
    rebuilt: dict[str, Any] | None = None
    for _ in range(_MAX_REBUILD_ATTEMPTS):
        with memory._store_access_lock():
            current_gen = _get_source_generation_sync(user_id, None)
            existing = memory.store.get(ns, "current")
            if (
                existing is not None
                and _is_valid_summary_header(existing.value)
                and int(existing.value.get("source_generation", 0)) == current_gen
            ):
                return copy.deepcopy(existing.value)
            start_version = (
                int(existing.value.get("version", 0))
                if existing is not None and isinstance(existing.value, dict)
                else 0
            )

        # Scoped rebuild from raw sources & briefs
        with memory._store_access_lock():
            items = (
                memory._search_all_items(memory._bank_ns(user_id, "session_briefs"))
                + memory._search_all_items(memory._bank_ns(user_id, "session_sources"))
            )
        rebuilt = _compute_global_summary_from_items(
            items,
            previous_version=start_version,
            source_generation=current_gen,
        )
        committed = commit_rebuilt_global_summary_sync(
            user_id,
            expected_version=start_version,
            expected_generation=current_gen,
            summary=rebuilt,
        )
        if committed:
            return rebuilt

    with memory._store_access_lock():
        current_gen = _get_source_generation_sync(user_id, None)
        existing = memory.store.get(ns, "current")
        if (
            existing is not None
            and _is_valid_summary_header(existing.value)
            and int(existing.value.get("source_generation", 0)) == current_gen
        ):
            return copy.deepcopy(existing.value)
    assert rebuilt is not None
    return rebuilt


def get_or_rebuild_doc_summary_sync(user_id: str, document_id: str) -> dict[str, Any]:
    """Return bounded document summary in O(1) on cache hit; rebuild scoped to document on miss/dirty."""
    memory._maybe_migrate_legacy_sync(user_id)
    ns = memory._bank_ns(user_id, DOC_SUMMARY_BANK)
    rebuilt: dict[str, Any] | None = None
    for _ in range(_MAX_REBUILD_ATTEMPTS):
        with memory._store_access_lock():
            current_gen = _get_source_generation_sync(user_id, document_id)
            existing = memory.store.get(ns, document_id)
            if (
                existing is not None
                and _is_valid_summary_header(existing.value)
                and int(existing.value.get("source_generation", 0)) == current_gen
            ):
                return copy.deepcopy(existing.value)
            start_version = (
                int(existing.value.get("version", 0))
                if existing is not None and isinstance(existing.value, dict)
                else 0
            )

        with memory._store_access_lock():
            sources = memory._search_all_items(
                memory._bank_ns(user_id, "session_sources"),
                event_filter={"document_id": document_id},
            )
            working = memory._search_all_items(
                memory._bank_ns(user_id, "session_briefs"),
                event_filter={"document_id": document_id},
            )
        rebuilt = _compute_doc_summary_from_items(
            document_id,
            sources,
            working,
            previous_version=start_version,
            source_generation=current_gen,
        )
        committed = commit_rebuilt_doc_summary_sync(
            user_id,
            document_id,
            expected_version=start_version,
            expected_generation=current_gen,
            summary=rebuilt,
        )
        if committed:
            return rebuilt

    with memory._store_access_lock():
        current_gen = _get_source_generation_sync(user_id, document_id)
        existing = memory.store.get(ns, document_id)
        if (
            existing is not None
            and _is_valid_summary_header(existing.value)
            and int(existing.value.get("source_generation", 0)) == current_gen
        ):
            return copy.deepcopy(existing.value)
    assert rebuilt is not None
    return rebuilt


async def get_or_rebuild_global_summary(user_id: str) -> dict[str, Any]:
    return await memory._run_store_io(
        lambda: get_or_rebuild_global_summary_sync(user_id),
        operation_name="get_or_rebuild_global_summary",
    )


async def get_or_rebuild_doc_summary(user_id: str, document_id: str) -> dict[str, Any]:
    return await memory._run_store_io(
        lambda: get_or_rebuild_doc_summary_sync(user_id, document_id),
        operation_name="get_or_rebuild_doc_summary",
    )
