"""Single-responsibility weak-point canonicalization, aggregation, and exact identity helpers.

Shared by ``services.memory`` and ``services.learner_preferences`` so weak-point
merging, document provenance, occurrence counting, and exact action identifiers
remain consistent without mutating raw ``weak_points``, ``error_log``, or
``review_schedule`` records.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from typing import Any

WEAK_POINT_ID_PATTERN = r"^wp_[0-9a-f]{32}$"
WEAK_POINT_ID_RE = re.compile(WEAK_POINT_ID_PATTERN)
DISPLAY_WEAK_POINT_MAX_CHARS = 200
ACTION_WEAK_POINT_MAX_CHARS = 2048


def normalize_document_id(document_id: object) -> str | None:
    """Normalize blank strings to ``None`` while preserving non-empty document IDs."""
    if isinstance(document_id, str):
        cleaned = document_id.strip()
        if cleaned:
            return cleaned
    return None


def make_weak_point_id(document_id: str | None, point: str) -> str:
    """Return a stable, collision-free identifier for ``(document_id, point)``."""
    payload = json.dumps(
        [normalize_document_id(document_id), (point or "").strip()],
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return f"wp_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:32]}"


def display_weak_point_text(
    point: str,
    *,
    max_chars: int = DISPLAY_WEAK_POINT_MAX_CHARS,
) -> tuple[str, bool]:
    """Return ``(bounded_display_text, was_truncated)`` without altering source identity."""
    clean = (point or "").strip()
    if len(clean) > max_chars:
        return clean[:max_chars], True
    return clean, False


def _positive_int(value: object, default: int = 1) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return default


def aggregate_active_weak_points(
    entries: Sequence[dict[str, Any]],
    concept_state: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Merge active weak points sharing a confirmed same-document concept alias.

    Preserves ``document_id``, sums ``occurrences``, and retains the latest
    ``last_seen`` timestamp without mutating raw entries.
    """
    from services.concept_identity import resolve_confirmed_point

    grouped: dict[tuple[str | None, str], dict[str, Any]] = {}
    order: list[tuple[str | None, str]] = []

    for entry in entries:
        if not isinstance(entry, dict) or entry.get("status") == "resolved":
            continue
        raw_point = entry.get("point")
        if not isinstance(raw_point, str) or not raw_point.strip():
            continue
        entry_doc = normalize_document_id(entry.get("document_id"))
        cid, canonical = resolve_confirmed_point(
            concept_state,
            document_id=entry_doc,
            point=raw_point,
        )
        dedup_key = (entry_doc, cid or canonical)
        occ = _positive_int(entry.get("occurrences"), 1)
        last_seen = str(entry.get("last_seen") or entry.get("ts") or "") or None
        first_seen = str(entry.get("first_seen") or entry.get("ts") or "") or None

        existing = grouped.get(dedup_key)
        if existing is None:
            order.append(dedup_key)
            grouped[dedup_key] = {
                "point": canonical,
                "document_id": entry_doc,
                "occurrences": occ,
                "last_seen": last_seen,
                "first_seen": first_seen,
                "status": "active",
                "concept_id": cid,
            }
        else:
            existing["occurrences"] += occ
            if last_seen and (not existing["last_seen"] or last_seen > existing["last_seen"]):
                existing["last_seen"] = last_seen
            if first_seen and (not existing["first_seen"] or first_seen < existing["first_seen"]):
                existing["first_seen"] = first_seen

    return [grouped[key] for key in order]


def canonicalize_active_weak_points(
    entries: Sequence[dict[str, Any]],
    concept_state: dict[str, Any] | None,
) -> list[tuple[str | None, str]]:
    """Backward-compatible ``(document_id, canonical_point)`` view over active weak points."""
    return [
        (item["document_id"], item["point"])
        for item in aggregate_active_weak_points(entries, concept_state)
    ]


def build_scoped_weak_point_entries(
    points: Sequence[dict[str, Any]],
    concept_state: dict[str, Any] | None,
    *,
    document_id: str | None = None,
    global_only: bool = False,
) -> list[dict[str, Any]]:
    """Return recency-ordered, alias-merged active weak points retaining provenance and stats."""
    ordered = sorted(
        (entry for entry in points if isinstance(entry, dict)),
        key=lambda e: str(e.get("last_seen") or e.get("ts") or ""),
        reverse=True,
    )
    entries: list[dict[str, Any]] = []
    for item in aggregate_active_weak_points(ordered, concept_state):
        entry_doc = item["document_id"]
        if document_id is not None:
            if entry_doc not in (document_id, None):
                continue
            source = "document" if entry_doc == document_id else "legacy"
        elif global_only:
            if entry_doc is not None:
                continue
            source = "legacy"
        else:
            source = "document" if entry_doc is not None else "legacy"
        entries.append(
            {
                "point": item["point"],
                "document_id": entry_doc,
                "source": source,
                "occurrences": item["occurrences"],
                "last_seen": item["last_seen"],
            }
        )
    return entries


def aggregate_unresolved_errors(
    errors: Sequence[dict[str, Any]],
    concept_state: dict[str, Any] | None,
    *,
    document_id: str | None = None,
) -> tuple[dict[tuple[str | None, str], int], dict[tuple[str | None, str], str]]:
    """Count unresolved errors and latest timestamps using confirmed same-document concept mapping."""
    from services.concept_identity import resolve_confirmed_point

    error_counts: dict[tuple[str | None, str], int] = {}
    error_last_seen: dict[tuple[str | None, str], str] = {}
    for err in errors:
        if not isinstance(err, dict) or err.get("resolved") or err.get("resolved_at"):
            continue
        gap = (err.get("knowledge_gap") or "").strip()
        if not gap:
            continue
        doc = normalize_document_id(err.get("document_id"))
        if document_id is not None and doc not in (document_id, None):
            continue
        stem = (err.get("question") or "").strip() or None
        _, canonical = resolve_confirmed_point(
            concept_state,
            document_id=doc,
            point=gap,
            stem_text=stem,
        )
        key = (doc, canonical)
        error_counts[key] = error_counts.get(key, 0) + 1
        ts = str(err.get("timestamp") or "")
        if ts > error_last_seen.get(key, ""):
            error_last_seen[key] = ts
    return error_counts, error_last_seen


def aggregate_effective_due_dates(
    effective_schedule_entries: Sequence[tuple[str, dict[str, Any]]],
    *,
    document_id: str | None = None,
) -> dict[tuple[str | None, str], str]:
    """Extract earliest effective SRS due date per ``(document_id, canonical_point)``."""
    due_by_point: dict[tuple[str | None, str], str] = {}
    for _, item in effective_schedule_entries:
        if not isinstance(item, dict):
            continue
        pt = (item.get("point") or "").strip()
        if not pt:
            continue
        doc = normalize_document_id(item.get("document_id"))
        if document_id is not None and doc not in (document_id, None):
            continue
        due_on = str(item.get("due") or "")
        key = (doc, pt)
        if due_on and (key not in due_by_point or due_on < due_by_point[key]):
            due_by_point[key] = due_on
    return due_by_point
