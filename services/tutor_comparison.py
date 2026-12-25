"""Redacted, read-only attempt comparison for the private tutor agent."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from services.learner_preferences import (
    get_memory_controls_fail_closed,
    is_document_personalization_paused,
    is_weak_point_ignored,
)
from services.learning_knowledge import learning_knowledge_service


_MAX_UTF8_BYTES = 1500


def _scope(value: Any, *, limit: int = 256) -> str:
    if not isinstance(value, str):
        return ""
    if (
        not value.strip()
        or len(value) > limit
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
    ):
        return ""
    return value


def _label(value: Any) -> str:
    clean = " ".join(str(value or "").split())
    if len(clean) > 80 or any(ord(char) < 32 or ord(char) == 127 for char in clean):
        return ""
    return clean


def _encode(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if len(encoded.encode("utf-8")) <= _MAX_UTF8_BYTES:
        return encoded
    # Labels are the only caller-controlled output.  Keep the evidence conclusion
    # and teaching boundary if an unusually wide Unicode label exhausts the budget.
    compact = dict(payload)
    compact["concept"] = _label(payload.get("concept"))[:24]
    encoded = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
    if len(encoded.encode("utf-8")) <= _MAX_UTF8_BYTES:
        return encoded
    return json.dumps(
        {
            "schema_version": 1,
            "tool": "compare_attempts",
            "status": "unavailable",
            "reason": "output_limit",
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _base(status: str, **extra: Any) -> str:
    return _encode(
        {
            "schema_version": 1,
            "tool": "compare_attempts",
            "status": status,
            **extra,
        }
    )


def _time_key(row: dict[str, Any]) -> tuple[float, str, int]:
    value = row.get("accepted_at")
    timestamp = float("-inf")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        timestamp = float(value)
    elif isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            timestamp = parsed.timestamp()
        except ValueError:
            pass
    question_index = row.get("question_index")
    if not isinstance(question_index, int) or isinstance(question_index, bool):
        question_index = -1
    return timestamp, str(row.get("business_date") or ""), question_index


def _session_representatives(
    rows: list[dict[str, Any]],
) -> list[tuple[tuple[float, str, int], dict[str, Any]]]:
    by_session: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_session.setdefault(str(row["session_id"]), []).append(row)
    selected = []
    for session_rows in by_session.values():
        incorrect = [row for row in session_rows if row.get("correct") is False]
        # A mixed session represents the error, so a later correction cannot hide it.
        representative = max(incorrect or session_rows, key=_time_key)
        selected.append((max(_time_key(row) for row in session_rows), representative))
    return sorted(selected, key=lambda item: item[0], reverse=True)


def _hint(value: Any) -> str:
    if value == "none_recorded":
        return "none"
    if value in {"shown", "used"}:
        return "used"
    if value == "requested":
        return "requested"
    return "unknown"


def _novelty(value: Any) -> str:
    if value == "unseen_before":
        return "new"
    if value == "previously_seen":
        return "seen_before"
    return "unknown"


def _attempt(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "date": _label(row.get("business_date")) or "unknown",
        "result": "correct" if row["correct"] is True else "incorrect",
        "hint": _hint(row.get("hint_status")),
        "novelty": _novelty(row.get("novelty_status")),
    }


async def compare_attempts(
    user_id: str,
    document_id: str,
    concept: str = "",
) -> str:
    """Compare two recent verified sessions without exposing source content or IDs."""
    raw_concept = concept
    user_id = _scope(user_id)
    document_id = _scope(document_id)
    concept = _label(concept)
    if not user_id or not document_id:
        return _base("unavailable", reason="invalid_scope")
    if raw_concept and not concept:
        return _base("unavailable", reason="invalid_concept")

    try:
        controls, controls_unavailable = await get_memory_controls_fail_closed(user_id)
        if controls_unavailable:
            return _base("unavailable", reason="controls_unavailable", attempts=[])
        if is_document_personalization_paused(controls, document_id):
            return _base("paused", attempts=[])
        if concept and is_weak_point_ignored(controls, document_id, concept):
            return _base("empty", reason="personalization_suppressed", attempts=[])

        view = await learning_knowledge_service.overview(
            user_id, document_id=document_id, limit=100
        )
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in view.get("recent_evidence") or []:
            if not isinstance(row, dict):
                continue
            concept_id = str(row.get("concept_id") or "")
            label = _label(row.get("concept_label"))
            session_id = str(row.get("session_id") or "")
            if (
                not concept_id
                or not label
                or not session_id
                or not isinstance(row.get("correct"), bool)
                or row.get("attribution_status") != "verified"
                or row.get("source_kind") == "historical"
                or (concept and label != concept)
                or is_weak_point_ignored(controls, document_id, label)
            ):
                continue
            grouped.setdefault(concept_id, []).append(row)

        candidates: list[tuple[tuple[float, str, int], str, list[dict[str, Any]]]] = []
        for rows in grouped.values():
            ranked_representatives = _session_representatives(rows)
            if len(ranked_representatives) < 2:
                continue
            latest_session_time = ranked_representatives[0][0]
            pair = [item[1] for item in ranked_representatives[:2]]
            candidates.append(
                (latest_session_time, _label(pair[0].get("concept_label")), pair)
            )

        if not candidates:
            return _base(
                "empty",
                reason="insufficient_comparable_evidence",
                attempts=[],
                requirement="two verified attempts from different sessions",
            )

        _, selected_label, newest_first = max(candidates, key=lambda item: item[0])
        earlier, later = sorted(newest_first, key=_time_key)
        earlier_date = str(earlier.get("business_date") or "")
        later_date = str(later.get("business_date") or "")
        if earlier_date and later_date:
            day_relation = "same_day" if earlier_date == later_date else "cross_day"
        else:
            day_relation = "unknown"
        earlier_fingerprint = str(earlier.get("question_fingerprint") or "")
        later_fingerprint = str(later.get("question_fingerprint") or "")
        if earlier_fingerprint and later_fingerprint:
            question_relation = (
                "repeated_question"
                if earlier_fingerprint == later_fingerprint
                else "different_questions"
            )
        else:
            question_relation = "unknown"

        outcomes = (earlier["correct"], later["correct"])
        repeated_error = outcomes == (False, False)
        pattern = {
            (False, False): "both_incorrect",
            (False, True): "incorrect_then_correct",
            (True, False): "correct_then_incorrect",
            (True, True): "both_correct",
        }[outcomes]
        if repeated_error:
            teaching_action = (
                "请学生分别复述两次采用的规则，追问卡在题意、规则选择还是执行步骤；"
                "再用一道无提示新题核对。不要据此编造具体错因。"
            )
        else:
            teaching_action = (
                "请学生说明两次解法有何不同，再用一道无提示新题核对。"
                "两次结果不能证明掌握，也不能证明提示造成变化。"
            )

        limitations = []
        if day_relation != "cross_day":
            limitations.append("not_cross_day")
        if question_relation != "different_questions":
            limitations.append(question_relation)
        if (
            _hint(earlier.get("hint_status")) == "unknown"
            or _hint(later.get("hint_status")) == "unknown"
        ):
            limitations.append("hint_record_unknown")

        return _base(
            "ok",
            concept=selected_label,
            filter="exact_label" if concept else "recent_comparable",
            attempts=[_attempt(earlier), _attempt(later)],
            comparison={
                "comparable": True,
                "day_relation": day_relation,
                "question_relation": question_relation,
                "pattern": pattern,
                "repeated_error": repeated_error,
                "limitations": limitations,
            },
            teaching_action=teaching_action,
            claim_boundary="仅比较可核验作答记录，不推断掌握程度、具体错因或因果。",
        )
    except Exception:
        return _base(
            "unavailable",
            reason="learning_store_unavailable",
            attempts=[],
        )
