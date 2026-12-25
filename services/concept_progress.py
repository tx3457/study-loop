"""Bounded, evidence-grounded learning progress projection.

The source of truth remains ``review_schedule``.  This module only projects its
verified observations for the learner UI; it never infers mastery from a weak
point name, a prompt hint, or merely opening the dashboard.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from services.concept_identity import light_normalize_text, resolve_confirmed_point
from services.learner_preferences import (
    _find_matching_ignore_rule,
    is_document_personalization_paused,
)
from services.srs import _effective_schedule_items, _today, due_target_id

_RECENT_EVIDENCE_LIMIT = 5


def _group_identity(
    key: str,
    item: dict[str, Any],
    concept_state: dict[str, Any] | None,
) -> tuple[str, str, str]:
    document_id = str(item.get("document_id") or "")
    source_error_id = item.get("source_error_id")
    if source_error_id:
        return ("error", document_id, str(source_error_id))
    point = str(item.get("point") or "").strip()
    concept_id, canonical = resolve_confirmed_point(
        concept_state, document_id=document_id or None, point=point
    )
    return (
        "concept",
        document_id,
        concept_id or light_normalize_text(canonical) or key,
    )


def _valid_day(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    candidate = value[:10]
    try:
        return date.fromisoformat(candidate).isoformat()
    except ValueError:
        return None


def _merge_session_observations(observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse aliases/questions from one session conservatively.

    A single wrong answer makes the session-level result a failure.  This is the
    same conservative rule used by the schedule projection and prevents a quiz
    with several aliases of one concept from inflating evidence counts.
    """
    by_session: dict[str, dict[str, Any]] = {}
    for observation in observations:
        if not isinstance(observation, dict):
            continue
        session_id = observation.get("session_id")
        passed = observation.get("passed")
        if not isinstance(session_id, str) or not session_id.strip() or type(passed) is not bool:
            continue
        observed_at = str(observation.get("observed_at") or "")
        review_day = _valid_day(observation.get("review_date") or observed_at)
        evidence_kind = "variant" if observation.get("evidence_kind") == "variant" else "original"
        current = by_session.get(session_id)
        if current is None:
            by_session[session_id] = {
                "session_id": session_id,
                "passed": passed,
                "observed_at": observed_at,
                "review_date": review_day,
                "evidence_kind": evidence_kind,
            }
            continue
        current["passed"] = bool(current["passed"] and passed)
        if evidence_kind == "variant":
            current["evidence_kind"] = "variant"
        if observed_at > str(current.get("observed_at") or ""):
            current["observed_at"] = observed_at
        if review_day and (not current.get("review_date") or review_day > current["review_date"]):
            current["review_date"] = review_day
    return sorted(
        by_session.values(),
        key=lambda row: (str(row.get("observed_at") or ""), row["session_id"]),
    )


def build_concept_progress(
    review_state: dict[str, Any] | None,
    controls: dict[str, Any],
    *,
    today: date | None = None,
) -> list[dict[str, Any]]:
    """Build a bounded progress row for every scheduled concept/error target.

    ``controls`` must come from ``get_memory_controls_fail_closed``.  The caller
    is responsible for refusing to call this function when that read failed.
    """
    end = today or _today()
    start = (end - timedelta(days=6)).isoformat()
    state = review_state if isinstance(review_state, dict) else {}
    raw_items = state.get("items") if isinstance(state.get("items"), dict) else {}
    raw_observations = (
        state.get("_observations") if isinstance(state.get("_observations"), dict) else {}
    )
    concept_state = controls.get("_concept_state")

    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for raw_key in sorted(set(raw_items) | set(raw_observations)):
        item = raw_items.get(raw_key)
        observations_by_session = raw_observations.get(raw_key)
        if not isinstance(item, dict):
            candidates = (
                list(observations_by_session.values())
                if isinstance(observations_by_session, dict)
                else []
            )
            item = next(
                (candidate for candidate in candidates if isinstance(candidate, dict)), None
            )
        if not isinstance(item, dict) or not str(item.get("point") or "").strip():
            continue
        identity = _group_identity(str(raw_key), item, concept_state)
        group = grouped.setdefault(identity, {"raw_keys": [], "observations": []})
        group["raw_keys"].append(str(raw_key))
        if isinstance(observations_by_session, dict):
            group["observations"].extend(
                observation
                for observation in observations_by_session.values()
                if isinstance(observation, dict)
            )

    effective_by_identity: dict[tuple[str, str, str], tuple[str, dict[str, Any]]] = {}
    for schedule_key, item in _effective_schedule_items(state, concept_state):
        if isinstance(item, dict) and str(item.get("point") or "").strip():
            effective_by_identity[_group_identity(schedule_key, item, concept_state)] = (
                schedule_key,
                item,
            )

    rows: list[dict[str, Any]] = []
    for identity, group in grouped.items():
        effective = effective_by_identity.get(identity)
        if effective is None:
            continue
        schedule_key, item = effective
        point = str(item.get("point") or "").strip()
        document_id = item.get("document_id")
        sessions = _merge_session_observations(group["observations"])
        first_day = next(
            (row["review_date"] for row in sessions if row.get("review_date")),
            None,
        )
        for evidence in sessions:
            evidence["timing"] = (
                "cross_day"
                if first_day and evidence.get("review_date") and evidence["review_date"] > first_day
                else "same_day"
            )

        weekly = [
            row for row in sessions if start <= (row["review_date"] or "") <= end.isoformat()
        ]
        passed = [row for row in sessions if row["passed"]]
        variant_pass_count = sum(row["evidence_kind"] == "variant" for row in passed)
        cross_day_pass_count = sum(row["timing"] == "cross_day" for row in passed)
        cross_day_variant_pass_count = sum(
            row["timing"] == "cross_day" and row["evidence_kind"] == "variant" for row in passed
        )
        evidence_days = sorted({row["review_date"] for row in sessions if row.get("review_date")})

        ignored_rule = _find_matching_ignore_rule(
            controls,
            document_id,
            point,
            concept_state=concept_state,
        )
        paused = is_document_personalization_paused(controls, document_id)
        status = "paused" if paused else "ignored" if ignored_rule else "active"
        action_ref = {
            "document_id": (
                ignored_rule.get("document_id") if isinstance(ignored_rule, dict) else document_id
            ),
            "point": (
                str(ignored_rule.get("point") or point) if isinstance(ignored_rule, dict) else point
            ),
        }
        rows.append(
            {
                "target_id": due_target_id(schedule_key),
                "point": point,
                "document_id": document_id,
                "status": status,
                "due": item.get("due"),
                "last_reviewed_on": item.get("last"),
                "consecutive_correct": max(0, int(item.get("n", 0) or 0)),
                "last_seven_days": {
                    "attempts": len(weekly),
                    "passed": sum(row["passed"] for row in weekly),
                    "variants": sum(row["evidence_kind"] == "variant" for row in weekly),
                },
                "evidence_session_count": len(sessions),
                "evidence_day_count": len(evidence_days),
                "cross_day_pass_count": cross_day_pass_count,
                "variant_pass_count": variant_pass_count,
                "cross_day_variant_pass_count": cross_day_variant_pass_count,
                "evidence_status": (
                    "cross_day_variant_verified"
                    if cross_day_variant_pass_count > 0
                    else "needs_cross_day_variant"
                    if sessions
                    else "no_verified_observations"
                ),
                "recent_evidence": list(reversed(sessions[-_RECENT_EVIDENCE_LIMIT:])),
                "action_ref": action_ref,
            }
        )

    rows.sort(
        key=lambda row: (
            row["status"] != "active",
            str(row.get("due") or "9999-12-31"),
            str(row.get("document_id") or ""),
            row["point"],
        )
    )
    return rows
