"""Small, read-only learning views exposed to the private tutor agent.

The caller must inject both scope arguments from the trusted server session.  These
functions intentionally return already-redacted JSON instead of storage objects so a
tool-capable model never receives question text, answers, free-form goals, or IDs.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from services import memory
from services.learner_preferences import (
    get_memory_controls_fail_closed,
    is_document_personalization_paused,
    is_weak_point_ignored,
)
from services.learning_knowledge import (
    LEARNING_KNOWLEDGE_BANK,
    _accepted_time,
    _apply_attribution_overrides,
    _clean_state,
    _default_evidence_loader,
    learning_knowledge_service,
)
from services.srs import get_due_review_items, is_low_confidence_stem_fallback
from services.wrong_questions import mark_variant_availability


_MAX_UTF8_BYTES = 2500
_MAX_ITEMS = 5


def _clean_scope(value: str, *, max_length: int) -> str:
    if not isinstance(value, str):
        return ""
    clean = value.strip()
    if len(clean) > max_length or any(ord(char) < 32 or ord(char) == 127 for char in clean):
        return ""
    return clean


def _label(value: Any) -> str:
    """Bound user-visible labels and exclude control characters."""
    clean = str(value or "").strip()
    if any(ord(char) < 32 or ord(char) == 127 for char in clean):
        return ""
    return clean[:80]


def _matches(requested: str, *labels: Any) -> bool:
    if not requested:
        return True
    needle = _label(requested)
    return bool(needle) and any(needle == _label(item) for item in labels)


def _json(payload: dict[str, Any], list_keys: tuple[str, ...]) -> str:
    """Serialize under the tool-output budget, removing detail before metadata."""
    payload = dict(payload)
    payload.setdefault("truncated", False)
    while True:
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        if len(encoded.encode("utf-8")) <= _MAX_UTF8_BYTES:
            return encoded
        for key in list_keys:
            value = payload.get(key)
            if isinstance(value, list) and value:
                value.pop()
                payload["truncated"] = True
                break
        else:
            # All variable-length detail has gone; this invariant-size fallback is
            # still explicit rather than returning a partial JSON document.
            return json.dumps(
                {
                    "schema_version": 1,
                    "status": "unavailable",
                    "reason": "output_limit",
                    "truncated": True,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )


def _invalid_scope(tool: str) -> str:
    return _json(
        {
            "schema_version": 1,
            "tool": tool,
            "status": "disabled",
            "reason": "invalid_scope",
        },
        (),
    )


async def _controls(user_id: str, document_id: str) -> tuple[dict[str, Any], str | None]:
    controls, unavailable = await get_memory_controls_fail_closed(user_id)
    if unavailable:
        return controls, "controls_unavailable"
    if is_document_personalization_paused(controls, document_id):
        return controls, "personalization_paused"
    return controls, None


def _evidence_label(row: dict[str, Any]) -> str:
    target = row.get("concept_target")
    return _label(target.get("label")) if isinstance(target, dict) else ""


async def _verified_current_evidence(user_id: str, document_id: str) -> list[dict[str, Any]]:
    """Load current-version evidence after applying user attribution corrections."""
    state = _clean_state(await memory.read_bank_state(user_id, LEARNING_KNOWLEDGE_BANK))
    rows = await _default_evidence_loader(user_id, document_id=document_id, limit=1000)
    corrected = _apply_attribution_overrides(state, rows, document_id=document_id)
    return [
        row
        for row in corrected
        if row.get("document_id") == document_id
        and row.get("attribution_status") == "verified"
        and row.get("source_kind") == "quiz"
        and _evidence_label(row)
        and _evidence_fact_key(row) is not None
    ]


def _evidence_fact_key(row: dict[str, Any]) -> tuple[str, int, str] | None:
    session_id = row.get("session_id")
    question_index = row.get("question_index")
    concept = _evidence_label(row)
    if (
        not isinstance(session_id, str)
        or not session_id
        or isinstance(question_index, bool)
        or not isinstance(question_index, int)
        or question_index < 0
        or not concept
    ):
        return None
    return session_id, question_index, concept


def _error_fact_key(row: dict[str, Any]) -> tuple[str, int, str] | None:
    session_id = row.get("session_id")
    question_index = row.get("question_index")
    point = row.get("knowledge_gap")
    question = row.get("question")
    if (
        not isinstance(session_id, str)
        or not session_id
        or isinstance(question_index, bool)
        or not isinstance(question_index, int)
        or question_index < 0
        or not isinstance(point, str)
        or not point.strip()
        or len(point.strip()) > 80
    ):
        return None
    clean_point = _label(point)
    question_text = str(question or "").strip()
    if not clean_point or (
        question_text
        and (
            clean_point == question_text
            or is_low_confidence_stem_fallback(clean_point, question_text)
        )
    ):
        return None
    return session_id, question_index, clean_point


async def get_learning_evidence(
    user_id: str,
    document_id: str,
    concept: str = "",
) -> str:
    """Return current, verified question-level evidence and confirmed goal context."""
    user_id = _clean_scope(user_id, max_length=256)
    document_id = _clean_scope(document_id, max_length=512)
    concept = _clean_scope(concept, max_length=256)
    if not user_id or not document_id:
        return _invalid_scope("get_learning_evidence")

    try:
        controls, blocked = await _controls(user_id, document_id)
        if blocked:
            status = "paused" if blocked == "personalization_paused" else "unavailable"
            return _json(
                {
                    "schema_version": 1,
                    "tool": "get_learning_evidence",
                    "status": status,
                    "reason": blocked,
                    "evidence": [],
                    "goal_progress": [],
                    "confirmed_prerequisites": [],
                },
                ("evidence", "goal_progress", "confirmed_prerequisites"),
            )

        verified_evidence = await _verified_current_evidence(user_id, document_id)
        view = await learning_knowledge_service.overview(user_id, document_id=document_id, limit=20)
        if view.get("personalization_paused"):
            return _json(
                {
                    "schema_version": 1,
                    "tool": "get_learning_evidence",
                    "status": "paused",
                    "reason": "personalization_paused",
                    "evidence": [],
                    "goal_progress": [],
                    "confirmed_prerequisites": [],
                },
                ("evidence", "goal_progress", "confirmed_prerequisites"),
            )
        evidence: list[dict[str, Any]] = []
        verified_evidence.sort(key=lambda row: _accepted_time(row.get("accepted_at")), reverse=True)
        for row in verified_evidence:
            label = _evidence_label(row)
            if (
                not label
                or not _matches(concept, label)
                or is_weak_point_ignored(controls, document_id, label)
            ):
                continue
            hint_status = row.get("hint_status")
            novelty_status = row.get("novelty_status")
            evidence.append(
                {
                    "concept": label,
                    "date": _label(row.get("business_date")) or "unknown",
                    "result": (
                        "correct"
                        if row.get("correct") is True
                        else "incorrect"
                        if row.get("correct") is False
                        else "unknown"
                    ),
                    "hint": (
                        "none"
                        if hint_status == "none_recorded"
                        else "used"
                        if hint_status in {"shown", "requested"}
                        else "unknown"
                    ),
                    "novelty": (
                        "new"
                        if novelty_status == "unseen_before"
                        else "seen_before"
                        if novelty_status == "previously_seen"
                        else "unknown"
                    ),
                    "material_version": "current",
                }
            )
            if len(evidence) >= _MAX_ITEMS:
                break

        prerequisites = []
        verified_evidence_ids = {
            str(row.get("evidence_id")) for row in verified_evidence if row.get("evidence_id")
        }
        for item in view.get("prerequisites") or []:
            if item.get("status") != "confirmed":
                continue
            source_ids = {
                str(evidence_id)
                for evidence_id in item.get("source_evidence_ids") or []
                if evidence_id
            }
            if source_ids and not source_ids.issubset(verified_evidence_ids):
                continue
            prerequisite = _label((item.get("prerequisite") or {}).get("label"))
            dependent = _label((item.get("dependent") or {}).get("label"))
            if not prerequisite or not dependent or not _matches(concept, prerequisite, dependent):
                continue
            if is_weak_point_ignored(controls, document_id, prerequisite) or is_weak_point_ignored(
                controls, document_id, dependent
            ):
                continue
            prerequisites.append(
                {
                    "prerequisite": prerequisite,
                    "dependent": dependent,
                    "status": "confirmed",
                }
            )
            if len(prerequisites) >= _MAX_ITEMS:
                break

        progress: list[dict[str, Any]] = []
        for goal in view.get("goals") or []:
            scope = goal.get("bound_scope")
            if (
                not isinstance(scope, dict)
                or scope.get("document_id") != document_id
                or not scope.get("goal_id")
            ):
                continue
            scoped = await learning_knowledge_service.overview(
                user_id,
                document_id=document_id,
                goal_id=str(scope.get("goal_id") or ""),
                scope_version=scope.get("scope_version"),
                limit=1,
            )
            for item in (scoped.get("goal_progress") or {}).get("items") or []:
                label = _label(item.get("label"))
                if not label or not _matches(concept, label):
                    continue
                if is_weak_point_ignored(controls, document_id, label):
                    continue
                progress.append(
                    {
                        "concept": label,
                        "status": item.get("status")
                        if item.get("status")
                        in {"verified", "needs_retest", "in_progress", "unverified"}
                        else "unknown",
                    }
                )
                if len(progress) >= _MAX_ITEMS:
                    break
            if len(progress) >= _MAX_ITEMS:
                break

        status = "ok" if evidence or progress or prerequisites else "empty"
        return _json(
            {
                "schema_version": 1,
                "tool": "get_learning_evidence",
                "status": status,
                "filter": "exact_label" if concept else "none",
                "evidence": evidence,
                "goal_progress": progress,
                "confirmed_prerequisites": prerequisites,
            },
            ("evidence", "goal_progress", "confirmed_prerequisites"),
        )
    except Exception:
        return _json(
            {
                "schema_version": 1,
                "tool": "get_learning_evidence",
                "status": "unavailable",
                "reason": "learning_store_unavailable",
                "evidence": [],
                "goal_progress": [],
                "confirmed_prerequisites": [],
            },
            ("evidence", "goal_progress", "confirmed_prerequisites"),
        )


async def get_review_focus(
    user_id: str,
    document_id: str,
    concept: str = "",
) -> str:
    """Return due-review and unresolved-error summaries without exposing questions."""
    user_id = _clean_scope(user_id, max_length=256)
    document_id = _clean_scope(document_id, max_length=512)
    concept = _clean_scope(concept, max_length=256)
    if not user_id or not document_id:
        return _invalid_scope("get_review_focus")

    try:
        controls, blocked = await _controls(user_id, document_id)
        if blocked:
            status = "paused" if blocked == "personalization_paused" else "unavailable"
            return _json(
                {
                    "schema_version": 1,
                    "tool": "get_review_focus",
                    "status": status,
                    "reason": blocked,
                    "due_reviews": [],
                    "unresolved_errors": {"count": 0, "by_concept": []},
                },
                ("due_reviews",),
            )

        verified_evidence = await _verified_current_evidence(user_id, document_id)
        verified_failures = {
            key for row in verified_evidence
            if row.get("correct") is False and (key := _evidence_fact_key(row)) is not None
        }
        verified_concepts = {_evidence_label(row) for row in verified_evidence}

        errors = await memory.list_errors(user_id, document_id=document_id, limit=200)
        verified_errors: list[dict[str, Any]] = []
        verified_errors_by_id: dict[str, str] = {}
        for row in errors:
            if row.get("document_id") != document_id:
                continue
            fact_key = _error_fact_key(row)
            if fact_key is None or fact_key not in verified_failures:
                continue
            verified_errors.append(row)
            error_id = row.get("error_id")
            if isinstance(error_id, str) and error_id:
                verified_errors_by_id[error_id] = fact_key[2]

        raw_due_rows = await get_due_review_items(user_id, document_id=document_id, limit=20)
        candidate_due_rows = [
            row
            for row in raw_due_rows
            if row.get("document_id") == document_id
            and _matches(concept, row.get("point"))
            and not is_weak_point_ignored(
                controls,
                document_id,
                str(row.get("point") or ""),
                concept_state=controls.get("_concept_state"),
            )
        ]
        due_rows = [
            row
            for row in candidate_due_rows
            if _label(row.get("point")) in verified_concepts
            and (
                row.get("source_error_id") is None
                or verified_errors_by_id.get(row.get("source_error_id")) == _label(row.get("point"))
            )
        ]
        await mark_variant_availability(user_id, due_rows)
        due = [
            {
                "concept": _label(row.get("point")),
                "due": _label(row.get("due")) or "unknown",
                "overdue_days": max(0, int(row.get("overdue_days") or 0)),
                "streak": max(0, int(row.get("streak") or 0)),
                "variant_retest_eligible": bool(row.get("variant_available")),
                "basis": "current_verified_evidence",
            }
            for row in due_rows
            if _label(row.get("point"))
        ][:_MAX_ITEMS]

        counts: Counter[str] = Counter()
        retained = 0
        latest = ""
        for row in verified_errors:
            point = _error_fact_key(row)[2]  # already validated above
            if not _matches(concept, point) or is_weak_point_ignored(
                controls,
                document_id,
                point,
                concept_state=controls.get("_concept_state"),
            ):
                continue
            retained += 1
            counts[point] += 1
            occurred = _label(row.get("timestamp") or row.get("date"))
            if occurred > latest:
                latest = occurred

        by_concept = [
            {
                "concept": point,
                "count": count,
                "source": "stored_error_label",
                "basis": "same_question_current_verified_evidence",
            }
            for point, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        ][:_MAX_ITEMS]
        status = "ok" if due or retained else "empty"
        return _json(
            {
                "schema_version": 1,
                "tool": "get_review_focus",
                "status": status,
                "filter": "exact_label" if concept else "none",
                "due_reviews": due,
                "unverified_due_suppressed": len(candidate_due_rows) - len(due_rows),
                "unresolved_errors": {
                    "count": retained,
                    "latest": latest[:10] if latest else "unknown",
                    "by_concept": by_concept,
                },
            },
            ("due_reviews",),
        )
    except Exception:
        return _json(
            {
                "schema_version": 1,
                "tool": "get_review_focus",
                "status": "unavailable",
                "reason": "learning_store_unavailable",
                "due_reviews": [],
                "unresolved_errors": {"count": 0, "by_concept": []},
            },
            ("due_reviews",),
        )
