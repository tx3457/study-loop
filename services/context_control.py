"""Pure, bounded model-view projections for learner memory and context control."""

from __future__ import annotations

import json
import math
from typing import Any

PROFILE_MODEL_VIEW_VERSION = 1
PROFILE_MAX_UTF8_BYTES = 8192
PROFILE_MAX_WEAK_POINTS = 10
PROFILE_MAX_WEAK_POINT_CHARS = 160
PROFILE_MAX_GLOBAL_TOPICS = 3

VALID_DIFFICULTIES = frozenset({"easy", "medium", "hard"})
VALID_QUESTION_TYPES = frozenset({"choice", "true_false", "short_answer"})

FORBIDDEN_PROFILE_KEYS = frozenset({
    "learning_signals",
    "profile_card",
    "profile_card_document_id",
    "_applied_sessions",
    "_score_events",
    "_score_baselines",
    "source_session_ids",
    "_applied_session_ids",
    "recent_session_ids",
    "type_perf",
})


def serialize_tool_json(payload: Any) -> str:
    """Serialize a tool payload using the exact wire encoding measured for budgets."""
    return json.dumps(payload, ensure_ascii=False)


def utf8_byte_len(text: str) -> int:
    """Return exact UTF-8 byte length of a serialized string."""
    return len(text.encode("utf-8"))


def valid_unit_score(value: object) -> float | None:
    """Return a finite score in [0.0, 1.0], rejecting booleans, NaN, inf, and out-of-range."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0 or numeric > 1.0:
        return None
    return 0.0 if numeric == 0 else numeric


def _extract_scoped_weak_points(
    profile: dict,
    *,
    document_id: str | None,
    scoped_weak_points: list[str] | list[dict] | None,
) -> tuple[list[str], list[str], int, int]:
    """Return (points, sources, omitted_count, trimmed_char_count) without mutating inputs."""
    candidates: list[tuple[str, str]] = []
    if scoped_weak_points is not None:
        for item in scoped_weak_points:
            if isinstance(item, dict):
                if item.get("status") == "resolved":
                    continue
                raw_point = item.get("point")
                if not isinstance(raw_point, str) or not raw_point.strip():
                    continue
                if "source" in item and item["source"] in {"document", "legacy"}:
                    source = str(item["source"])
                else:
                    item_doc = item.get("document_id")
                    if document_id is not None:
                        if item_doc not in (document_id, None):
                            continue
                        source = "document" if item_doc == document_id else "legacy"
                    else:
                        if item_doc is not None:
                            continue
                        source = "legacy"
                if document_id is None and source != "legacy":
                    continue
                candidates.append((raw_point.strip(), source))
            elif isinstance(item, str) and item.strip():
                source = "document" if document_id is not None else "legacy"
                candidates.append((item.strip(), source))
    elif document_id is None:
        raw_points = profile.get("weak_points")
        if isinstance(raw_points, list):
            for item in raw_points:
                if isinstance(item, str) and item.strip():
                    candidates.append((item.strip(), "legacy"))

    deduped: list[tuple[str, str]] = []
    seen: set[str] = set()
    for text, source in candidates:
        if text in seen:
            continue
        seen.add(text)
        deduped.append((text, source))

    omitted = max(0, len(deduped) - PROFILE_MAX_WEAK_POINTS)
    kept = deduped[:PROFILE_MAX_WEAK_POINTS]
    points: list[str] = []
    sources: list[str] = []
    trimmed_items = 0
    for text, source in kept:
        if len(text) > PROFILE_MAX_WEAK_POINT_CHARS:
            points.append(text[:PROFILE_MAX_WEAK_POINT_CHARS])
            trimmed_items += 1
        else:
            points.append(text)
        sources.append(source)
    return points, sources, omitted, trimmed_items


def _extract_preferences(
    raw_prefs: object,
    *,
    document_id: str | None,
) -> dict[str, Any]:
    """Build a strictly whitelisted preferences view with explicit provenance labels."""
    if not isinstance(raw_prefs, dict):
        return {}

    projected: dict[str, Any] = {}

    legacy: dict[str, Any] = {}
    if raw_prefs.get("preferred_difficulty") in VALID_DIFFICULTIES:
        legacy["preferred_difficulty"] = raw_prefs["preferred_difficulty"]
    if raw_prefs.get("preferred_type") in VALID_QUESTION_TYPES:
        legacy["preferred_type"] = raw_prefs["preferred_type"]
    if isinstance(raw_prefs.get("needs_explanation"), bool):
        legacy["needs_explanation"] = raw_prefs["needs_explanation"]
    if legacy:
        projected["legacy"] = {
            **legacy,
            "provenance": "unknown",
        }

    # Global views must never mix per-document inferred signals or cached cards.
    if document_id is not None:
        raw_signals = raw_prefs.get("learning_signals")
        if isinstance(raw_signals, dict):
            doc_signal = raw_signals.get(document_id)
            if isinstance(doc_signal, dict) and doc_signal.get("kind") == "inferred":
                inferred: dict[str, Any] = {}
                if doc_signal.get("recommended_difficulty") in VALID_DIFFICULTIES:
                    inferred["recommended_difficulty"] = doc_signal["recommended_difficulty"]
                if doc_signal.get("strongest_type") in VALID_QUESTION_TYPES:
                    inferred["strongest_type"] = doc_signal["strongest_type"]
                if isinstance(doc_signal.get("needs_explanation"), bool):
                    inferred["needs_explanation"] = doc_signal["needs_explanation"]
                if inferred:
                    projected["inferred"] = {
                        **inferred,
                        "kind": "inferred",
                        "scope": document_id,
                    }

    return projected


def project_learner_profile(
    profile: dict | None,
    *,
    document_id: str | None = None,
    scoped_weak_points: list[str] | list[dict] | None = None,
    user_id: str | None = None,
    max_bytes: int = PROFILE_MAX_UTF8_BYTES,
) -> dict | None:
    """Construct a bounded, whitelist-only learner profile view for model tools.

    Never mutates ``profile`` or ``scoped_weak_points``. Never copies raw dicts
    and deletes a blacklist; builds every field from an empty dict instead.
    """
    if profile is None:
        return None
    if not isinstance(profile, dict):
        return {
            "error": "invalid_profile",
            "reason": "profile_not_object",
            "model_view_version": PROFILE_MODEL_VIEW_VERSION,
        }

    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        return {"error": "profile_view_too_large"}

    raw_user = profile.get("user_id")
    resolved_user_id = (
        raw_user
        if isinstance(raw_user, str) and raw_user
        else (str(user_id) if user_id is not None else "")
    )

    raw_topic_mastery = profile.get("topic_mastery")
    valid_topics: dict[str, float] = {}
    if isinstance(raw_topic_mastery, dict):
        for topic, raw_score in raw_topic_mastery.items():
            if (
                not isinstance(topic, str)
                or not topic
                or topic == "last_updated"
                or topic.startswith("_")
            ):
                continue
            score = valid_unit_score(raw_score)
            if score is not None:
                valid_topics[topic] = score

    omitted_counts: dict[str, int] = {}
    truncated = False

    if document_id is not None:
        mastery_scope = document_id
        if document_id in valid_topics:
            mastery: float | None = round(valid_topics[document_id], 3)
            topic_mastery: dict[str, float] = {document_id: mastery}
        else:
            mastery = None
            topic_mastery = {}
    else:
        mastery_scope = "all_topics"
        if valid_topics:
            mastery = round(sum(valid_topics.values()) / len(valid_topics), 3)
            ordered_topics = sorted(
                valid_topics.items(), key=lambda item: (-item[1], item[0])
            )
            topic_mastery = {
                topic: round(score, 3)
                for topic, score in ordered_topics[:PROFILE_MAX_GLOBAL_TOPICS]
            }
            if len(ordered_topics) > PROFILE_MAX_GLOBAL_TOPICS:
                omitted_counts["topic_mastery"] = (
                    len(ordered_topics) - PROFILE_MAX_GLOBAL_TOPICS
                )
                truncated = True
        else:
            mastery = None
            topic_mastery = {}

    weak_points, weak_point_sources, omitted_wp, trimmed_wp = _extract_scoped_weak_points(
        profile,
        document_id=document_id,
        scoped_weak_points=scoped_weak_points,
    )
    if omitted_wp > 0:
        omitted_counts["weak_points"] = omitted_wp
        truncated = True
    if trimmed_wp > 0:
        omitted_counts["weak_point_chars"] = trimmed_wp
        truncated = True

    raw_total = profile.get("total_sessions", 0)
    total_sessions = (
        raw_total
        if isinstance(raw_total, int) and not isinstance(raw_total, bool) and raw_total >= 0
        else 0
    )
    avg_score = valid_unit_score(profile.get("average_correct_rate"))
    average_correct_rate = round(avg_score, 3) if avg_score is not None else None

    preferences = _extract_preferences(
        profile.get("preferences"),
        document_id=document_id,
    )

    view: dict[str, Any] = {
        "user_id": resolved_user_id,
        "mastery": mastery,
        "mastery_scope": mastery_scope,
        "topic_mastery": topic_mastery,
        "weak_points": weak_points,
        "weak_point_sources": weak_point_sources,
        "total_sessions": total_sessions,
        "average_correct_rate": average_correct_rate,
        "statistics_scope": "global",
        "preferences": preferences,
        "model_view_version": PROFILE_MODEL_VIEW_VERSION,
        "truncated": truncated,
        "omitted_counts": omitted_counts,
    }

    def fits() -> bool:
        return utf8_byte_len(serialize_tool_json(view)) <= max_bytes

    def mark_omitted(field_name: str, count: int = 1) -> None:
        view["truncated"] = True
        view["omitted_counts"][field_name] = view["omitted_counts"].get(field_name, 0) + count

    # Shrink in strict low-priority order, re-serializing on every step.
    # Identity, scope, status, and core numeric values are never truncated.
    for pref_key in ("inferred", "legacy"):
        if fits():
            return view
        if pref_key in view["preferences"]:
            del view["preferences"][pref_key]
            mark_omitted("preferences", 1)

    while not fits() and view["weak_points"]:
        view["weak_points"].pop()
        if view["weak_point_sources"]:
            view["weak_point_sources"].pop()
        mark_omitted("weak_points", 1)

    while not fits() and view["topic_mastery"]:
        last_topic = next(reversed(view["topic_mastery"]))
        del view["topic_mastery"][last_topic]
        mark_omitted("topic_mastery", 1)

    if fits():
        return view

    structured_error = {
        "error": "profile_projection_exceeds_budget",
        "reason": "profile_view_too_large",
        "model_view_version": PROFILE_MODEL_VIEW_VERSION,
    }
    if utf8_byte_len(serialize_tool_json(structured_error)) <= max_bytes:
        return structured_error
    return {"error": "profile_view_too_large"}


def is_valid_projected_profile_payload(payload: object) -> bool:
    """Validate that a persisted get_user_profile tool payload is a safe projected view."""
    if payload is None:
        return True
    if not isinstance(payload, dict):
        return False
    if "error" in payload:
        return True
    version = payload.get("model_view_version")
    if isinstance(version, bool) or version != PROFILE_MODEL_VIEW_VERSION:
        return False
    if payload.get("statistics_scope") != "global":
        return False
    if not isinstance(payload.get("mastery_scope"), str) or not payload["mastery_scope"].strip():
        return False
    if any(key in payload for key in FORBIDDEN_PROFILE_KEYS):
        return False
    prefs = payload.get("preferences")
    if not isinstance(prefs, dict):
        return False
    if any(key in prefs for key in FORBIDDEN_PROFILE_KEYS):
        return False
    if any(key not in {"legacy", "inferred"} for key in prefs):
        return False
    return True
