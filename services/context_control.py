"""Pure, bounded model-view projections for learner memory and context control."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

logger = logging.getLogger(__name__)

PROFILE_MODEL_VIEW_VERSION = 1
PROFILE_MAX_UTF8_BYTES = 8192
PROFILE_MAX_WEAK_POINTS = 10
PROFILE_MAX_WEAK_POINT_CHARS = 160
PROFILE_MAX_GLOBAL_TOPICS = 3

CONTEXT_CONTROL_POLICY_VERSION = "ctx_v1"
VALID_CONTEXT_CONTROL_MODES = frozenset({"off", "shadow", "enforce"})
VALID_OUTPUT_PARAMETERS = frozenset({"max_tokens", "max_completion_tokens"})
VALID_REASONING_POLICIES = frozenset({"none", "separate", "shared_output"})
DEFAULT_OUTPUT_TOKENS = 4096
SOFT_BUDGET_RATIO = 0.85

ContextControlMode = Literal["off", "shadow", "enforce"]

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
    explicit_preferences: dict[str, Any] | None = None,
    personalization_paused: bool = False,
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
    if personalization_paused:
        view["personalization_paused"] = True
    if isinstance(explicit_preferences, dict) and explicit_preferences:
        from services.learner_preferences import PREFERENCE_ENUMS, PROMPT_SAFE_PREFERENCE_KEYS

        sanitized_explicit = {
            key: value
            for key in sorted(PROMPT_SAFE_PREFERENCE_KEYS)
            if isinstance(value := explicit_preferences.get(key), str)
            and value in PREFERENCE_ENUMS[key]
        }
        if sanitized_explicit:
            view["explicit_preferences"] = sanitized_explicit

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

    while not fits() and view.get("explicit_preferences"):
        last_pref = next(reversed(view["explicit_preferences"]))
        del view["explicit_preferences"][last_pref]
        if not view["explicit_preferences"]:
            del view["explicit_preferences"]
        mark_omitted("explicit_preferences", 1)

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


# ═══════════════════════════════════════════════════════════════════════════
# Stage D: Unified Request Context Budget, Model View Projection & Metrics
# ═══════════════════════════════════════════════════════════════════════════
class ContextControlError(RuntimeError):
    """Base error for context budget and model-view enforcement."""


class ContextPolicyConfigurationError(ContextControlError):
    """Enforce mode was requested without a complete or matching route policy."""

    def __init__(self, capability: str, reason: str) -> None:
        self.capability = capability
        self.reason = reason
        super().__init__(f"context policy invalid for {capability}: {reason}")


class ContextBudgetExceeded(ContextControlError):
    """Request cannot safely fit inside the route's input budget."""

    def __init__(
        self,
        *,
        estimated_tokens: int,
        hard_budget: int,
        reason: str = "context_budget_exceeded",
        capability: str = "chat",
    ) -> None:
        self.estimated_tokens = estimated_tokens
        self.hard_budget = hard_budget
        self.reason = reason
        self.capability = capability
        super().__init__(
            f"request exceeds input context budget ({estimated_tokens} > {hard_budget})"
        )


class ProviderContextOverflow(ContextControlError):
    """Provider rejected the request for exceeding its context window after recovery."""

    def __init__(
        self,
        reason: str = "provider_context_overflow",
        *,
        capability: str = "chat",
    ) -> None:
        self.reason = reason
        self.capability = capability
        super().__init__(reason)


class ModelOutputTruncatedError(ContextControlError):
    """The provider stopped due to output token limits before completing the response."""

    def __init__(self, detail: str = "model output reached its token limit") -> None:
        super().__init__(detail)


def compute_headroom_tokens(context_window_tokens: int) -> int:
    """Default conservative safety headroom: max(512, ceil(W * 5%))."""
    return max(512, math.ceil(context_window_tokens * 0.05))


def compute_route_fingerprint(
    *,
    capability: str,
    provider_identity: str | None,
    model: str | None,
    output_parameter: str,
    reasoning_policy: str,
    context_window_tokens: int | None,
    output_tokens: int,
    headroom_tokens: int,
    policy_version: str = CONTEXT_CONTROL_POLICY_VERSION,
) -> str:
    payload = {
        "capability": capability,
        "provider_identity": provider_identity,
        "model": model,
        "output_parameter": output_parameter,
        "reasoning_policy": reasoning_policy,
        "context_window_tokens": context_window_tokens,
        "output_tokens": output_tokens,
        "headroom_tokens": headroom_tokens,
        "policy_version": policy_version,
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ContextPolicy:
    """Explicit route-bound context budget and provider output dialect policy."""

    capability: str
    provider_identity: str | None
    model: str | None
    output_parameter: str
    reasoning_policy: str
    context_window_tokens: int | None
    output_tokens: int
    headroom_tokens: int
    mode: ContextControlMode
    policy_version: str = CONTEXT_CONTROL_POLICY_VERSION
    route_fingerprint: str = ""

    @classmethod
    def create(
        cls,
        *,
        capability: str,
        provider_identity: str | None,
        model: str | None,
        context_window_tokens: int | None,
        output_tokens: int = DEFAULT_OUTPUT_TOKENS,
        headroom_tokens: int | None = None,
        output_parameter: str = "max_tokens",
        reasoning_policy: str = "none",
        mode: ContextControlMode = "off",
        policy_version: str = CONTEXT_CONTROL_POLICY_VERSION,
    ) -> "ContextPolicy":
        resolved_headroom = (
            headroom_tokens
            if headroom_tokens is not None
            else (
                compute_headroom_tokens(context_window_tokens)
                if isinstance(context_window_tokens, int) and context_window_tokens > 0
                else 512
            )
        )
        fingerprint = compute_route_fingerprint(
            capability=capability,
            provider_identity=provider_identity,
            model=model,
            output_parameter=output_parameter,
            reasoning_policy=reasoning_policy,
            context_window_tokens=context_window_tokens,
            output_tokens=output_tokens,
            headroom_tokens=resolved_headroom,
            policy_version=policy_version,
        )
        return cls(
            capability=capability,
            provider_identity=provider_identity,
            model=model,
            output_parameter=output_parameter,
            reasoning_policy=reasoning_policy,
            context_window_tokens=context_window_tokens,
            output_tokens=output_tokens,
            headroom_tokens=resolved_headroom,
            mode=mode,
            policy_version=policy_version,
            route_fingerprint=fingerprint,
        )

    @property
    def input_hard_budget(self) -> int | None:
        if self.context_window_tokens is None:
            return None
        return self.context_window_tokens - self.output_tokens - self.headroom_tokens

    @property
    def input_soft_budget(self) -> int | None:
        hard = self.input_hard_budget
        if hard is None:
            return None
        if hard <= 0:
            return 0
        return math.floor(hard * SOFT_BUDGET_RATIO)

    @property
    def is_complete_for_enforce(self) -> bool:
        return bool(
            self.provider_identity
            and self.model
            and isinstance(self.context_window_tokens, int)
            and not isinstance(self.context_window_tokens, bool)
            and self.context_window_tokens > 0
            and isinstance(self.output_tokens, int)
            and not isinstance(self.output_tokens, bool)
            and self.output_tokens > 0
            and isinstance(self.headroom_tokens, int)
            and not isinstance(self.headroom_tokens, bool)
            and self.headroom_tokens >= 0
            and self.output_parameter in VALID_OUTPUT_PARAMETERS
            and self.reasoning_policy in VALID_REASONING_POLICIES
        )

    def with_output_tokens(self, output_tokens: int) -> "ContextPolicy":
        if output_tokens == self.output_tokens:
            return self
        return ContextPolicy.create(
            capability=self.capability,
            provider_identity=self.provider_identity,
            model=self.model,
            context_window_tokens=self.context_window_tokens,
            output_tokens=output_tokens,
            headroom_tokens=self.headroom_tokens,
            output_parameter=self.output_parameter,
            reasoning_policy=self.reasoning_policy,
            mode=self.mode,
            policy_version=self.policy_version,
        )


@dataclass(frozen=True, slots=True)
class TokenEstimate:
    """Conservative local token estimate (explicitly non-billing)."""

    total_tokens: int
    system_tokens: int
    user_tokens: int
    history_tokens: int
    tools_tokens: int
    response_format_tokens: int
    protocol_tokens: int
    raw_utf8_bytes: int
    estimated: bool = True
    estimator_version: str = "heuristic_v1"

    def breakdown_dict(self) -> dict[str, int]:
        return {
            "system_tokens": self.system_tokens,
            "user_tokens": self.user_tokens,
            "history_tokens": self.history_tokens,
            "tools_tokens": self.tools_tokens,
            "response_format_tokens": self.response_format_tokens,
            "protocol_tokens": self.protocol_tokens,
        }


def _estimate_text_tokens(text: str) -> int:
    """Conservative local estimator covering CJK, ASCII prose, and dense JSON syntax."""
    if not text:
        return 0
    non_ascii = 0
    json_punct = 0
    ascii_other = 0
    for ch in text:
        code = ord(ch)
        if code > 127:
            non_ascii += 1
        elif ch in '{}[]:,"\\':
            json_punct += 1
        else:
            ascii_other += 1
    # Conservative weighting: CJK/non-ASCII ~1.15 tok/char, JSON syntax ~0.65, ASCII ~0.32.
    return max(
        1,
        math.ceil(non_ascii * 1.15 + json_punct * 0.65 + ascii_other * 0.32),
    )


def _serialize_for_estimate(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, type) and hasattr(value, "model_json_schema"):
        try:
            schema = value.model_json_schema()
            return json.dumps(schema, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        except Exception:
            return value.__name__
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    except Exception:
        return str(value)


def _message_field(msg: object, key: str, default=None):
    if isinstance(msg, dict):
        return msg.get(key, default)
    return getattr(msg, key, default)


def _normalize_message_dict(msg: object) -> dict[str, Any]:
    if isinstance(msg, dict):
        return copy.deepcopy(msg)
    out: dict[str, Any] = {"role": getattr(msg, "role", "assistant")}
    content = getattr(msg, "content", None)
    if content is not None or not getattr(msg, "tool_calls", None):
        out["content"] = content
    tool_calls = getattr(msg, "tool_calls", None)
    if tool_calls:
        normalized_calls = []
        for tc in tool_calls:
            fn = getattr(tc, "function", None)
            normalized_calls.append(
                {
                    "id": getattr(tc, "id", ""),
                    "type": getattr(tc, "type", "function"),
                    "function": {
                        "name": getattr(fn, "name", "") if fn is not None else "",
                        "arguments": getattr(fn, "arguments", "{}") if fn is not None else "{}",
                    },
                }
            )
        out["tool_calls"] = normalized_calls
    tool_call_id = getattr(msg, "tool_call_id", None)
    if tool_call_id is not None:
        out["tool_call_id"] = tool_call_id
    return out


def _estimate_single_message_tokens(msg: dict[str, Any]) -> tuple[int, int]:
    """Return (tokens, utf8_bytes) for one message."""
    serialized = _serialize_for_estimate(msg)
    byte_len = utf8_byte_len(serialized)
    content = msg.get("content")
    tokens = _estimate_text_tokens(_serialize_for_estimate(content)) if content else 0
    if msg.get("tool_calls"):
        tokens += _estimate_text_tokens(_serialize_for_estimate(msg["tool_calls"]))
    if msg.get("tool_call_id"):
        tokens += _estimate_text_tokens(str(msg["tool_call_id"]))
    return tokens, byte_len


def estimate_request_tokens(
    messages: list,
    tools: list | None = None,
    response_format: Any = None,
) -> TokenEstimate:
    """Estimate input tokens across system, user, history, tools, response_format, and protocol."""
    normalized = [_normalize_message_dict(m) for m in (messages or [])]
    last_user_idx = -1
    for idx in range(len(normalized) - 1, -1, -1):
        if normalized[idx].get("role") == "user":
            last_user_idx = idx
            break

    system_tokens = 0
    user_tokens = 0
    history_tokens = 0
    total_bytes = 0
    for idx, msg in enumerate(normalized):
        toks, nbytes = _estimate_single_message_tokens(msg)
        total_bytes += nbytes
        role = msg.get("role")
        if role == "system":
            system_tokens += toks
        elif idx == last_user_idx:
            user_tokens += toks
        else:
            history_tokens += toks

    tools_tokens = 0
    if tools:
        tools_str = _serialize_for_estimate(tools)
        tools_tokens = _estimate_text_tokens(tools_str)
        total_bytes += utf8_byte_len(tools_str)

    response_format_tokens = 0
    if response_format is not None:
        rf_str = _serialize_for_estimate(response_format)
        response_format_tokens = _estimate_text_tokens(rf_str)
        total_bytes += utf8_byte_len(rf_str)

    # Framing: ~4 tokens per message + 3 assistant priming tokens (+8 if tools present).
    protocol_tokens = len(normalized) * 4 + 3 + (8 if tools else 0)
    total_tokens = (
        system_tokens
        + user_tokens
        + history_tokens
        + tools_tokens
        + response_format_tokens
        + protocol_tokens
    )
    return TokenEstimate(
        total_tokens=total_tokens,
        system_tokens=system_tokens,
        user_tokens=user_tokens,
        history_tokens=history_tokens,
        tools_tokens=tools_tokens,
        response_format_tokens=response_format_tokens,
        protocol_tokens=protocol_tokens,
        raw_utf8_bytes=total_bytes,
        estimated=True,
    )


def _canonical_messages_digest(messages: list[dict[str, Any]]) -> tuple[str, int]:
    encoded = json.dumps(
        messages,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    raw = encoded.encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), len(raw)


def _extract_evidence_ids_from_tool_payload(payload: object) -> set[str]:
    """Return IDs of evidence items whose FULL text is present in a tool JSON payload."""
    visible: set[str] = set()
    if not isinstance(payload, dict) or "error" in payload:
        return visible
    # Document retrieval tools: chunks + chunk_ids aligned, non-empty strings
    chunks = payload.get("chunks")
    chunk_ids = payload.get("chunk_ids")
    if (
        isinstance(chunks, list)
        and isinstance(chunk_ids, list)
        and len(chunks) == len(chunk_ids)
    ):
        for cid, chunk_text in zip(chunk_ids, chunks):
            if (
                isinstance(cid, str)
                and cid.strip()
                and isinstance(chunk_text, str)
                and chunk_text.strip()
            ):
                visible.add(cid)
    # Knowledge base tools: evidence list items with full "text" (not already_observed stubs)
    evidence_list = payload.get("evidence")
    if isinstance(evidence_list, list):
        for item in evidence_list:
            if (
                isinstance(item, dict)
                and not item.get("already_observed")
                and not item.get("omitted_for_budget")
                and isinstance(item.get("evidence_id"), str)
                and item["evidence_id"].strip()
                and isinstance(item.get("text"), str)
                and item["text"].strip()
            ):
                visible.add(item["evidence_id"])
    return visible


def extract_visible_evidence_ids(messages: list[dict[str, Any]]) -> frozenset[str]:
    """Extract all evidence IDs whose full text is visibly presented in ``messages``."""
    visible: set[str] = set()
    for msg in messages:
        if msg.get("role") != "tool":
            continue
        content = msg.get("content")
        if not isinstance(content, str):
            continue
        try:
            parsed = json.loads(content)
        except (TypeError, json.JSONDecodeError):
            continue
        visible.update(_extract_evidence_ids_from_tool_payload(parsed))
    return frozenset(visible)


def _is_evidence_tool_payload(payload: object) -> bool:
    if not isinstance(payload, dict):
        return False
    return (
        ("chunks" in payload and "chunk_ids" in payload)
        or isinstance(payload.get("evidence"), list)
    )


@dataclass(frozen=True, slots=True)
class PreparedContext:
    """Immutable model-facing copy derived from canonical messages."""

    messages: list[dict[str, Any]]
    estimate: TokenEstimate
    estimated_input_tokens: int
    visible_evidence_ids: frozenset[str]
    reductions: tuple[str, ...]
    policy_version: str
    route_fingerprint: str
    source_revision: str
    source_sha256: str
    view_sha256: str
    retained_unit_ids: tuple[str, ...]
    raw_utf8_bytes: int
    view_utf8_bytes: int
    soft_budget_exceeded: bool = False
    hard_budget_exceeded: bool = False
    would_reduce: bool = False
    would_reject: bool = False
    binding_mismatch: bool = False


@dataclass
class _ConversationUnit:
    unit_id: str
    kind: str  # "system" | "user" | "assistant" | "tool_batch" | "ephemeral"
    messages: list[dict[str, Any]]
    call_ids: frozenset[str] = frozenset()
    protected: bool = False


def _segment_into_units(
    messages: list[dict[str, Any]],
    *,
    protected_call_ids: frozenset[str],
    ephemeral_count: int = 0,
) -> list[_ConversationUnit]:
    """Group messages into atomic units so assistant tool_calls and tool results never split."""
    units: list[_ConversationUnit] = []
    n = len(messages)
    ephemeral_start = n - ephemeral_count if ephemeral_count > 0 else n
    last_user_idx = -1
    for i in range(ephemeral_start - 1, -1, -1):
        if messages[i].get("role") == "user":
            last_user_idx = i
            break

    idx = 0
    unit_seq = 0
    while idx < ephemeral_start:
        msg = messages[idx]
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            call_ids = [
                tc.get("id")
                for tc in (msg.get("tool_calls") or [])
                if isinstance(tc, dict) and isinstance(tc.get("id"), str) and tc.get("id")
            ]
            batch_msgs = [msg]
            responded_ids: set[str] = set()
            j = idx + 1
            while j < ephemeral_start and messages[j].get("role") == "tool":
                tmsg = messages[j]
                batch_msgs.append(tmsg)
                tid = tmsg.get("tool_call_id")
                if isinstance(tid, str) and tid:
                    responded_ids.add(tid)
                j += 1
            unanswered = bool(set(call_ids) - responded_ids)
            is_protected = unanswered or bool(set(call_ids) & protected_call_ids)
            units.append(
                _ConversationUnit(
                    unit_id=f"u{unit_seq}:batch",
                    kind="tool_batch",
                    messages=batch_msgs,
                    call_ids=frozenset(call_ids),
                    protected=is_protected,
                )
            )
            idx = j
            unit_seq += 1
            continue

        is_protected = role == "system" or idx == last_user_idx
        units.append(
            _ConversationUnit(
                unit_id=f"u{unit_seq}:{role or 'msg'}",
                kind=role or "msg",
                messages=[msg],
                protected=is_protected,
            )
        )
        idx += 1
        unit_seq += 1

    # Always protect the most recent tool_batch so the model retains its latest observation.
    for unit in reversed(units):
        if unit.kind == "tool_batch":
            unit.protected = True
            break

    # Append ephemeral messages (e.g. [Current state]) as protected trailing units.
    for offset in range(ephemeral_start, n):
        units.append(
            _ConversationUnit(
                unit_id=f"u{unit_seq}:ephemeral",
                kind="ephemeral",
                messages=[messages[offset]],
                protected=True,
            )
        )
        unit_seq += 1
    return units


def _flatten_units(units: list[_ConversationUnit]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for unit in units:
        out.extend(unit.messages)
    return out


def _dedupe_repeated_evidence_in_units(units: list[_ConversationUnit]) -> bool:
    """Keep full text for each evidence ID only in its most recent tool message."""
    seen_latest: set[str] = set()
    changed = False
    for unit in reversed(units):
        if unit.kind != "tool_batch":
            continue
        for msg in reversed(unit.messages):
            if msg.get("role") != "tool" or not isinstance(msg.get("content"), str):
                continue
            try:
                parsed = json.loads(msg["content"])
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(parsed, dict) or "error" in parsed:
                continue

            # Document retrieval payload: chunks + chunk_ids
            chunks = parsed.get("chunks")
            chunk_ids = parsed.get("chunk_ids")
            if (
                isinstance(chunks, list)
                and isinstance(chunk_ids, list)
                and len(chunks) == len(chunk_ids)
            ):
                new_chunks: list[str] = []
                new_ids: list[str] = []
                page_numbers = parsed.get("page_numbers")
                has_pages = isinstance(page_numbers, list) and len(page_numbers) == len(chunk_ids)
                new_pages: list[Any] = []
                deduped_ids: list[str] = []
                local_changed = False
                for pos, (cid, text) in enumerate(zip(chunk_ids, chunks)):
                    if isinstance(cid, str) and cid in seen_latest:
                        deduped_ids.append(cid)
                        local_changed = True
                    else:
                        if isinstance(cid, str) and isinstance(text, str) and text.strip():
                            seen_latest.add(cid)
                        new_ids.append(cid)
                        new_chunks.append(text)
                        if has_pages:
                            new_pages.append(page_numbers[pos])
                if local_changed:
                    parsed["chunk_ids"] = new_ids
                    parsed["chunks"] = new_chunks
                    if has_pages:
                        parsed["page_numbers"] = new_pages
                    parsed["deduplicated_chunk_ids"] = list(
                        dict.fromkeys([*(parsed.get("deduplicated_chunk_ids") or []), *deduped_ids])
                    )
                    msg["content"] = json.dumps(parsed, ensure_ascii=False)
                    changed = True

            # Knowledge base payload: evidence list
            ev_list = parsed.get("evidence")
            if isinstance(ev_list, list):
                local_changed = False
                new_ev: list[Any] = []
                for item in ev_list:
                    if not isinstance(item, dict):
                        new_ev.append(item)
                        continue
                    eid = item.get("evidence_id")
                    if isinstance(eid, str) and eid in seen_latest and "text" in item:
                        stub = {k: v for k, v in item.items() if k != "text"}
                        stub["already_observed"] = True
                        new_ev.append(stub)
                        local_changed = True
                    else:
                        if (
                            isinstance(eid, str)
                            and not item.get("already_observed")
                            and isinstance(item.get("text"), str)
                            and item["text"].strip()
                        ):
                            seen_latest.add(eid)
                        new_ev.append(item)
                if local_changed:
                    parsed["evidence"] = new_ev
                    msg["content"] = json.dumps(parsed, ensure_ascii=False)
                    changed = True
    return changed


def _latest_tool_batch_id(units: list[_ConversationUnit]) -> str | None:
    """Return the unit_id of the most recent tool_batch, if any."""
    for unit in reversed(units):
        if unit.kind == "tool_batch":
            return unit.unit_id
    return None


def _trim_old_non_evidence_tool_bodies(
    units: list[_ConversationUnit],
    *,
    protected_call_ids: frozenset[str],
    include_protected_non_evidence: bool = False,
) -> bool:
    """Replace old non-evidence tool JSON bodies with compact valid JSON summaries.

    Never trims the latest tool_batch or any explicitly protected tool_call_id,
    even in aggressive overflow retry mode.
    """
    latest_batch_id = _latest_tool_batch_id(units)
    changed = False
    for unit in units:
        if unit.kind != "tool_batch":
            continue
        if unit.unit_id == latest_batch_id:
            continue
        if unit.protected and not include_protected_non_evidence:
            continue
        call_name_by_id: dict[str, str] = {}
        for msg in unit.messages:
            if msg.get("role") == "assistant":
                for tc in msg.get("tool_calls") or []:
                    if isinstance(tc, dict) and isinstance(tc.get("id"), str):
                        fn = tc.get("function") or {}
                        call_name_by_id[tc["id"]] = str(fn.get("name") or "")
        for msg in unit.messages:
            if msg.get("role") != "tool":
                continue
            call_id = msg.get("tool_call_id")
            if call_id in protected_call_ids:
                continue
            content = msg.get("content")
            if not isinstance(content, str):
                continue
            try:
                parsed = json.loads(content)
            except (TypeError, json.JSONDecodeError):
                continue
            if _is_evidence_tool_payload(parsed):
                continue
            if isinstance(parsed, dict) and parsed.get("omitted_for_budget") is True:
                continue
            compact = {
                "tool": call_name_by_id.get(str(call_id), "tool"),
                "status": "error" if (isinstance(parsed, dict) and "error" in parsed) else "ok",
                "omitted_for_budget": True,
            }
            compact_str = json.dumps(compact, ensure_ascii=False)
            if utf8_byte_len(compact_str) < utf8_byte_len(content):
                msg["content"] = compact_str
                changed = True
    return changed


def _trim_oldest_evidence_items(
    units: list[_ConversationUnit],
    *,
    protected_call_ids: frozenset[str] = frozenset(),
) -> bool:
    """Drop whole oldest evidence entries (never mid-string) during aggressive overflow shrink.

    Never omits evidence from the latest tool_batch or any explicitly protected tool_call_id.
    """
    latest_batch_id = _latest_tool_batch_id(units)
    for unit in units:
        if unit.kind != "tool_batch":
            continue
        if unit.unit_id == latest_batch_id:
            continue
        for msg in unit.messages:
            if msg.get("role") != "tool" or not isinstance(msg.get("content"), str):
                continue
            if msg.get("tool_call_id") in protected_call_ids:
                continue
            try:
                parsed = json.loads(msg["content"])
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(parsed, dict):
                continue
            chunks = parsed.get("chunks")
            chunk_ids = parsed.get("chunk_ids")
            if isinstance(chunks, list) and isinstance(chunk_ids, list) and chunks:
                parsed["chunks"] = []
                parsed["chunk_ids"] = []
                if "page_numbers" in parsed:
                    parsed["page_numbers"] = []
                parsed["omitted_for_budget"] = True
                msg["content"] = json.dumps(parsed, ensure_ascii=False)
                return True
            ev_list = parsed.get("evidence")
            if isinstance(ev_list, list) and any(
                isinstance(item, dict) and "text" in item for item in ev_list
            ):
                parsed["evidence"] = [
                    {**{k: v for k, v in item.items() if k != "text"}, "omitted_for_budget": True}
                    if isinstance(item, dict)
                    else item
                    for item in ev_list
                ]
                msg["content"] = json.dumps(parsed, ensure_ascii=False)
                return True
    return False


def _drop_oldest_unprotected_unit(units: list[_ConversationUnit]) -> bool:
    """Drop the oldest unprotected tool_batch or history message atomically."""
    for idx, unit in enumerate(units):
        if unit.protected:
            continue
        units.pop(idx)
        return True
    return False


def prepare_model_context(
    messages: list,
    *,
    tools: list | None = None,
    response_format: Any = None,
    policy: ContextPolicy,
    protected_call_ids: frozenset[str] = frozenset(),
    source_revision: str = "0",
    extra_call_messages: list | None = None,
    ephemeral_system_suffix: str | None = None,
    aggressive: bool = False,
    target_budget: int | None = None,
    binding_mismatch: bool = False,
) -> PreparedContext:
    """Build an independent model-facing copy without mutating canonical ``messages``."""
    canonical_copy = [_normalize_message_dict(m) for m in (messages or [])]
    source_sha256, raw_utf8_bytes = _canonical_messages_digest(canonical_copy)

    # Assemble working copy with optional ephemeral call additions (never written back to canonical)
    working = copy.deepcopy(canonical_copy)
    ephemeral_count = 0
    if ephemeral_system_suffix is not None and working and working[0].get("role") == "system":
        working[0]["content"] = f"{working[0].get('content') or ''}\n\n{ephemeral_system_suffix}"
    elif extra_call_messages:
        extra_norm = [_normalize_message_dict(m) for m in extra_call_messages]
        working.extend(extra_norm)
        ephemeral_count = len(extra_norm)

    hard_budget = policy.input_hard_budget
    soft_budget = policy.input_soft_budget
    effective_target = target_budget if target_budget is not None else hard_budget

    # Off mode or unknown/mismatched capacity: return untouched copy without reduction
    if policy.mode == "off" or binding_mismatch or effective_target is None:
        est = estimate_request_tokens(working, tools=tools, response_format=response_format)
        view_sha256, view_utf8_bytes = _canonical_messages_digest(working)
        units = _segment_into_units(
            working, protected_call_ids=protected_call_ids, ephemeral_count=ephemeral_count
        )
        return PreparedContext(
            messages=working,
            estimate=est,
            estimated_input_tokens=est.total_tokens,
            visible_evidence_ids=extract_visible_evidence_ids(working),
            reductions=(),
            policy_version=policy.policy_version,
            route_fingerprint=policy.route_fingerprint,
            source_revision=source_revision,
            source_sha256=source_sha256,
            view_sha256=view_sha256,
            retained_unit_ids=tuple(u.unit_id for u in units),
            raw_utf8_bytes=raw_utf8_bytes,
            view_utf8_bytes=view_utf8_bytes,
            soft_budget_exceeded=False,
            hard_budget_exceeded=False,
            would_reduce=False,
            would_reject=False,
            binding_mismatch=binding_mismatch,
        )

    # In shadow mode, simulate reduction on a throwaway clone while returning untouched working copy.
    sim_working = copy.deepcopy(working)
    units = _segment_into_units(
        sim_working, protected_call_ids=protected_call_ids, ephemeral_count=ephemeral_count
    )
    reductions: list[str] = []

    def current_estimate() -> TokenEstimate:
        return estimate_request_tokens(
            _flatten_units(units), tools=tools, response_format=response_format
        )

    est = current_estimate()
    needs_reduction = (
        effective_target <= 0
        or est.total_tokens > effective_target
        or aggressive
    )
    if needs_reduction and effective_target > 0:
        # Step 1 & 2: Deduplicate repeated evidence bodies (keep latest full text)
        if _dedupe_repeated_evidence_in_units(units):
            reductions.append("dedupe_repeated_evidence")
            est = current_estimate()

        # Step 3: Trim old non-evidence tool bodies
        if (est.total_tokens > effective_target or aggressive) and _trim_old_non_evidence_tool_bodies(
            units, protected_call_ids=protected_call_ids
        ):
            reductions.append("trim_old_non_evidence_tools")
            est = current_estimate()

        # Step 4: Drop oldest unprotected atomic units (complete tool batches or old history)
        dropped_any = False
        while (est.total_tokens > effective_target or (aggressive and not reductions)) and _drop_oldest_unprotected_unit(units):
            dropped_any = True
            est = current_estimate()
            if aggressive and est.total_tokens <= effective_target:
                break
        if dropped_any:
            reductions.append("drop_old_units")

        # Aggressive single-retry shrink only: drop non-essential tool bodies / oldest whole evidence
        if aggressive and (est.total_tokens > effective_target or not reductions):
            if _trim_old_non_evidence_tool_bodies(
                units,
                protected_call_ids=protected_call_ids,
                include_protected_non_evidence=True,
            ):
                reductions.append("aggressive_trim_non_evidence_tools")
                est = current_estimate()
            while est.total_tokens > effective_target and _trim_oldest_evidence_items(
                units, protected_call_ids=protected_call_ids
            ):
                reductions.append("aggressive_omit_oldest_evidence")
                est = current_estimate()

    sim_messages = _flatten_units(units)
    sim_exceeds_hard = hard_budget is None or hard_budget <= 0 or est.total_tokens > hard_budget
    sim_exceeds_soft = soft_budget is not None and est.total_tokens > soft_budget

    if policy.mode == "shadow":
        # Shadow mode NEVER modifies sent messages or rejects; it records would_reduce / would_reject.
        raw_est = estimate_request_tokens(working, tools=tools, response_format=response_format)
        view_sha256, view_utf8_bytes = _canonical_messages_digest(working)
        raw_units = _segment_into_units(
            working, protected_call_ids=protected_call_ids, ephemeral_count=ephemeral_count
        )
        return PreparedContext(
            messages=working,
            estimate=raw_est,
            estimated_input_tokens=raw_est.total_tokens,
            visible_evidence_ids=extract_visible_evidence_ids(working),
            reductions=tuple(reductions),
            policy_version=policy.policy_version,
            route_fingerprint=policy.route_fingerprint,
            source_revision=source_revision,
            source_sha256=source_sha256,
            view_sha256=view_sha256,
            retained_unit_ids=tuple(u.unit_id for u in raw_units),
            raw_utf8_bytes=raw_utf8_bytes,
            view_utf8_bytes=view_utf8_bytes,
            soft_budget_exceeded=sim_exceeds_soft,
            hard_budget_exceeded=False,
            would_reduce=bool(reductions),
            would_reject=sim_exceeds_hard,
            binding_mismatch=False,
        )

    view_sha256, view_utf8_bytes = _canonical_messages_digest(sim_messages)
    return PreparedContext(
        messages=sim_messages,
        estimate=est,
        estimated_input_tokens=est.total_tokens,
        visible_evidence_ids=extract_visible_evidence_ids(sim_messages),
        reductions=tuple(reductions),
        policy_version=policy.policy_version,
        route_fingerprint=policy.route_fingerprint,
        source_revision=source_revision,
        source_sha256=source_sha256,
        view_sha256=view_sha256,
        retained_unit_ids=tuple(u.unit_id for u in units),
        raw_utf8_bytes=raw_utf8_bytes,
        view_utf8_bytes=view_utf8_bytes,
        soft_budget_exceeded=sim_exceeds_soft,
        hard_budget_exceeded=sim_exceeds_hard,
        would_reduce=bool(reductions),
        would_reject=sim_exceeds_hard,
        binding_mismatch=False,
    )


async def accept_model_response(
    prepared: PreparedContext,
    response: object,
    *,
    ownership_fence: Callable[[], Awaitable[None]] | None = None,
    seen_evidence_ids: set[str] | None = None,
    reject_truncated: bool = False,
) -> object:
    """Unified acceptance gate before committing seen evidence or advancing transcript.

    Must run across ALL branches (final text, control, blocked, business tools).
    Lost ownership or truncated output prevents mutating ``seen_evidence_ids``.
    """
    choices = _message_field(response, "choices", []) or []
    if not choices:
        raise RuntimeError("model response has no choices")
    finish_reason = _message_field(choices[0], "finish_reason")
    if reject_truncated and finish_reason == "length":
        raise ModelOutputTruncatedError("model output reached its token limit")
    if ownership_fence is not None:
        await ownership_fence()
    if seen_evidence_ids is not None:
        seen_evidence_ids.update(prepared.visible_evidence_ids)
    return response


_OVERFLOW_CODES = frozenset({
    "context_length_exceeded",
    "string_above_max_length",
})
_OVERFLOW_PHRASES = (
    "maximum context length",
    "context length exceeded",
    "context_length_exceeded",
    "prompt is too long",
    "input is too long",
    "too many tokens",
    "exceeds the context window",
)


def is_provider_context_overflow_error(exc: BaseException) -> bool:
    """Return True ONLY for recognizable provider input-context-overflow errors."""
    status = getattr(exc, "status_code", None)
    if status not in {400, 413}:
        return False
    code = getattr(exc, "code", None)
    if isinstance(code, str) and code.lower() in _OVERFLOW_CODES:
        return True
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error") if isinstance(body.get("error"), dict) else body
        err_code = err.get("code") if isinstance(err, dict) else None
        if isinstance(err_code, str) and err_code.lower() in _OVERFLOW_CODES:
            return True
        err_msg = str(err.get("message") or "").lower() if isinstance(err, dict) else ""
        if any(phrase in err_msg for phrase in _OVERFLOW_PHRASES):
            return True
    message = str(exc).lower()
    return any(phrase in message for phrase in _OVERFLOW_PHRASES)


class ContextMetricsRecorder:
    """Bounded in-memory observability ledger for context control (numbers/IDs only)."""

    def __init__(self, max_entries: int = 500) -> None:
        self._records: deque[dict[str, Any]] = deque(maxlen=max_entries)

    def record(
        self,
        *,
        policy: ContextPolicy,
        prepared: PreparedContext,
        provider_attempts: int,
        overflow_recoveries: int = 0,
        actual_prompt_tokens: int | None = None,
        actual_completion_tokens: int | None = None,
    ) -> dict[str, Any]:
        input_hard_budget = None if prepared.binding_mismatch else policy.input_hard_budget
        input_soft_budget = None if prepared.binding_mismatch else policy.input_soft_budget
        estimation_delta = (
            actual_prompt_tokens - prepared.estimated_input_tokens
            if isinstance(actual_prompt_tokens, int)
            else None
        )
        entry: dict[str, Any] = {
            "capability": policy.capability,
            "mode": policy.mode,
            "policy_version": policy.policy_version,
            "route_fingerprint": policy.route_fingerprint,
            "input_hard_budget": input_hard_budget,
            "input_soft_budget": input_soft_budget,
            "output_tokens": policy.output_tokens,
            "headroom_tokens": policy.headroom_tokens,
            "estimated_input_tokens": prepared.estimated_input_tokens,
            "breakdown": prepared.estimate.breakdown_dict(),
            "raw_utf8_bytes": prepared.raw_utf8_bytes,
            "view_utf8_bytes": prepared.view_utf8_bytes,
            "reductions": list(prepared.reductions),
            "would_reduce": prepared.would_reduce,
            "would_reject": prepared.would_reject,
            "binding_mismatch": prepared.binding_mismatch,
            "provider_attempts": provider_attempts,
            "overflow_recoveries": overflow_recoveries,
            "actual_prompt_tokens": actual_prompt_tokens,
            "actual_completion_tokens": actual_completion_tokens,
            "estimation_delta_tokens": estimation_delta,
        }
        self._records.append(entry)
        logger.info(
            "[context_control] capability=%s mode=%s policy=%s route=%s est=%d hard=%s "
            "raw_bytes=%d view_bytes=%d reductions=%s would_reduce=%s would_reject=%s "
            "mismatch=%s attempts=%d recoveries=%d actual_prompt=%s delta=%s",
            policy.capability,
            policy.mode,
            policy.policy_version,
            policy.route_fingerprint[:12],
            prepared.estimated_input_tokens,
            input_hard_budget,
            prepared.raw_utf8_bytes,
            prepared.view_utf8_bytes,
            ",".join(prepared.reductions) or "none",
            prepared.would_reduce,
            prepared.would_reject,
            prepared.binding_mismatch,
            provider_attempts,
            overflow_recoveries,
            actual_prompt_tokens,
            estimation_delta,
        )
        return entry

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        items = list(self._records)
        return items[-limit:]

    def clear(self) -> None:
        self._records.clear()


context_metrics = ContextMetricsRecorder()
