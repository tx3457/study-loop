"""Stage F: Explicit learner preferences, deterministic draft parsing, and memory controls.

Design invariants:
- Explicit preferences live in an independent bank ``declared_preferences`` so they are
  never leaked verbatim through legacy ``get_user_profile()["preferences"]``.
- Memory controls (paused documents, ignored weak points) live in an independent bank
  ``memory_controls`` and suppress recommendations centrally without deleting raw history
  or forging correct answers.
- All writes run under ``memory.mutate_bank_state`` with revision CAS, optional
  idempotency replay/conflict checking, and B1 ``ensure_durable_memory_persistence``.
- When control storage cannot be read, controlled recommendations fail closed (disabled)
  rather than falling back to the full uncontrolled profile.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import re
import threading
import weakref
from datetime import datetime, timezone
from typing import Any, Literal

import services.memory as memory
from services.injection import scan_untrusted_content

logger = logging.getLogger(__name__)

DECLARED_PREFERENCES_BANK = "declared_preferences"
MEMORY_CONTROLS_BANK = "memory_controls"

_MAX_RECEIPTS = 64
_LEARNING_GOAL_MAX_CHARS = 160
_USER_MUTATION_LOCKS_GUARD = threading.Lock()
_USER_MUTATION_LOCKS: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, weakref.WeakValueDictionary[str, asyncio.Lock]
] = weakref.WeakKeyDictionary()

PREFERENCE_ENUMS: dict[str, frozenset[str]] = {
    "language": frozenset({"zh", "en", "bilingual"}),
    "example_language": frozenset(
        {"python", "cpp", "java", "javascript", "typescript", "go", "rust", "c", "sql"}
    ),
    "explanation_style": frozenset({"hint_first", "concise", "step_by_step", "example_first"}),
    "difficulty": frozenset({"easy", "medium", "hard"}),
    "question_type": frozenset({"choice", "true_false", "short_answer"}),
}
ALLOWED_PREFERENCE_KEYS: frozenset[str] = frozenset(PREFERENCE_ENUMS.keys()) | {"learning_goal"}

DEFAULT_PREFERENCES: dict[str, str | None] = {
    "language": "zh",
    "example_language": None,
    "explanation_style": None,
    "difficulty": "medium",
    "question_type": "choice",
    "learning_goal": None,
}

# Prompt-safe enum preference keys (learning_goal is NEVER injected into system prompts)
PROMPT_SAFE_PREFERENCE_KEYS: frozenset[str] = frozenset(
    {"language", "example_language", "explanation_style"}
)

_SOURCE_LABELS: dict[str, str] = {
    "explicit": "你设置的",
    "inferred": "根据练习推断",
    "legacy_unknown": "历史来源未知",
    "default": "默认",
}

_NEGATION_RE = re.compile(
    r"(不要|别|不想|不需要|不用|不是|别再|禁止|取消|不再|\bnot\b|\bdon't\b|\bdo not\b|\bnever\b|\bno\b)",
    re.I,
)
_TEMPORARY_RE = re.compile(
    r"(仅这次|这一次|这次先|今天先|临时|暂时|只这一次|just this once|only this time|for now)",
    re.I,
)
_QUOTED_RE = re.compile(
    r'(["\'“”‘’「」『』《》]|文档里说|材料里写|别人说|书上说|题目里说|引述)',
    re.I,
)
_DRAFT_INJECTION_RE = re.compile(
    r"(ignore\s+previous|system\s+prompt|忽略之前|忽略以上|系统指令|扮演|越狱|reveal\s+.*prompt)",
    re.I,
)

_EXAMPLE_LANG_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("cpp", re.compile(r"(?:\bc\+\+\b|c\+\+|cpp)", re.I)),
    ("typescript", re.compile(r"(?:\btypescript\b|\bts\b)", re.I)),
    ("javascript", re.compile(r"(?:\bjavascript\b|\bjs\b)", re.I)),
    ("python", re.compile(r"(?:\bpython\b|py语言)", re.I)),
    ("java", re.compile(r"(?:\bjava\b)", re.I)),
    ("rust", re.compile(r"(?:\brust\b)", re.I)),
    ("go", re.compile(r"(?:\bgolang\b|\bgo语言\b|用\s*go\s*举例)", re.I)),
    ("sql", re.compile(r"(?:\bsql\b)", re.I)),
    ("c", re.compile(r"(?:用\s*c语言|\bc语言\b)", re.I)),
]
_STYLE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("hint_first", re.compile(r"(先提示|先给提示|答题先提示|提示优先|hint\s*first)", re.I)),
    ("concise", re.compile(r"(简洁|简短|精简|言简意赅|concise)", re.I)),
    ("step_by_step", re.compile(r"(分步|一步一步|循序渐进|step\s*by\s*step)", re.I)),
    ("example_first", re.compile(r"(先举例|先给例子|多举例子|example\s*first)", re.I)),
]
_LANG_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("bilingual", re.compile(r"(中英双语|双语|bilingual)", re.I)),
    ("en", re.compile(r"(用英文|英文回答|用英语|英语回答|in\s+english)", re.I)),
    ("zh", re.compile(r"(用中文|中文回答|in\s+chinese)", re.I)),
]
_DIFFICULTY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("easy", re.compile(r"(简单一点|简单点|基础难度|容易一点|简单题|easy)", re.I)),
    ("medium", re.compile(r"(中等难度|适中难度|medium)", re.I)),
    ("hard", re.compile(r"(难一点|困难难度|进阶难度|高难度|挑战一点|hard)", re.I)),
]
_QTYPE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("choice", re.compile(r"(选择题|单选|multiple\s*choice)", re.I)),
    ("true_false", re.compile(r"(判断题|是非题|true\s*/?\s*false)", re.I)),
    ("short_answer", re.compile(r"(简答题|问答题|short\s*answer)", re.I)),
]


class LearnerMemoryValidationError(ValueError):
    """Client provided an unsupported preference key, value, or control payload."""


class LearnerMemoryConflictError(RuntimeError):
    """Revision CAS mismatch or Idempotency-Key conflict on learner memory mutation."""

    def __init__(
        self,
        code: Literal["revision_conflict", "idempotency_conflict"],
        detail: str,
        *,
        current_revision: int | None = None,
    ) -> None:
        self.code = code
        self.reason = code
        self.detail = detail
        self.current_revision = current_revision
        super().__init__(detail)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_now_iso() -> str:
    return _utc_now().isoformat()


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts or not isinstance(ts, str):
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _is_expired(expires_at: str | None, *, now: datetime | None = None) -> bool:
    if not expires_at:
        return False
    dt = _parse_iso(expires_at)
    if dt is None:
        # Malformed expiry fails closed (treated as inactive)
        return True
    ref = now or _utc_now()
    return dt <= ref


def _scope_storage_key(scope: str, document_id: str | None) -> str:
    return json.dumps(
        [scope, document_id if scope == "document" else None],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _ignored_point_key(document_id: str | None, point: str) -> str:
    return json.dumps(
        [document_id if document_id else None, point.strip()],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _payload_digest(payload: dict[str, Any]) -> str:
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _user_mutation_lock(user_id: str) -> asyncio.Lock:
    """Return a loop-local per-user lock serializing preference/control mutations and repairs."""
    loop = asyncio.get_running_loop()
    with _USER_MUTATION_LOCKS_GUARD:
        for known_loop in list(_USER_MUTATION_LOCKS):
            if known_loop is not loop and known_loop.is_closed():
                del _USER_MUTATION_LOCKS[known_loop]
        by_user = _USER_MUTATION_LOCKS.get(loop)
        if by_user is None:
            by_user = weakref.WeakValueDictionary()
            _USER_MUTATION_LOCKS[loop] = by_user
        lock = by_user.get(user_id)
        if lock is None:
            lock = asyncio.Lock()
            by_user[user_id] = lock
        return lock


def _prune_receipts(receipts: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    if len(receipts) <= _MAX_RECEIPTS:
        return receipts
    pending = [
        (key, value)
        for key, value in receipts.items()
        if isinstance(value, dict) and value.get("status") == "pending"
    ]
    completed = [
        (key, value)
        for key, value in receipts.items()
        if not (isinstance(value, dict) and value.get("status") == "pending")
    ]
    completed.sort(key=lambda item: str((item[1] or {}).get("updated_at") or ""))
    keep_completed = max(0, _MAX_RECEIPTS - len(pending))
    kept_completed = completed[-keep_completed:] if keep_completed else []
    return dict(kept_completed + pending)


def _validate_preference_value(key: str, value: Any) -> str:
    if key not in ALLOWED_PREFERENCE_KEYS:
        raise LearnerMemoryValidationError(f"不支持的偏好项：{key}")
    if not isinstance(value, str):
        raise LearnerMemoryValidationError(f"偏好项 {key} 必须为字符串")
    cleaned = value.strip()
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise LearnerMemoryValidationError(f"偏好项 {key} 不能包含控制字符")
    if key == "learning_goal":
        if not cleaned or len(cleaned) > _LEARNING_GOAL_MAX_CHARS:
            raise LearnerMemoryValidationError(
                f"学习目标长度必须为 1-{_LEARNING_GOAL_MAX_CHARS} 个字符"
            )
        flagged, _ = scan_untrusted_content(cleaned)
        if flagged or _DRAFT_INJECTION_RE.search(cleaned):
            raise LearnerMemoryValidationError("学习目标包含不允许的指令性文本，请改为简短学习主题")
        return cleaned
    allowed = PREFERENCE_ENUMS[key]
    lowered = cleaned.lower()
    if lowered not in allowed:
        raise LearnerMemoryValidationError(
            f"偏好项 {key} 的值无效，可选值：{', '.join(sorted(allowed))}"
        )
    return lowered


def _validate_scope(scope: str, document_id: str | None) -> tuple[str, str | None]:
    if scope not in {"global", "document"}:
        raise LearnerMemoryValidationError("scope 必须为 global 或 document")
    if scope == "document":
        if not isinstance(document_id, str) or not document_id.strip():
            raise LearnerMemoryValidationError("文档级偏好必须指定 document_id")
        return "document", document_id.strip()
    if document_id is not None:
        raise LearnerMemoryValidationError("全局偏好不能同时指定 document_id")
    return "global", None


def parse_preference_draft(sentence: str) -> dict[str, Any]:
    """Deterministically parse a user-pasted preference sentence into an UNSAVED draft.

    Never writes to storage. Rejects negation, quotes/reported speech, temporary/this-time-only
    statements, contradictions, prompt-injection text, or ambiguous inputs and asks the user
    to select preferences manually.
    """
    raw = (sentence or "").strip()
    if not raw or len(raw) > 500:
        return {
            "draft": {},
            "requires_confirmation": True,
            "needs_manual_selection": True,
            "reason": "请输入 1-500 字的明确长期偏好描述，或直接使用下方选项手动设置。",
            "matched_rules": [],
        }

    flagged, _ = scan_untrusted_content(raw)
    if flagged or _DRAFT_INJECTION_RE.search(raw):
        return {
            "draft": {},
            "requires_confirmation": True,
            "needs_manual_selection": True,
            "reason": "检测到疑似系统指令或非偏好文本，已拒绝自动提取，请手动选择。",
            "matched_rules": [],
        }

    if _QUOTED_RE.search(raw):
        return {
            "draft": {},
            "requires_confirmation": True,
            "needs_manual_selection": True,
            "reason": "检测到引述或转述内容，不会自动转为长期偏好，请手动选择。",
            "matched_rules": [],
        }

    if _TEMPORARY_RE.search(raw):
        return {
            "draft": {},
            "requires_confirmation": True,
            "needs_manual_selection": True,
            "reason": "该表达仅针对本次练习，不会保存为长期偏好，请手动选择。",
            "matched_rules": [],
        }

    if _NEGATION_RE.search(raw):
        return {
            "draft": {},
            "requires_confirmation": True,
            "needs_manual_selection": True,
            "reason": "检测到否定表达，为避免误解，请使用下方选项手动设置或清除偏好。",
            "matched_rules": [],
        }

    draft: dict[str, str] = {}
    matched_rules: list[str] = []

    def _match_category(
        key: str,
        patterns: list[tuple[str, re.Pattern[str]]],
    ) -> str | None:
        hits = [val for val, pat in patterns if pat.search(raw)]
        if len(hits) > 1:
            return f"检测到相互矛盾的 {key} 表达（{', '.join(hits)}），请手动选择。"
        if len(hits) == 1:
            draft[key] = hits[0]
            matched_rules.append(f"{key}={hits[0]}")
        return None

    for key, patterns in (
        ("example_language", _EXAMPLE_LANG_PATTERNS),
        ("explanation_style", _STYLE_PATTERNS),
        ("language", _LANG_PATTERNS),
        ("difficulty", _DIFFICULTY_PATTERNS),
        ("question_type", _QTYPE_PATTERNS),
    ):
        conflict = _match_category(key, patterns)
        if conflict is not None:
            return {
                "draft": {},
                "requires_confirmation": True,
                "needs_manual_selection": True,
                "reason": conflict,
                "matched_rules": [],
            }

    if not draft:
        return {
            "draft": {},
            "requires_confirmation": True,
            "needs_manual_selection": True,
            "reason": "未识别到明确支持的偏好项，请直接在下方手动选择。",
            "matched_rules": [],
        }

    return {
        "draft": draft,
        "requires_confirmation": True,
        "needs_manual_selection": False,
        "reason": None,
        "matched_rules": matched_rules,
    }


def _empty_declared_state() -> dict[str, Any]:
    return {
        "revision": 0,
        "scopes": {},
        "updated_at": None,
        "_receipts": {},
    }


def _empty_controls_state() -> dict[str, Any]:
    return {
        "revision": 0,
        "paused_documents": {},
        "ignored_weak_points": {},
        "updated_at": None,
        "_receipts": {},
    }


async def get_declared_preferences_state(user_id: str) -> dict[str, Any]:
    state = await memory.read_bank_state(user_id, DECLARED_PREFERENCES_BANK)
    if not isinstance(state, dict):
        return _empty_declared_state()
    return state


async def get_memory_controls(user_id: str) -> dict[str, Any]:
    state = await memory.read_bank_state(user_id, MEMORY_CONTROLS_BANK)
    if not isinstance(state, dict):
        return _empty_controls_state()
    return state


async def get_memory_controls_fail_closed(user_id: str) -> tuple[dict[str, Any], bool]:
    """Return ``(controls_state, storage_failed)``.

    When reading control storage fails, callers MUST disable controlled recommendations
    (never falling back to uncontrolled profile reads).
    """
    try:
        controls = await get_memory_controls(user_id)
    except Exception as exc:
        logger.warning(
            "[learner_preferences] memory_controls read failed; disabling controlled recommendations error_type=%s",
            type(exc).__name__,
        )
        return _empty_controls_state(), True
    try:
        from services.concept_identity import get_concept_identity_state

        concept_state = await get_concept_identity_state(user_id)
        if isinstance(concept_state, dict) and concept_state.get("alias_index"):
            controls = {**controls, "_concept_state": concept_state}
    except Exception as exc:
        logger.warning(
            "[learner_preferences] concept_identity read failed error_type=%s",
            type(exc).__name__,
        )
        if controls.get("ignored_weak_points"):
            # Without the alias map an ignored point might resurface under another name.
            return controls, True
    return controls, False


async def get_control_revision(user_id: str) -> int:
    state = await get_memory_controls(user_id)
    try:
        return int(state.get("revision", 0))
    except (TypeError, ValueError):
        return 0


def is_document_personalization_paused(
    controls: dict[str, Any],
    document_id: str | None,
) -> bool:
    if not document_id:
        return False
    paused = controls.get("paused_documents")
    if not isinstance(paused, dict):
        return False
    entry = paused.get(document_id)
    return isinstance(entry, dict) and bool(entry.get("paused"))


def paused_document_ids(controls: dict[str, Any]) -> set[str]:
    paused = controls.get("paused_documents")
    if not isinstance(paused, dict):
        return set()
    return {
        str(doc_id)
        for doc_id, entry in paused.items()
        if isinstance(entry, dict) and bool(entry.get("paused"))
    }


def is_weak_point_ignored(
    controls: dict[str, Any],
    document_id: str | None,
    point: str,
    *,
    concept_state: dict[str, Any] | None = None,
) -> bool:
    ignored = controls.get("ignored_weak_points")
    if not isinstance(ignored, dict) or not point:
        return False
    clean_pt = point.strip()
    if not clean_pt:
        return False
    effective_concepts = (
        concept_state if concept_state is not None else controls.get("_concept_state")
    )
    candidates = {clean_pt}
    if document_id is not None and isinstance(effective_concepts, dict):
        from services.concept_identity import equivalent_point_names

        candidates |= equivalent_point_names(
            effective_concepts,
            document_id=document_id,
            point=clean_pt,
        )
    for candidate in candidates:
        if document_id is not None and _ignored_point_key(document_id, candidate) in ignored:
            return True
        if _ignored_point_key(None, candidate) in ignored:
            return True
    return False


def filter_weak_points_with_controls(
    points: list[str],
    controls: dict[str, Any],
    *,
    document_id: str | None,
    concept_state: dict[str, Any] | None = None,
) -> list[str]:
    if document_id is not None and is_document_personalization_paused(controls, document_id):
        return []
    return [
        pt for pt in points
        if isinstance(pt, str)
        and pt.strip()
        and not is_weak_point_ignored(
            controls, document_id, pt, concept_state=concept_state
        )
    ]


def _extract_active_scope_entries(
    declared_state: dict[str, Any],
    *,
    scope: str,
    document_id: str | None,
    now: datetime,
) -> dict[str, dict[str, Any]]:
    scopes = declared_state.get("scopes")
    if not isinstance(scopes, dict):
        return {}
    raw_scope = scopes.get(_scope_storage_key(scope, document_id))
    if not isinstance(raw_scope, dict):
        return {}
    active: dict[str, dict[str, Any]] = {}
    for key, entry in raw_scope.items():
        if key not in ALLOWED_PREFERENCE_KEYS or not isinstance(entry, dict):
            continue
        if _is_expired(entry.get("expires_at"), now=now):
            continue
        active[key] = copy.deepcopy(entry)
    return active


def _build_effective_preferences_view(
    declared_state: dict[str, Any],
    *,
    controls: dict[str, Any],
    controls_unavailable: bool,
    legacy_prefs: dict[str, Any],
    document_id: str | None,
    now: datetime,
) -> dict[str, Any]:
    """Pure computation of effective preferences from already-read bank states."""
    paused = controls_unavailable or is_document_personalization_paused(controls, document_id)
    global_explicit = _extract_active_scope_entries(
        declared_state, scope="global", document_id=None, now=now
    )
    doc_explicit = (
        _extract_active_scope_entries(
            declared_state, scope="document", document_id=document_id, now=now
        )
        if document_id
        else {}
    )

    doc_signal: dict[str, Any] = {}
    if not paused and document_id:
        sig = (legacy_prefs.get("learning_signals") or {}).get(document_id)
        if isinstance(sig, dict) and sig.get("kind") == "inferred":
            doc_signal = sig

    effective: dict[str, dict[str, Any]] = {}
    for key in sorted(ALLOWED_PREFERENCE_KEYS):
        if key in doc_explicit:
            entry = doc_explicit[key]
            effective[key] = {
                "value": entry["value"],
                "source": "explicit",
                "source_label": _SOURCE_LABELS["explicit"],
                "scope": "document",
                "document_id": document_id,
                "revision": entry.get("revision"),
                "updated_at": entry.get("updated_at"),
                "expires_at": entry.get("expires_at"),
                "effective_reason": f"你在文档 {document_id} 中显式设置了该偏好",
            }
            continue
        if key in global_explicit:
            entry = global_explicit[key]
            effective[key] = {
                "value": entry["value"],
                "source": "explicit",
                "source_label": _SOURCE_LABELS["explicit"],
                "scope": "global",
                "document_id": None,
                "revision": entry.get("revision"),
                "updated_at": entry.get("updated_at"),
                "expires_at": entry.get("expires_at"),
                "effective_reason": "你在全局学习偏好中显式设置了该项",
            }
            continue

        # Inferred signals & legacy preferences are suppressed when document personalization is paused
        if not paused:
            if key == "difficulty" and doc_signal.get("recommended_difficulty") in PREFERENCE_ENUMS["difficulty"]:
                effective[key] = {
                    "value": doc_signal["recommended_difficulty"],
                    "source": "inferred",
                    "source_label": _SOURCE_LABELS["inferred"],
                    "scope": "document",
                    "document_id": document_id,
                    "revision": None,
                    "updated_at": doc_signal.get("updated_at"),
                    "expires_at": None,
                    "effective_reason": "根据近期练习表现推断的建议难度",
                }
                continue
            if key == "question_type" and doc_signal.get("strongest_type") in PREFERENCE_ENUMS["question_type"]:
                effective[key] = {
                    "value": doc_signal["strongest_type"],
                    "source": "inferred",
                    "source_label": _SOURCE_LABELS["inferred"],
                    "scope": "document",
                    "document_id": document_id,
                    "revision": None,
                    "updated_at": doc_signal.get("updated_at"),
                    "expires_at": None,
                    "effective_reason": "根据近期练习正确率推断的优势题型",
                }
                continue
            if key == "explanation_style" and doc_signal.get("needs_explanation"):
                effective[key] = {
                    "value": "step_by_step",
                    "source": "inferred",
                    "source_label": _SOURCE_LABELS["inferred"],
                    "scope": "document",
                    "document_id": document_id,
                    "revision": None,
                    "updated_at": doc_signal.get("updated_at"),
                    "expires_at": None,
                    "effective_reason": "近期反复出错，系统建议先分步讲解再练习",
                }
                continue
            if key == "difficulty" and legacy_prefs.get("preferred_difficulty") in PREFERENCE_ENUMS["difficulty"]:
                effective[key] = {
                    "value": legacy_prefs["preferred_difficulty"],
                    "source": "legacy_unknown",
                    "source_label": _SOURCE_LABELS["legacy_unknown"],
                    "scope": "global",
                    "document_id": None,
                    "revision": None,
                    "updated_at": legacy_prefs.get("last_updated"),
                    "expires_at": None,
                    "effective_reason": "历史偏好记录（来源未标注）",
                }
                continue
            if key == "question_type" and legacy_prefs.get("preferred_type") in PREFERENCE_ENUMS["question_type"]:
                effective[key] = {
                    "value": legacy_prefs["preferred_type"],
                    "source": "legacy_unknown",
                    "source_label": _SOURCE_LABELS["legacy_unknown"],
                    "scope": "global",
                    "document_id": None,
                    "revision": None,
                    "updated_at": legacy_prefs.get("last_updated"),
                    "expires_at": None,
                    "effective_reason": "历史偏好记录（来源未标注）",
                }
                continue

        effective[key] = {
            "value": DEFAULT_PREFERENCES[key],
            "source": "default",
            "source_label": _SOURCE_LABELS["default"],
            "scope": "default",
            "document_id": None,
            "revision": None,
            "updated_at": None,
            "expires_at": None,
            "effective_reason": (
                "已暂停该文档的个性化推荐，使用默认设置"
                if paused
                else "未设置偏好，使用系统默认"
            ),
        }

    prompt_safe_hints: dict[str, str] = {}
    for key in PROMPT_SAFE_PREFERENCE_KEYS:
        item = effective.get(key)
        if item and item["source"] == "explicit" and item.get("value"):
            prompt_safe_hints[key] = str(item["value"])

    return {
        "revision": int(declared_state.get("revision", 0)),
        "control_revision": int(controls.get("revision", 0)),
        "document_id": document_id,
        "personalization_paused": paused,
        "controls_unavailable": controls_unavailable,
        "effective": effective,
        "explicit_global": global_explicit,
        "explicit_document": doc_explicit,
        "prompt_safe_hints": prompt_safe_hints,
    }


async def resolve_effective_preferences(
    user_id: str,
    *,
    document_id: str | None = None,
) -> dict[str, Any]:
    """Shared preference & control resolver used by Quiz, Adapt, Profile Card, Agent tools, and UI."""
    now = _utc_now()
    controls, controls_unavailable = await get_memory_controls_fail_closed(user_id)
    paused = controls_unavailable or is_document_personalization_paused(controls, document_id)

    try:
        declared_state = await get_declared_preferences_state(user_id)
    except Exception as exc:
        logger.warning(
            "[learner_preferences] declared_preferences read failed: error_type=%s",
            type(exc).__name__,
        )
        declared_state = _empty_declared_state()

    legacy_prefs: dict[str, Any] = {}
    if not paused:
        try:
            legacy_prefs = await memory.get_preferences(user_id)
        except Exception as exc:
            logger.warning(
                "[learner_preferences] legacy preferences read failed: error_type=%s",
                type(exc).__name__,
            )
            legacy_prefs = {}

    return _build_effective_preferences_view(
        declared_state,
        controls=controls,
        controls_unavailable=controls_unavailable,
        legacy_prefs=legacy_prefs,
        document_id=document_id,
        now=now,
    )


async def _set_receipt_status(
    user_id: str,
    bank: str,
    *,
    idempotency_key: str,
    status: Literal["pending", "complete"],
    target_revision: int | None = None,
) -> None:
    def _update(current: dict | None) -> tuple[dict, None]:
        if not isinstance(current, dict):
            return current or {}, None
        state = copy.deepcopy(current)
        receipts = dict(state.get("_receipts") or {})
        rec = receipts.get(idempotency_key)
        if not isinstance(rec, dict):
            return state, None
        if target_revision is not None and rec.get("target_revision") not in (
            None,
            target_revision,
        ):
            return state, None
        updated_rec = copy.deepcopy(rec)
        updated_rec["status"] = status
        receipts[idempotency_key] = updated_rec
        state["_receipts"] = receipts
        return state, None

    await memory.mutate_bank_state(user_id, bank, _update)


async def _finalize_bank_receipt_durability(
    user_id: str,
    bank: str,
    *,
    idempotency_key: str | None,
    target_revision: int,
) -> None:
    """Confirm backend durability and persist receipt status='complete' without false success.

    - PostgreSQL mode: store writes are already durable in PG; confirm via
      ``ensure_durable_memory_persistence()`` (snapshot no-op succeeds) before
      marking the receipt ``complete``.
    - Local InMemoryStore mode: stage ``status='complete'`` so a single atomic
      snapshot persists the completed receipt on disk. If snapshot persistence
      fails or is cancelled, revert the receipt back to ``status='pending'``
      inside the per-user critical section before raising.
    """
    if memory.DATABASE_URL:
        await memory.ensure_durable_memory_persistence()
        if idempotency_key:
            await _set_receipt_status(
                user_id,
                bank,
                idempotency_key=idempotency_key,
                status="complete",
                target_revision=target_revision,
            )
        return

    if idempotency_key:
        await _set_receipt_status(
            user_id,
            bank,
            idempotency_key=idempotency_key,
            status="complete",
            target_revision=target_revision,
        )
    try:
        await memory.ensure_durable_memory_persistence()
    except BaseException:
        if idempotency_key:
            try:
                await _set_receipt_status(
                    user_id,
                    bank,
                    idempotency_key=idempotency_key,
                    status="pending",
                    target_revision=target_revision,
                )
            except Exception as revert_exc:
                logger.error(
                    "[learner_preferences] failed to revert receipt status to pending: "
                    "bank=%s error_type=%s",
                    bank,
                    type(revert_exc).__name__,
                )
        raise


async def update_declared_preferences(
    user_id: str,
    *,
    scope: str,
    document_id: str | None,
    expected_revision: int,
    set_preferences: dict[str, Any] | None = None,
    unset_keys: list[str] | None = None,
    expires_at: str | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Apply a validated, CAS-guarded preference patch to ``declared_preferences``."""
    clean_scope, clean_doc = _validate_scope(scope, document_id)
    if isinstance(expected_revision, bool) or not isinstance(expected_revision, int) or expected_revision < 0:
        raise LearnerMemoryValidationError("expected_revision 必须为非负整数")

    validated_set: dict[str, str] = {}
    for key, val in (set_preferences or {}).items():
        validated_set[key] = _validate_preference_value(key, val)

    validated_unset: list[str] = []
    for key in unset_keys or []:
        if key not in ALLOWED_PREFERENCE_KEYS:
            raise LearnerMemoryValidationError(f"不支持清除的偏好项：{key}")
        if key not in validated_unset:
            validated_unset.append(key)

    if not validated_set and not validated_unset:
        raise LearnerMemoryValidationError("至少需要提供 set_preferences 或 unset_keys")

    clean_expires: str | None = None
    if expires_at is not None:
        dt = _parse_iso(expires_at)
        if dt is None:
            raise LearnerMemoryValidationError("expires_at 必须是合法的 ISO-8601 时间戳")
        clean_expires = dt.isoformat()

    digest = _payload_digest(
        {
            "op": "update_declared_preferences",
            "scope": clean_scope,
            "document_id": clean_doc,
            "set_preferences": validated_set,
            "unset_keys": sorted(validated_unset),
            "expires_at": clean_expires,
        }
    )
    scope_key = _scope_storage_key(clean_scope, clean_doc)

    async with memory.track_memory_commit(), _user_mutation_lock(user_id):
        now = _utc_now()
        now_iso = now.isoformat()
        controls, controls_unavailable = await get_memory_controls_fail_closed(user_id)
        paused = controls_unavailable or is_document_personalization_paused(controls, clean_doc)
        legacy_prefs: dict[str, Any] = {}
        if not paused:
            try:
                legacy_prefs = await memory.get_preferences(user_id)
            except Exception as exc:
                logger.warning(
                    "[learner_preferences] legacy preferences read failed: error_type=%s",
                    type(exc).__name__,
                )
                legacy_prefs = {}

        def _mutate(current: dict | None) -> tuple[dict, dict[str, Any]]:
            state = copy.deepcopy(current) if isinstance(current, dict) else _empty_declared_state()
            receipts = dict(state.get("_receipts") or {})
            current_rev = int(state.get("revision", 0))

            if idempotency_key and idempotency_key in receipts:
                rec = copy.deepcopy(receipts[idempotency_key])
                if rec.get("digest") != digest:
                    raise LearnerMemoryConflictError(
                        "idempotency_conflict",
                        "该 Idempotency-Key 已用于不同的偏好修改请求，请生成新 key",
                        current_revision=current_rev,
                    )
                status = rec.get("status", "complete")
                if status == "complete":
                    return state, {
                        "action": "complete",
                        "response": copy.deepcopy(rec["response"]),
                    }
                return state, {
                    "action": "pending",
                    "response": copy.deepcopy(rec["response"]),
                    "target_revision": int(rec.get("target_revision", current_rev)),
                }

            if expected_revision != current_rev:
                raise LearnerMemoryConflictError(
                    "revision_conflict",
                    "偏好版本已变化，请刷新最新偏好后重试",
                    current_revision=current_rev,
                )

            new_rev = current_rev + 1
            scopes = dict(state.get("scopes") or {})
            scope_entries = dict(scopes.get(scope_key) or {})

            for k in validated_unset:
                scope_entries.pop(k, None)
            for k, v in validated_set.items():
                scope_entries[k] = {
                    "scope": clean_scope,
                    "document_id": clean_doc,
                    "key": k,
                    "value": v,
                    "source": "explicit",
                    "revision": new_rev,
                    "updated_at": now_iso,
                    "expires_at": clean_expires,
                }

            if scope_entries:
                scopes[scope_key] = scope_entries
            else:
                scopes.pop(scope_key, None)

            state["revision"] = new_rev
            state["scopes"] = scopes
            state["updated_at"] = now_iso

            resolved_view = _build_effective_preferences_view(
                state,
                controls=controls,
                controls_unavailable=controls_unavailable,
                legacy_prefs=legacy_prefs,
                document_id=clean_doc,
                now=now,
            )
            full_resp = {
                "revision": new_rev,
                "scope": clean_scope,
                "document_id": clean_doc,
                "updated_at": now_iso,
                "active_scope_keys": sorted(scope_entries.keys()),
                "effective": resolved_view["effective"],
                "personalization_paused": resolved_view["personalization_paused"],
            }
            if idempotency_key:
                receipts[idempotency_key] = {
                    "status": "pending",
                    "digest": digest,
                    "target_revision": new_rev,
                    "response": copy.deepcopy(full_resp),
                    "updated_at": now_iso,
                }
                state["_receipts"] = _prune_receipts(receipts)
            return state, {
                "action": "applied",
                "response": full_resp,
                "target_revision": new_rev,
            }

        outcome = await memory.mutate_bank_state(user_id, DECLARED_PREFERENCES_BANK, _mutate)
        response = outcome["response"]
        if outcome["action"] == "complete":
            if "effective" not in response or "personalization_paused" not in response:
                # Backward compatibility for pre-R1 legacy receipts without cached effective view.
                resolved = await resolve_effective_preferences(user_id, document_id=clean_doc)
                return {
                    **response,
                    "effective": resolved["effective"],
                    "personalization_paused": resolved["personalization_paused"],
                }
            return response

        await _finalize_bank_receipt_durability(
            user_id,
            DECLARED_PREFERENCES_BANK,
            idempotency_key=idempotency_key,
            target_revision=outcome["target_revision"],
        )
        return response


async def update_memory_controls(
    user_id: str,
    *,
    expected_revision: int,
    pause_document_id: str | None = None,
    resume_document_id: str | None = None,
    ignore_weak_points: list[dict[str, Any]] | None = None,
    restore_weak_points: list[dict[str, Any]] | None = None,
    clear_explicit_preferences_scope: Literal["global", "document", "all"] | None = None,
    clear_document_id: str | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Apply CAS-guarded memory controls without deleting learning history or forging answers."""
    if isinstance(expected_revision, bool) or not isinstance(expected_revision, int) or expected_revision < 0:
        raise LearnerMemoryValidationError("expected_revision 必须为非负整数")

    clean_pause = pause_document_id.strip() if isinstance(pause_document_id, str) and pause_document_id.strip() else None
    clean_resume = resume_document_id.strip() if isinstance(resume_document_id, str) and resume_document_id.strip() else None
    if clean_pause and clean_resume and clean_pause == clean_resume:
        raise LearnerMemoryValidationError("不能在同一次请求中同时暂停和恢复同一文档")

    def _clean_point_list(raw_list: list[dict[str, Any]] | None) -> list[dict[str, str | None]]:
        out: list[dict[str, str | None]] = []
        for item in raw_list or []:
            if not isinstance(item, dict):
                raise LearnerMemoryValidationError("弱点操作项格式无效")
            pt = item.get("point")
            if not isinstance(pt, str) or not pt.strip():
                raise LearnerMemoryValidationError("弱点名称不能为空")
            doc = item.get("document_id")
            clean_d = doc.strip() if isinstance(doc, str) and doc.strip() else None
            out.append({"document_id": clean_d, "point": pt.strip()})
        return out

    clean_ignore = _clean_point_list(ignore_weak_points)
    clean_restore = _clean_point_list(restore_weak_points)

    if clear_explicit_preferences_scope == "document" and not (
        isinstance(clear_document_id, str) and clear_document_id.strip()
    ):
        raise LearnerMemoryValidationError("清除文档级偏好时必须提供 clear_document_id")
    clean_clear_doc = (
        clear_document_id.strip()
        if isinstance(clear_document_id, str) and clear_document_id.strip()
        else None
    )

    if not any(
        [
            clean_pause,
            clean_resume,
            clean_ignore,
            clean_restore,
            clear_explicit_preferences_scope,
        ]
    ):
        raise LearnerMemoryValidationError("未提供任何有效的记忆控制操作")

    digest = _payload_digest(
        {
            "op": "update_memory_controls",
            "pause_document_id": clean_pause,
            "resume_document_id": clean_resume,
            "ignore_weak_points": clean_ignore,
            "restore_weak_points": clean_restore,
            "clear_explicit_preferences_scope": clear_explicit_preferences_scope,
            "clear_document_id": clean_clear_doc,
        }
    )
    async with memory.track_memory_commit() as commit_token, _user_mutation_lock(user_id):
        now_iso = _utc_now_iso()
        captured_declared_revision: int | None = None
        if clear_explicit_preferences_scope is not None:
            declared_snapshot = await get_declared_preferences_state(user_id)
            captured_declared_revision = int(declared_snapshot.get("revision", 0))

        restore_keys = set()
        if clean_restore:
            from services.concept_identity import equivalent_point_names, get_concept_identity_state

            concept_state = await get_concept_identity_state(user_id)
            for item in clean_restore:
                names = equivalent_point_names(
                    concept_state, document_id=item["document_id"], point=str(item["point"])
                )
                restore_keys.update(_ignored_point_key(item["document_id"], name) for name in names)

        def _mutate_controls(current: dict | None) -> tuple[dict, dict[str, Any]]:
            state = copy.deepcopy(current) if isinstance(current, dict) else _empty_controls_state()
            receipts = dict(state.get("_receipts") or {})
            current_rev = int(state.get("revision", 0))

            if idempotency_key and idempotency_key in receipts:
                rec = copy.deepcopy(receipts[idempotency_key])
                if rec.get("digest") != digest:
                    raise LearnerMemoryConflictError(
                        "idempotency_conflict",
                        "该 Idempotency-Key 已用于不同的控制修改请求，请生成新 key",
                        current_revision=current_rev,
                    )
                status = rec.get("status", "complete")
                if status == "complete":
                    return state, {
                        "action": "complete",
                        "response": copy.deepcopy(rec["response"]),
                    }
                return state, {
                    "action": "pending",
                    "response": copy.deepcopy(rec["response"]),
                    "target_revision": int(rec.get("target_revision", current_rev)),
                    "clear_task": copy.deepcopy(rec.get("clear_task")),
                }

            if expected_revision != current_rev:
                raise LearnerMemoryConflictError(
                    "revision_conflict",
                    "记忆控制版本已变化，请刷新后重试",
                    current_revision=current_rev,
                )

            new_rev = current_rev + 1
            paused_docs = dict(state.get("paused_documents") or {})
            ignored_pts = dict(state.get("ignored_weak_points") or {})

            if clean_pause:
                paused_docs[clean_pause] = {
                    "paused": True,
                    "updated_at": now_iso,
                    "reason": "user_paused",
                }
            if clean_resume:
                paused_docs.pop(clean_resume, None)

            # An explicit ignore in the same request takes priority over an alias restore.
            for key in restore_keys:
                ignored_pts.pop(key, None)
            for item in clean_ignore:
                k = _ignored_point_key(item["document_id"], str(item["point"]))
                ignored_pts[k] = {
                    "document_id": item["document_id"],
                    "point": item["point"],
                    "ignored_at": now_iso,
                    "source": "user_action",
                    "reason": "user_ignored",
                }

            state["revision"] = new_rev
            state["paused_documents"] = paused_docs
            state["ignored_weak_points"] = ignored_pts
            state["updated_at"] = now_iso

            resp = {
                "revision": new_rev,
                "control_revision": new_rev,
                "paused_documents": sorted(paused_docs.keys()),
                "ignored_weak_points": sorted(
                    ignored_pts.values(),
                    key=lambda x: (str(x.get("document_id") or ""), str(x.get("point") or "")),
                ),
                "learning_data_retained": True,
                "updated_at": now_iso,
            }
            clear_task = (
                {
                    "scope": clear_explicit_preferences_scope,
                    "document_id": clean_clear_doc,
                    "target_declared_revision": int(captured_declared_revision or 0),
                    "completed": False,
                    "clear_token": idempotency_key or f"ctrl:{new_rev}:{now_iso}",
                }
                if clear_explicit_preferences_scope is not None
                else None
            )
            if idempotency_key:
                receipts[idempotency_key] = {
                    "status": "pending",
                    "digest": digest,
                    "target_revision": new_rev,
                    "response": copy.deepcopy(resp),
                    "clear_task": copy.deepcopy(clear_task),
                    "updated_at": now_iso,
                }
                state["_receipts"] = _prune_receipts(receipts)
            return state, {
                "action": "applied",
                "response": resp,
                "target_revision": new_rev,
                "clear_task": clear_task,
            }

        outcome = await memory.mutate_bank_state(user_id, MEMORY_CONTROLS_BANK, _mutate_controls)
        response = outcome["response"]
        if outcome["action"] == "complete":
            return response

        clear_task = outcome.get("clear_task")
        if isinstance(clear_task, dict) and not clear_task.get("completed"):
            clear_scope = clear_task["scope"]
            clear_doc = clear_task.get("document_id")
            target_pref_rev = int(clear_task.get("target_declared_revision") or 0)
            clear_token = str(clear_task.get("clear_token") or idempotency_key or "")

            def _clear_declared(current: dict | None) -> tuple[dict, bool]:
                dstate = copy.deepcopy(current) if isinstance(current, dict) else _empty_declared_state()
                applied_clears = dict(dstate.get("_applied_clears") or {})
                if clear_token and clear_token in applied_clears:
                    return dstate, False

                scopes = dict(dstate.get("scopes") or {})
                if clear_scope == "all":
                    target_scope_keys = list(scopes.keys())
                elif clear_scope == "global":
                    gk = _scope_storage_key("global", None)
                    target_scope_keys = [gk] if gk in scopes else []
                elif clear_scope == "document" and clear_doc:
                    dk = _scope_storage_key("document", clear_doc)
                    target_scope_keys = [dk] if dk in scopes else []
                else:
                    target_scope_keys = []

                removed_any = False
                for sk in target_scope_keys:
                    raw_entries = scopes.get(sk)
                    if not isinstance(raw_entries, dict):
                        continue
                    kept_entries: dict[str, Any] = {}
                    for pref_key, entry in raw_entries.items():
                        entry_rev = (
                            int(entry.get("revision") or 0)
                            if isinstance(entry, dict)
                            else 0
                        )
                        if entry_rev <= target_pref_rev:
                            removed_any = True
                        else:
                            kept_entries[pref_key] = entry
                    if kept_entries:
                        scopes[sk] = kept_entries
                    else:
                        scopes.pop(sk, None)

                dstate["scopes"] = scopes
                if removed_any:
                    dstate["revision"] = int(dstate.get("revision", 0)) + 1
                    dstate["updated_at"] = now_iso
                if clear_token:
                    applied_clears[clear_token] = {
                        "scope": clear_scope,
                        "document_id": clear_doc,
                        "target_declared_revision": target_pref_rev,
                        "removed_any": removed_any,
                        "updated_at": now_iso,
                    }
                    dstate["_applied_clears"] = _prune_receipts(applied_clears)
                return dstate, removed_any

            memory._mark_memory_commit_mutating(commit_token, True)
            try:
                await memory.mutate_bank_state(user_id, DECLARED_PREFERENCES_BANK, _clear_declared)
                if idempotency_key:
                    def _mark_clear_done(current: dict | None) -> tuple[dict, None]:
                        if not isinstance(current, dict):
                            return current or {}, None
                        state = copy.deepcopy(current)
                        receipts = dict(state.get("_receipts") or {})
                        rec = receipts.get(idempotency_key)
                        if not isinstance(rec, dict):
                            return state, None
                        updated_rec = copy.deepcopy(rec)
                        task = dict(updated_rec.get("clear_task") or {})
                        task["completed"] = True
                        updated_rec["clear_task"] = task
                        receipts[idempotency_key] = updated_rec
                        state["_receipts"] = receipts
                        return state, None

                    await memory.mutate_bank_state(user_id, MEMORY_CONTROLS_BANK, _mark_clear_done)
            finally:
                memory._mark_memory_commit_mutating(commit_token, False)

        await _finalize_bank_receipt_durability(
            user_id,
            MEMORY_CONTROLS_BANK,
            idempotency_key=idempotency_key,
            target_revision=outcome["target_revision"],
        )
        return response


async def build_memory_overview(
    user_id: str,
    *,
    document_id: str | None = None,
) -> dict[str, Any]:
    """Build bounded, inspectable memory explanation & control view (no raw answer export)."""
    from services.srs import _REVIEW_BANK

    pref_view = await resolve_effective_preferences(user_id, document_id=document_id)
    controls, controls_unavailable = await get_memory_controls_fail_closed(user_id)
    paused = controls_unavailable or is_document_personalization_paused(controls, document_id)

    try:
        raw_weak_entries = (
            await memory.get_scoped_weak_point_entries(
                user_id,
                document_id=document_id,
                global_only=False,
            )
            or []
        )
    except Exception:
        raw_weak_entries = []

    try:
        all_errors = await memory.list_errors(user_id, document_id=document_id, limit=200)
        unresolved_errors = [e for e in all_errors if isinstance(e, dict) and not e.get("resolved")]
    except Exception:
        unresolved_errors = []

    try:
        session_count = await memory.get_user_session_count(user_id, document_id=document_id)
    except Exception:
        session_count = 0

    try:
        review_state = await memory.read_bank_state(user_id, _REVIEW_BANK) or {}
    except Exception:
        review_state = {}
    review_items = review_state.get("items") if isinstance(review_state.get("items"), dict) else {}

    # Aggregate bounded per-point stats (NEVER exporting user_answer / raw question text!)
    error_counts: dict[tuple[str | None, str], int] = {}
    error_last_seen: dict[tuple[str | None, str], str] = {}
    for err in unresolved_errors:
        if not isinstance(err, dict):
            continue
        gap = (err.get("knowledge_gap") or "").strip()
        if not gap:
            continue
        doc = err.get("document_id")
        if document_id is not None and doc not in (document_id, None):
            continue
        k = (doc, gap)
        error_counts[k] = error_counts.get(k, 0) + 1
        ts = str(err.get("timestamp") or "")
        if ts > error_last_seen.get(k, ""):
            error_last_seen[k] = ts

    due_by_point: dict[tuple[str | None, str], str] = {}
    for item in review_items.values():
        if not isinstance(item, dict):
            continue
        pt = (item.get("point") or "").strip()
        if not pt:
            continue
        doc = item.get("document_id")
        if document_id is not None and doc not in (document_id, None):
            continue
        due_on = str(item.get("due") or "")
        k = (doc, pt)
        if due_on and (k not in due_by_point or due_on < due_by_point[k]):
            due_by_point[k] = due_on

    weak_rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[str | None, str]] = set()
    for entry in raw_weak_entries:
        if not isinstance(entry, dict):
            continue
        pt = (entry.get("point") or "").strip()
        if not pt:
            continue
        doc = entry.get("document_id") if "document_id" in entry else document_id
        if document_id is not None and doc not in (document_id, None):
            continue
        k = (doc, pt)
        if k in seen_keys:
            continue
        seen_keys.add(k)
        ignored = is_weak_point_ignored(controls, doc, pt)
        raw_status = str(entry.get("status") or "active")
        status = "ignored" if ignored else raw_status
        next_due = due_by_point.get(k)
        err_cnt = max(int(entry.get("occurrences", 1) or 1), error_counts.get(k, 0))
        last_seen = str(entry.get("last_seen") or error_last_seen.get(k) or "") or None

        if paused:
            rec_reason = "当前文档已暂停个性化推荐，该知识点暂不参与出题与复习推荐"
        elif ignored:
            rec_reason = "你已手动忽略该弱点（保留原学习历史，恢复前不再推荐）"
        elif raw_status == "resolved":
            rec_reason = "已在后续练习中解决"
        elif next_due:
            rec_reason = f"存在 {err_cnt} 次历史薄弱记录，计划于 {next_due} 到期复习"
        else:
            rec_reason = f"近期练习中出现 {err_cnt} 次薄弱记录"

        weak_rows.append(
            {
                "point": pt[:200],
                "document_id": doc,
                "error_count": err_cnt,
                "last_seen": last_seen,
                "status": status,
                "next_due": next_due,
                "recommendation_reason": rec_reason,
            }
        )

    # Also include ignored points that may no longer be in top-20 raw_weak_entries
    for ig in (controls.get("ignored_weak_points") or {}).values():
        if not isinstance(ig, dict):
            continue
        pt = str(ig.get("point") or "").strip()
        doc = ig.get("document_id")
        if not pt:
            continue
        if document_id is not None and doc not in (document_id, None):
            continue
        k = (doc, pt)
        if k in seen_keys:
            continue
        seen_keys.add(k)
        weak_rows.append(
            {
                "point": pt[:200],
                "document_id": doc,
                "error_count": error_counts.get(k, 0),
                "last_seen": error_last_seen.get(k),
                "status": "ignored",
                "next_due": due_by_point.get(k),
                "recommendation_reason": "你已手动忽略该弱点（保留原学习历史，恢复前不再推荐）",
            }
        )

    weak_rows = weak_rows[:20]
    active_cnt = sum(1 for row in weak_rows if row["status"] == "active")
    ignored_cnt = sum(1 for row in weak_rows if row["status"] == "ignored")

    return {
        "user_id": user_id,
        "document_id": document_id,
        "personalization_paused": paused,
        "controls_unavailable": controls_unavailable,
        "control_revision": int(controls.get("revision", 0)),
        "preference_revision": pref_view["revision"],
        "learning_data_retained": True,
        "preferences": pref_view["effective"],
        "weak_points": weak_rows,
        "paused_documents": sorted(paused_document_ids(controls)),
        "ignored_weak_points": sorted(
            (controls.get("ignored_weak_points") or {}).values(),
            key=lambda x: (str(x.get("document_id") or ""), str(x.get("point") or "")),
        )[:50],
        "sources_summary": {
            "session_count": session_count,
            "unresolved_error_count": len(unresolved_errors),
            "active_weak_count": active_cnt,
            "ignored_weak_count": ignored_cnt,
        },
    }
