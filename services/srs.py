"""
与现有记忆的衔接：复习项必须来自已核实的作答证据（答错或服务端证明考查了目标点）；
存储用 memory Store 的 review_schedule bank（key='current'），全程纯规则、零 LLM。
"""
from __future__ import annotations

import copy
import difflib
import hashlib
import json
import re
from datetime import date, timedelta
from typing import Any, Literal

from models.grader import GradingReport
from models.quiz import Question
from models.session import QuestionProvenanceSidecar, variant_attestation_matches
from services.memory import (
    mutate_bank_state,
    persist_memory_snapshot,
    read_bank_state,
)

_REVIEW_BANK = "review_schedule"
_DEFAULT_EF = 2.5
_MIN_EF = 1.3
# 答错（含复习又错）的质量分：<3 触发 SM-2 重置
_QUALITY_WRONG = 2

REVIEW_RULE_VERSION = 1
_SCHEDULE_KEY_VERSION = 2
DUE_TARGET_ID_PATTERN = r"^due_[0-9a-f]{32}$"
_DUE_TARGET_ID_RE = re.compile(DUE_TARGET_ID_PATTERN)
_VARIANT_KEY_RE = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]+", re.IGNORECASE)


def due_target_id(schedule_key: str) -> str:
    """Stable server-issued identifier for one review_schedule entry."""
    digest = hashlib.sha256(schedule_key.encode("utf-8")).hexdigest()[:32]
    return f"due_{digest}"


def _today() -> date:
    from services import memory as memory_service

    return _parse_iso_date(memory_service._now_iso())


def sm2_update(state: dict, quality: int) -> dict:
    """SM-2 核心：根据复习质量 quality(0-5) 更新 {n, ef, interval}。纯函数、可单测。

    quality<3（没答上来）→ 复习次数清零、间隔回到 1 天（近期反复出现）；
    quality>=3（答上来了）→ 间隔按 n 推进（1 → 6 → interval*ef），难度因子 ef 同步微调。
    """
    ef = state.get("ef", _DEFAULT_EF)
    n = state.get("n", 0)
    interval = state.get("interval", 0)
    quality = max(0, min(5, int(quality)))

    if quality < 3:
        n = 0
        interval = 1
    else:
        if n == 0:
            interval = 1
        elif n == 1:
            interval = 6
        else:
            interval = max(1, round(interval * ef))
        n += 1
    # ef 更新（SM-2 标准公式），下限 1.3 防间隔塌缩
    ef = ef + (0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02))
    ef = max(_MIN_EF, round(ef, 3))
    return {"n": n, "ef": ef, "interval": interval}


def _quality_correct(score: float | None = None) -> int:
    """答对时的质量分：默认 4，整体表现很好（>=0.85）给 5。"""
    if score is None:
        return 4
    return 5 if score >= 0.85 else 4


def _key(document_id: str | None, point: str) -> str:
    """Legacy composite key retained only for backward-compatible update_after_session."""
    return f"{document_id or '_'}::{point}"


def encode_schedule_key(
    document_id: str | None,
    point: str,
    *,
    kind: Literal["concept", "error"] = "concept",
    source_error_id: str | None = None,
) -> str:
    """Collision-free versioned tuple key encoded as canonical JSON array."""
    if kind == "error":
        if not source_error_id:
            raise ValueError("error schedule key requires source_error_id")
        return json.dumps(
            ["srs", _SCHEDULE_KEY_VERSION, "error", document_id, source_error_id],
            ensure_ascii=False,
            separators=(",", ":"),
        )
    return json.dumps(
        ["srs", _SCHEDULE_KEY_VERSION, "concept", document_id, point],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def is_low_confidence_stem_fallback(gap: str | None, question_text: str | None) -> bool:
    """Detect the 40-char question-stem truncation fallback used by objective auto-grading."""
    clean_gap = (gap or "").strip()
    stem = (question_text or "").strip()
    if not clean_gap or not stem:
        return False
    return len(stem) > 40 and clean_gap == stem[:40].strip()


def variant_question_key(question_text: str) -> str:
    """Stable punctuation-insensitive key used to deduplicate variant evidence."""
    return "".join(_VARIANT_KEY_RE.findall((question_text or "").casefold()))


def variant_evidence_id(document_id: str, question_text: str) -> str:
    canonical = json.dumps(
        [document_id, variant_question_key(question_text)],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def variant_questions_near_duplicate(left: str, right: str) -> bool:
    """Compare normalized stems without deciding whether their evidence scopes match."""
    left_key = variant_question_key(left)
    right_key = variant_question_key(right)
    if not left_key or not right_key:
        return True
    if left_key == right_key:
        return True
    shorter, longer = sorted((left_key, right_key), key=len)
    if len(shorter) >= 6 and shorter in longer and len(shorter) / len(longer) >= 0.55:
        return True
    return (
        difflib.SequenceMatcher(a=left_key, b=right_key, autojunk=False).ratio()
        >= 0.78
    )


def variant_observations_match(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    concept_state: dict[str, Any] | None = None,
) -> bool:
    """Match near-duplicate variants only inside one document and evidence scope."""
    document_id = left.get("document_id")
    if not document_id or document_id != right.get("document_id"):
        return False

    left_source = str(left.get("variant_source_error_id") or "")
    right_source = str(right.get("variant_source_error_id") or "")
    same_source = bool(left_source and right_source and left_source == right_source)

    left_point = str(left.get("point") or "").strip()
    right_point = str(right.get("point") or "").strip()
    same_point = False
    if left_point and right_point:
        if concept_state is not None:
            from services.concept_identity import resolve_confirmed_point

            left_identity = resolve_confirmed_point(
                concept_state,
                document_id=str(document_id),
                point=left_point,
            )
            right_identity = resolve_confirmed_point(
                concept_state,
                document_id=str(document_id),
                point=right_point,
            )
            if left_identity[0] is not None or right_identity[0] is not None:
                same_point = (
                    left_identity[0] is not None
                    and left_identity[0] == right_identity[0]
                )
            else:
                same_point = (
                    " ".join(left_point.casefold().split())
                    == " ".join(right_point.casefold().split())
                )
        else:
            same_point = (
                " ".join(left_point.casefold().split())
                == " ".join(right_point.casefold().split())
            )

    if not (same_source or same_point):
        return False
    return variant_questions_near_duplicate(
        str(left.get("variant_question_key") or ""),
        str(right.get("variant_question_key") or ""),
    )


def _parse_iso_date(raw: str | None) -> date:
    if isinstance(raw, str) and len(raw) >= 10:
        try:
            return date.fromisoformat(raw[:10])
        except ValueError:
            pass
    return date.today()


def build_session_review_observations(
    *,
    user_id: str,
    document_id: str,
    session_origin: Literal["standard", "wrong_question"],
    report: GradingReport,
    questions: list[Question] | None,
    question_provenance: QuestionProvenanceSidecar | None,
    verified_errors_by_id: dict[str, dict[str, Any]],
    observed_at: str,
    review_date: str | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Pure function producing per-point SRS observations from verified session evidence.

    Separates generation hints (prompt / due / weak_points) from proven tested evidence:
      - Standard wrong answer with usable gap -> register/reset (40-char stem fallback
        keyed by original error_id so distinct same-prefix questions do not collide).
      - Server wrong-question repractice with verified same-subject/same-doc source error
        -> uses original error point (correct advances, wrong resets, different feedback
        never creates a duplicate schedule entry).
      - Standard correct answer -> advances ONLY when backed by a verified server-side
        ``concept_target`` provenance mapping.
      - Unproved hints, skipped/ungraded items, invalid/expired mappings -> ignored and
        counted in ``unprovable_count``.
      - Multiple graded questions mapping to the same target in one session collapse into
        one observation: any wrong => wrong; all graded correct => passed.
    """
    business_date = (
        review_date
        if isinstance(review_date, str) and len(review_date) == 10
        else _parse_iso_date(observed_at).isoformat()
    )
    unprovable_count = 0

    prov_by_index: dict[int, Any] = {}
    if question_provenance is not None:
        if (
            question_provenance.subject == user_id
            and question_provenance.document_id == document_id
            and question_provenance.origin == session_origin
        ):
            for entry in question_provenance.entries:
                prov_by_index[entry.question_index] = entry
        else:
            unprovable_count += max(1, len(question_provenance.entries))

    # Aggregate outcomes per canonical schedule key within this session.
    grouped: dict[str, dict[str, Any]] = {}

    def record_target(
        *,
        schedule_key: str,
        kind: Literal["concept", "error"],
        point: str,
        source_error_id: str | None,
        question_index: int,
        is_correct: bool,
        evidence_kind: Literal["original", "variant"] = "original",
        variant_source_error_id: str | None = None,
        variant_question: str | None = None,
    ) -> None:
        bucket = grouped.get(schedule_key)
        if bucket is None:
            grouped[schedule_key] = {
                "schedule_key": schedule_key,
                "kind": kind,
                "point": point,
                "document_id": document_id,
                "source_error_id": source_error_id,
                "min_question_index": question_index,
                "all_correct": bool(is_correct),
                "has_wrong": not bool(is_correct),
                "evidence_kind": evidence_kind,
            }
            if evidence_kind == "variant" and variant_question:
                grouped[schedule_key].update(
                    {
                        "variant_source_error_id": variant_source_error_id,
                        "variant_question_key": variant_question_key(variant_question),
                        "variant_evidence_id": variant_evidence_id(
                            document_id, variant_question
                        ),
                    }
                )
        else:
            bucket["min_question_index"] = min(bucket["min_question_index"], question_index)
            bucket["all_correct"] = bucket["all_correct"] and bool(is_correct)
            bucket["has_wrong"] = bucket["has_wrong"] or (not bool(is_correct))

    for grade in sorted(report.grades, key=lambda item: item.index):
        if grade.is_correct is None:
            # Pending AI grading or skipped -> never advance or reset.
            continue
        question = (
            questions[grade.index]
            if questions is not None and 0 <= grade.index < len(questions)
            else None
        )
        prov = prov_by_index.get(grade.index)

        if session_origin == "wrong_question":
            if (
                prov is None
                or prov.kind not in {"wrong_question", "variant_review"}
                or not prov.source_error_id
            ):
                unprovable_count += 1
                continue
            error_id = prov.source_error_id
            err = verified_errors_by_id.get(error_id)
            if err is None or err.get("document_id") != document_id:
                unprovable_count += 1
                continue
            orig_gap = (err.get("knowledge_gap") or "").strip()
            orig_stem = (err.get("question") or "").strip()
            if prov.kind == "variant_review":
                target_point = (prov.target_point or "").strip()
                normalized_target = " ".join(target_point.casefold().split())
                normalized_stem_fallback = " ".join(
                    orig_stem[:40].casefold().split()
                )
                if (
                    not target_point
                    or question is None
                    or not variant_attestation_matches(prov, question)
                    or is_low_confidence_stem_fallback(target_point, orig_stem)
                    or normalized_target == normalized_stem_fallback
                ):
                    unprovable_count += 1
                    continue
                schedule_key = encode_schedule_key(
                    document_id, target_point, kind="concept"
                )
                record_target(
                    schedule_key=schedule_key,
                    kind="concept",
                    point=target_point,
                    source_error_id=None,
                    question_index=grade.index,
                    is_correct=bool(grade.is_correct),
                    evidence_kind="variant",
                    variant_source_error_id=error_id,
                    variant_question=question.question,
                )
                continue
            if orig_gap and not is_low_confidence_stem_fallback(orig_gap, orig_stem):
                schedule_key = encode_schedule_key(document_id, orig_gap, kind="concept")
                record_target(
                    schedule_key=schedule_key,
                    kind="concept",
                    point=orig_gap,
                    source_error_id=None,
                    question_index=grade.index,
                    is_correct=bool(grade.is_correct),
                )
            else:
                display_point = orig_gap or orig_stem[:40].strip()
                if not display_point:
                    unprovable_count += 1
                    continue
                schedule_key = encode_schedule_key(
                    document_id,
                    display_point,
                    kind="error",
                    source_error_id=error_id,
                )
                record_target(
                    schedule_key=schedule_key,
                    kind="error",
                    point=display_point,
                    source_error_id=error_id,
                    question_index=grade.index,
                    is_correct=bool(grade.is_correct),
                )
            continue

        # Standard session (Quiz, Adaptive, Tutor)
        if prov is not None and prov.kind == "concept_target" and prov.target_point:
            target_point = prov.target_point.strip()
            if target_point:
                schedule_key = encode_schedule_key(document_id, target_point, kind="concept")
                record_target(
                    schedule_key=schedule_key,
                    kind="concept",
                    point=target_point,
                    source_error_id=None,
                    question_index=grade.index,
                    is_correct=bool(grade.is_correct),
                )
                continue

        if grade.is_correct:
            # Standard correct answer without verified server concept_target -> do not infer.
            continue

        gap = (grade.knowledge_gap or "").strip()
        if not gap:
            continue
        stem = (question.question if question is not None else grade.question) or ""
        if is_low_confidence_stem_fallback(gap, stem):
            error_id = f"{report.session_id}:{grade.index}"
            schedule_key = encode_schedule_key(
                document_id,
                gap,
                kind="error",
                source_error_id=error_id,
            )
            record_target(
                schedule_key=schedule_key,
                kind="error",
                point=gap,
                source_error_id=error_id,
                question_index=grade.index,
                is_correct=False,
            )
        else:
            schedule_key = encode_schedule_key(document_id, gap, kind="concept")
            record_target(
                schedule_key=schedule_key,
                kind="concept",
                point=gap,
                source_error_id=None,
                question_index=grade.index,
                is_correct=False,
            )

    observations: list[dict[str, Any]] = []
    for bucket in sorted(
        grouped.values(),
        key=lambda item: (item["min_question_index"], item["schedule_key"]),
    ):
        passed = bool(bucket["all_correct"] and not bucket["has_wrong"])
        quality = _quality_correct(report.score) if passed else _QUALITY_WRONG
        observation = {
                "schedule_key": bucket["schedule_key"],
                "kind": bucket["kind"],
                "point": bucket["point"],
                "document_id": bucket["document_id"],
                "source_error_id": bucket["source_error_id"],
                "session_id": report.session_id,
                "rule_version": REVIEW_RULE_VERSION,
                "observed_at": observed_at,
                "review_date": business_date,
                "min_question_index": bucket["min_question_index"],
                "passed": passed,
                "quality": quality,
                "evidence_kind": bucket["evidence_kind"],
            }
        if bucket["evidence_kind"] == "variant":
            observation.update(
                {
                    "variant_source_error_id": bucket["variant_source_error_id"],
                    "variant_question_key": bucket["variant_question_key"],
                    "variant_evidence_id": bucket["variant_evidence_id"],
                }
            )
        observations.append(observation)
    return observations, unprovable_count


def recompute_schedule_item(
    baseline: dict[str, Any] | None,
    observations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Pure deterministic replay of one point's SM-2 schedule from its pre-upgrade baseline."""
    cur: dict[str, Any] = (
        {
            "n": baseline.get("n", 0),
            "ef": baseline.get("ef", _DEFAULT_EF),
            "interval": baseline.get("interval", 0),
        }
        if isinstance(baseline, dict)
        else {"n": 0, "ef": _DEFAULT_EF, "interval": 0}
    )
    ordered = sorted(
        observations,
        key=lambda obs: (
            str(obs.get("observed_at") or ""),
            str(obs.get("session_id") or ""),
            int(obs.get("min_question_index", 0)),
        ),
    )
    last_item: dict[str, Any] | None = copy.deepcopy(baseline) if isinstance(baseline, dict) else None
    for obs in ordered:
        upd = sm2_update(cur, int(obs["quality"]))
        cur = upd
        review_day = _parse_iso_date(obs.get("review_date") or obs.get("observed_at"))
        last_item = {
            **upd,
            "point": obs["point"],
            "document_id": obs.get("document_id"),
            "due": (review_day + timedelta(days=upd["interval"])).isoformat(),
            "last": review_day.isoformat(),
            "rule_version": int(obs.get("rule_version", REVIEW_RULE_VERSION)),
        }
        if obs.get("source_error_id") is not None:
            last_item["source_error_id"] = obs["source_error_id"]
    if last_item is None:
        raise ValueError("recompute_schedule_item requires a baseline or at least one observation")
    return last_item


def _find_legacy_matching_keys(
    items: dict[str, dict[str, Any]],
    *,
    v2_key: str,
    document_id: str | None,
    point: str,
    kind: str,
) -> list[str]:
    """Locate pre-Stage-C legacy entries by inspecting stored record fields (never key splitting)."""
    if kind != "concept":
        return []
    matched: list[str] = []
    for existing_key, entry in items.items():
        if existing_key == v2_key or not isinstance(entry, dict):
            continue
        if (
            entry.get("document_id") == document_id
            and entry.get("point") == point
            and entry.get("source_error_id") is None
        ):
            matched.append(existing_key)
    return matched


async def apply_session_review_observations(
    user_id: str,
    session_id: str,
    observations: list[dict[str, Any]],
    *,
    persist: bool = False,
) -> dict[str, Any] | None:
    """Atomically apply one session's verified review observations to ``review_schedule``.

    Uses a single ``mutate_bank_state`` critical section (never nested inside another
    user PG lock). Only recomputes points touched by ``observations`` so out-of-order
    delivery never disturbs unrelated points.
    """
    if not observations:
        return None

    def update_schedule(current: dict | None) -> tuple[dict, dict]:
        state = copy.deepcopy(current) if isinstance(current, dict) else {"items": {}}
        applied_sessions = list(state.get("_applied_sessions") or [])
        if session_id in applied_sessions:
            return state, state

        items: dict[str, dict[str, Any]] = dict(state.get("items") or {})
        baselines: dict[str, Any] = dict(state.get("_baselines") or {})
        obs_by_key: dict[str, dict[str, dict[str, Any]]] = copy.deepcopy(
            state.get("_observations") or {}
        )
        has_variant_observation = any(
            obs.get("evidence_kind") == "variant" for obs in observations
        )
        historical_variants = (
            [
                existing
                for point_observations in obs_by_key.values()
                if isinstance(point_observations, dict)
                for existing in point_observations.values()
                if isinstance(existing, dict)
                and existing.get("evidence_kind") == "variant"
                and existing.get("variant_question_key")
            ]
            if has_variant_observation
            else []
        )

        latest_date = str(state.get("last_updated") or "")
        for obs in observations:
            if (
                obs.get("evidence_kind") == "variant"
                and any(
                    variant_observations_match(existing, obs)
                    for existing in historical_variants
                )
            ):
                continue
            v2_key = str(obs["schedule_key"])
            if v2_key not in baselines:
                legacy_keys = _find_legacy_matching_keys(
                    items,
                    v2_key=v2_key,
                    document_id=obs.get("document_id"),
                    point=str(obs["point"]),
                    kind=str(obs.get("kind", "concept")),
                )
                if legacy_keys:
                    # Capture pre-upgrade legacy item as baseline and retire legacy key.
                    legacy_baseline = copy.deepcopy(items[legacy_keys[0]])
                    baselines[v2_key] = legacy_baseline
                    for legacy_key in legacy_keys:
                        items.pop(legacy_key, None)
                elif v2_key in items:
                    baselines[v2_key] = copy.deepcopy(items[v2_key])
                else:
                    baselines[v2_key] = None

            point_obs = obs_by_key.setdefault(v2_key, {})
            point_obs[session_id] = copy.deepcopy(obs)
            if obs.get("evidence_kind") == "variant":
                historical_variants.append(obs)
            items[v2_key] = recompute_schedule_item(
                baselines[v2_key],
                list(point_obs.values()),
            )
            obs_date = str(obs.get("review_date") or "")
            if obs_date > latest_date:
                latest_date = obs_date

        applied_sessions.append(session_id)
        state["items"] = items
        state["_baselines"] = baselines
        state["_observations"] = obs_by_key
        state["_applied_sessions"] = applied_sessions
        if latest_date:
            state["last_updated"] = latest_date
        return state, state

    updated = await mutate_bank_state(user_id, _REVIEW_BANK, update_schedule)
    if persist:
        await persist_memory_snapshot()
    return updated


async def get_variant_review_history(user_id: str) -> list[dict[str, Any]]:
    """Return durable, attested variant observations for generation-time deduplication."""
    state = await read_bank_state(user_id, _REVIEW_BANK) or {}
    observations_by_key = state.get("_observations")
    if not isinstance(observations_by_key, dict):
        return []
    return [
        copy.deepcopy(observation)
        for point_observations in observations_by_key.values()
        if isinstance(point_observations, dict)
        for observation in point_observations.values()
        if isinstance(observation, dict)
        and observation.get("evidence_kind") == "variant"
        and observation.get("variant_evidence_id")
        and observation.get("variant_question_key")
    ]


def _apply(items: dict, document_id: str | None, point: str, quality: int, today: date) -> None:
    """对单个知识点跑一次 SM-2 并写回 items（带 due / last 时间戳）。"""
    k = _key(document_id, point)
    cur = items.get(k, {"n": 0, "ef": _DEFAULT_EF, "interval": 0})
    upd = sm2_update(cur, quality)
    items[k] = {
        **upd,
        "point": point,
        "document_id": document_id,
        "due": (today + timedelta(days=upd["interval"])).isoformat(),
        "last": today.isoformat(),
    }


def _effective_schedule_items(
    review_state: dict[str, Any] | None,
    concept_state: dict[str, Any] | None,
) -> list[tuple[str, dict[str, Any]]]:
    """Return effective schedule entries, replaying SM-2 across confirmed same-document aliases.

    Raw ``items``, ``_baselines``, and ``_observations`` are never mutated so removing or
    splitting an alias immediately restores the exact independent schedules.
    """
    state = review_state if isinstance(review_state, dict) else {}
    items = state.get("items") or {}
    if not isinstance(items, dict) or not items:
        return []
    if not isinstance(concept_state, dict) or not concept_state.get("alias_index"):
        return [
            (str(k), it)
            for k, it in items.items()
            if isinstance(it, dict)
        ]

    from services.concept_identity import resolve_confirmed_point

    obs_by_key = state.get("_observations") if isinstance(state.get("_observations"), dict) else {}
    baselines = state.get("_baselines") if isinstance(state.get("_baselines"), dict) else {}

    passthrough: list[tuple[str, dict[str, Any]]] = []
    mapped_groups: dict[tuple[str, str], tuple[str, list[str]]] = {}
    for raw_key, it in items.items():
        if not isinstance(it, dict):
            continue
        key_str = str(raw_key)
        point = (it.get("point") or "").strip()
        item_doc = it.get("document_id")
        if not point or not item_doc or it.get("source_error_id") is not None:
            passthrough.append((key_str, it))
            continue
        cid, canonical = resolve_confirmed_point(
            concept_state, document_id=str(item_doc), point=point
        )
        if cid is None:
            passthrough.append((key_str, it))
            continue
        group_key = (str(item_doc), cid)
        if group_key not in mapped_groups:
            mapped_groups[group_key] = (canonical, [key_str])
        else:
            mapped_groups[group_key][1].append(key_str)

    aggregated: list[tuple[str, dict[str, Any]]] = []
    for (item_doc, _cid), (canonical, member_keys) in mapped_groups.items():
        effective_key = encode_schedule_key(item_doc, canonical, kind="concept")
        by_session: dict[str, dict[str, Any]] = {}
        fallback_items: list[dict[str, Any]] = []
        for raw_key in member_keys:
            raw_obs_map = obs_by_key.get(raw_key)
            if isinstance(raw_obs_map, dict) and raw_obs_map:
                if isinstance(baselines.get(raw_key), dict):
                    fallback_items.append(copy.deepcopy(baselines[raw_key]))
                for sid, obs in raw_obs_map.items():
                    if not isinstance(obs, dict):
                        continue
                    obs_copy = copy.deepcopy(obs)
                    obs_copy["point"] = canonical
                    obs_copy["schedule_key"] = effective_key
                    existing = by_session.get(sid)
                    if existing is None:
                        by_session[sid] = obs_copy
                    else:
                        passed = bool(existing.get("passed")) and bool(obs_copy.get("passed"))
                        existing["passed"] = passed
                        existing["quality"] = (
                            min(int(existing.get("quality", 4)), int(obs_copy.get("quality", 4)))
                            if passed
                            else _QUALITY_WRONG
                        )
                        existing["min_question_index"] = min(
                            int(existing.get("min_question_index", 0) or 0),
                            int(obs_copy.get("min_question_index", 0) or 0),
                        )
                        if str(obs_copy.get("observed_at") or "") < str(existing.get("observed_at") or ""):
                            existing["observed_at"] = obs_copy["observed_at"]
            elif isinstance(items.get(raw_key), dict):
                fallback_items.append(copy.deepcopy(items[raw_key]))

        baseline: dict[str, Any] | None = None
        if fallback_items:
            fallback_items.sort(
                key=lambda x: (int(x.get("n", 0)), str(x.get("due") or ""), int(x.get("interval", 0)))
            )
            baseline = fallback_items[0]
            baseline["point"] = canonical

        if by_session:
            merged_item = recompute_schedule_item(baseline, list(by_session.values()))
        elif baseline is not None:
            merged_item = baseline
        else:
            continue
        aggregated.append((effective_key, merged_item))

    return passthrough + aggregated


async def get_due_reviews(user_id: str, document_id: str | None = None,
                          today: date | None = None, limit: int = 5) -> list[str]:
    """返回到期（due <= today）该复习的知识点，按到期日升序（最该复习的在前）。"""
    from services.learner_preferences import (
        get_memory_controls_fail_closed,
        is_document_personalization_paused,
        is_weak_point_ignored,
    )

    controls, controls_unavailable = await get_memory_controls_fail_closed(user_id)
    if controls_unavailable:
        return []
    if document_id is not None and is_document_personalization_paused(controls, document_id):
        return []

    today = today or _today()
    review_state = await read_bank_state(user_id, _REVIEW_BANK) or {}
    concept_state = controls.get("_concept_state")
    due = []
    for _, it in _effective_schedule_items(review_state, concept_state):
        if not isinstance(it, dict):
            continue
        item_doc = it.get("document_id")
        if document_id is not None and item_doc not in (document_id, None):
            continue
        if item_doc is not None and is_document_personalization_paused(controls, item_doc):
            continue
        point = it.get("point")
        if not point or is_weak_point_ignored(controls, item_doc, str(point), concept_state=concept_state):
            continue
        if it.get("due", "") and it.get("due", "") <= today.isoformat():
            due.append(it)
    due.sort(key=lambda x: (x.get("due", ""), x.get("point", "")))
    return list(dict.fromkeys(it["point"] for it in due if it.get("point")))[:limit]


async def get_due_review_items(user_id: str, document_id: str | None = None,
                               today: date | None = None,
                               limit: int = 20,
                               *,
                               eligible_documents: set[str] | None = None) -> list[dict]:
    """到期复习项的完整视图,供界面使用。

    get_due_reviews 只返回知识点名——够模型用,不够界面用:界面还要说明逾期多久、
    属于哪份材料、已经复习过几次。这些字段 _apply 和 apply_session_review_observations
    本来就写进了 items,这里统一按记录内 document_id 与 point 读取旧键和新键。
    """
    from services.learner_preferences import (
        get_memory_controls_fail_closed,
        is_document_personalization_paused,
        is_weak_point_ignored,
    )

    controls, controls_unavailable = await get_memory_controls_fail_closed(user_id)
    if controls_unavailable:
        return []
    if document_id is not None and is_document_personalization_paused(controls, document_id):
        return []

    today = today or _today()
    review_state = await read_bank_state(user_id, _REVIEW_BANK) or {}
    concept_state = controls.get("_concept_state")
    horizon = today.isoformat()
    due: list[dict] = []
    for schedule_key, it in _effective_schedule_items(review_state, concept_state):
        if not isinstance(it, dict):
            continue
        point = it.get("point")
        if not point:
            continue
        item_doc = it.get("document_id")
        if document_id is not None and item_doc not in (document_id, None):
            continue
        if eligible_documents is not None and item_doc not in eligible_documents:
            continue
        if item_doc is not None and is_document_personalization_paused(controls, item_doc):
            continue
        if is_weak_point_ignored(controls, item_doc, str(point), concept_state=concept_state):
            continue
        due_on = it.get("due") or ""
        if not due_on or due_on > horizon:
            continue
        try:
            overdue_days = (today - date.fromisoformat(due_on)).days
        except ValueError:
            # A corrupt date must not hide the rest of the queue.
            overdue_days = 0
        row = {
            "target_id": due_target_id(str(schedule_key)),
            "point": point,
            "document_id": it.get("document_id"),
            "due": due_on,
            "overdue_days": max(overdue_days, 0),
            "interval": it.get("interval", 0),
            # SM-2's n is the consecutive-correct streak, not a lifetime count:
            # a wrong answer resets it to 0. Naming it "reviews" would read as
            # "reviewed 0 times" for a point just answered wrong.
            "streak": it.get("n", 0),
        }
        if it.get("source_error_id") is not None:
            row["source_error_id"] = it["source_error_id"]
        due.append(row)
    # Most overdue first; point & optional source_error_id break ties deterministically.
    due.sort(key=lambda row: (row["due"], row["point"], row.get("source_error_id") or ""))
    return due[:max(1, min(limit, 100))]


async def resolve_due_review_target(
    user_id: str,
    document_id: str,
    target_id: str,
    *,
    today: date | None = None,
) -> dict[str, Any] | None:
    """Verify that target_id refers to an unpaused, unignored, currently-due item
    owned by ``user_id`` in ``document_id``.
    """
    if not isinstance(target_id, str) or not _DUE_TARGET_ID_RE.match(target_id):
        return None

    from services.learner_preferences import (
        get_memory_controls_fail_closed,
        is_document_personalization_paused,
        is_weak_point_ignored,
    )

    controls, controls_unavailable = await get_memory_controls_fail_closed(user_id)
    if controls_unavailable:
        return None
    if is_document_personalization_paused(controls, document_id):
        return None

    effective_today = today or _today()
    horizon = effective_today.isoformat()
    review_state = await read_bank_state(user_id, _REVIEW_BANK) or {}
    concept_state = controls.get("_concept_state")
    for schedule_key, it in _effective_schedule_items(review_state, concept_state):
        if not isinstance(it, dict):
            continue
        if due_target_id(str(schedule_key)) != target_id:
            continue
        if it.get("document_id") != document_id:
            return None
        point = (it.get("point") or "").strip()
        if not point:
            return None
        if is_weak_point_ignored(controls, document_id, point, concept_state=concept_state):
            return None
        due_on = it.get("due") or ""
        if not due_on or due_on > horizon:
            return None
        return {
            "target_id": target_id,
            "schedule_key": str(schedule_key),
            "document_id": document_id,
            "point": point,
            "source_error_id": it.get("source_error_id"),
            "due": due_on,
            "interval": it.get("interval", 0),
            "streak": it.get("n", 0),
        }
    return None


async def update_after_session(user_id: str, document_id: str | None,
                               reviewed_points: list[str], wrong_gaps: list[str],
                               today: date | None = None,
                               session_id: str | None = None) -> dict:
    """批改后更新调度（零 LLM，保留旧直接调用兼容接口）。

    正式 Quiz / Adaptive / Tutor 均已通过 ``commit_learning_memory`` 内部的
    ``apply_session_review_observations`` 基于核实后的作答证据统一更新。
    """
    today = today or date.today()

    def update_schedule(current: dict | None) -> tuple[dict, dict]:
        state = current or {"items": {}}
        applied_sessions = list(state.get("_applied_sessions") or [])
        if session_id and session_id in applied_sessions:
            return state, state

        items = dict(state.get("items", {}))
        wrong_set = set(wrong_gaps)
        reviewed_set = set(reviewed_points)

        # 1. 本轮针对复习的点：未再错 → 通过；又错 → 重置
        for point in reviewed_points:
            if not point:
                continue
            quality = _QUALITY_WRONG if point in wrong_set else _quality_correct()
            _apply(items, document_id, point, quality, today)

        # 2. 本轮新暴露的错点（不在复习集）：register / reset
        for gap in wrong_gaps:
            if not gap or gap in reviewed_set:
                continue
            _apply(items, document_id, gap, _QUALITY_WRONG, today)

        state["items"] = items
        if session_id:
            applied_sessions.append(session_id)
            state["_applied_sessions"] = applied_sessions
        state["last_updated"] = today.isoformat()
        return state, state

    state = await mutate_bank_state(user_id, _REVIEW_BANK, update_schedule)
    await persist_memory_snapshot()
    return state
