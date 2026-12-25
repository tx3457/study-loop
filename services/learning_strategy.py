"""Stage I: Explainable read-only teaching strategy replay and next-step plan (observe-only).

Invariants:
- Observe-only by default: does NOT alter real quiz generation or question selection.
- Strategy replay uses ONLY history strictly preceding each decision timestamp (zero
  future leakage), matches subsequent outcomes strictly on the same ``(document_id, concept)``,
  deduplicates decisions and observations by ID, and marks unretested decisions as
  ``unknown`` (NEVER counted as failure).
- Metrics report exact numerators, denominators, and stratified breakdowns by question type
  and difficulty, explicitly reporting ``unknown`` (``rate=None``) for empty denominators
  and never claiming observational correlation as causal teaching effect.
- Next-step plan prioritizes: (1) due & reviewable SRS items, (2) unresolved errors,
  (3) active explicit learning goals; displays at most 3 items; honors Stage F scope,
  pause, and ignore controls; supports persistent user skipping (skipped items do not resurrect).
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from typing import Any

import services.learner_preferences as lp
import services.memory as memory
import services.srs as srs
from services.concept_identity import resolve_confirmed_point

STRATEGY_RULE_VERSION = "strategy_replay_v1"
STRATEGY_PLAN_SKIPS_BANK = "strategy_plan_skips"
MAX_NEXT_PLAN_ITEMS = 3

STRATEGY_ENUM = frozenset(
    {
        "due_review",
        "remediate_error",
        "advance_difficulty",
        "consolidate_practice",
        "cold_start_diagnose",
        "personalization_paused",
    }
)
_KNOWN_QUESTION_TYPES = ("choice", "true_false", "short_answer")
_KNOWN_DIFFICULTIES = ("easy", "medium", "hard")

CAUSAL_CLAIM_DISCLAIMER = (
    "仅反映历史轨迹中的观察统计指标（推荐命中率与后续复测覆盖率），"
    "不代表教学策略的因果效果。"
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_now_iso() -> str:
    return _utc_now().isoformat()


def _norm_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.strip().split())


def _make_plan_item_id(kind: str, document_id: str | None, target: str) -> str:
    payload = json.dumps(
        [kind, document_id or "", _norm_text(target)],
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return f"plan_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


def _rate_metric(numerator: int, denominator: int) -> dict[str, Any]:
    if denominator <= 0:
        return {
            "numerator": 0,
            "denominator": 0,
            "rate": None,
            "status": "unknown",
        }
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": round(numerator / denominator, 4),
        "status": "measured",
    }


def _dedupe_by_id(records: Sequence[dict[str, Any]], id_field: str) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            continue
        rid = str(rec.get(id_field) or f"anon_{idx}")
        if rid in seen:
            continue
        seen.add(rid)
        out.append(rec)
    return out


def replay_learning_strategy(
    decisions: Sequence[dict[str, Any]],
    observations: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Pure, deterministic, leak-free replay of teaching strategy decisions over a trajectory."""
    dedup_decisions = sorted(
        _dedupe_by_id(decisions, "decision_id"),
        key=lambda d: (str(d.get("timestamp") or ""), str(d.get("decision_id") or "")),
    )
    dedup_obs = sorted(
        _dedupe_by_id(observations, "observation_id"),
        key=lambda o: (str(o.get("timestamp") or ""), str(o.get("observation_id") or "")),
    )

    replayed_items: list[dict[str, Any]] = []
    hit_num = 0
    hit_den = 0
    cov_num = 0
    cov_den = 0

    type_buckets: dict[str, dict[str, int]] = {
        k: {"hit_num": 0, "hit_den": 0, "cov_num": 0, "cov_den": 0}
        for k in _KNOWN_QUESTION_TYPES
    }
    diff_buckets: dict[str, dict[str, int]] = {
        k: {"hit_num": 0, "hit_den": 0, "cov_num": 0, "cov_den": 0}
        for k in _KNOWN_DIFFICULTIES
    }

    for dec in dedup_decisions:
        dec_id = str(dec.get("decision_id") or "")
        dec_ts = str(dec.get("timestamp") or "")
        doc_id = str(dec.get("document_id") or "")
        concept = _norm_text(dec.get("concept"))
        strategy = str(dec.get("strategy") or "consolidate_practice")
        if strategy not in STRATEGY_ENUM:
            strategy = "consolidate_practice"
        trigger_reason = str(dec.get("trigger_reason") or dec.get("rationale") or "")
        qtype = str(dec.get("question_type") or "")
        diff = str(dec.get("difficulty") or "")

        dec_session_id = str(dec.get("source_session_id") or dec.get("session_id") or "")
        trackable = bool(doc_id and concept)

        # Strictly visible prior history: ONLY observations strictly BEFORE dec_ts for same (doc, concept)
        prior_same_point = (
            [
                obs
                for obs in dedup_obs
                if str(obs.get("document_id") or "") == doc_id
                and _norm_text(obs.get("concept")) == concept
                and str(obs.get("timestamp") or "") < dec_ts
            ]
            if trackable
            else []
        )
        prior_scores = [
            float(obs["score"])
            for obs in prior_same_point
            if isinstance(obs.get("score"), (int, float)) and not isinstance(obs.get("score"), bool)
        ]
        prior_state = {
            "prior_observations": len(prior_same_point),
            "prior_passes": sum(1 for o in prior_same_point if o.get("passed") is True),
            "prior_fails": sum(1 for o in prior_same_point if o.get("passed") is False),
            "last_observation_id": (
                str(prior_same_point[-1].get("observation_id"))
                if prior_same_point
                else None
            ),
            "last_score": prior_scores[-1] if prior_scores else None,
        }

        # Next same-point outcome: earliest observation strictly AFTER dec_ts for same (doc, concept),
        # never matching an observation from the same session as the decision itself.
        next_same_point = (
            next(
                (
                    obs
                    for obs in dedup_obs
                    if str(obs.get("document_id") or "") == doc_id
                    and _norm_text(obs.get("concept")) == concept
                    and str(obs.get("timestamp") or "") > dec_ts
                    and (
                        not dec_session_id
                        or str(obs.get("source_session_id") or obs.get("session_id") or "")
                        != dec_session_id
                    )
                ),
                None,
            )
            if trackable
            else None
        )
        if next_same_point is None:
            outcome_status = "unknown"
            next_outcome = None
        else:
            passed_flag = bool(next_same_point.get("passed"))
            outcome_status = "passed" if passed_flag else "failed"
            next_outcome = {
                "observation_id": str(next_same_point.get("observation_id") or ""),
                "observed_at": str(next_same_point.get("timestamp") or ""),
                "passed": passed_flag,
                "score": next_same_point.get("score"),
            }

        # Recommendation hit check (only when eligible targets & actual question concept are verifiable)
        raw_eligible = dec.get("eligible_targets")
        actual_concept = _norm_text(dec.get("actual_question_concept"))
        eligible_set = {
            _norm_text(t) for t in (raw_eligible or []) if _norm_text(t)
        }
        verifiable_rec = bool(eligible_set and actual_concept)
        hit_eligible: bool | None = None
        if verifiable_rec:
            hit_eligible = actual_concept in eligible_set
            hit_den += 1
            if hit_eligible:
                hit_num += 1
            if qtype in type_buckets:
                type_buckets[qtype]["hit_den"] += 1
                if hit_eligible:
                    type_buckets[qtype]["hit_num"] += 1
            if diff in diff_buckets:
                diff_buckets[diff]["hit_den"] += 1
                if hit_eligible:
                    diff_buckets[diff]["hit_num"] += 1

        # Trackable decision for follow-up retest coverage (requires document_id + concept)
        if trackable:
            cov_den += 1
            if outcome_status != "unknown":
                cov_num += 1
            if qtype in type_buckets:
                type_buckets[qtype]["cov_den"] += 1
                if outcome_status != "unknown":
                    type_buckets[qtype]["cov_num"] += 1
            if diff in diff_buckets:
                diff_buckets[diff]["cov_den"] += 1
                if outcome_status != "unknown":
                    diff_buckets[diff]["cov_num"] += 1

        replayed_items.append(
            {
                "decision_id": dec_id,
                "timestamp": dec_ts,
                "strategy": strategy,
                "trigger_reason": trigger_reason,
                "document_id": doc_id,
                "concept": concept,
                "question_type": qtype or None,
                "difficulty": diff or None,
                "prior_state": prior_state,
                "actual_question_concept": actual_concept or None,
                "hit_eligible_target": hit_eligible,
                "next_outcome": next_outcome,
                "outcome_status": outcome_status,
                "rule_version": STRATEGY_RULE_VERSION,
            }
        )

    return {
        "observe_only": True,
        "rule_version": STRATEGY_RULE_VERSION,
        "causal_claim_disclaimer": CAUSAL_CLAIM_DISCLAIMER,
        "items": replayed_items,
        "metrics": {
            "recommendation_hit_rate": _rate_metric(hit_num, hit_den),
            "followup_retest_coverage": _rate_metric(cov_num, cov_den),
            "by_question_type": {
                k: {
                    "recommendation_hit_rate": _rate_metric(b["hit_num"], b["hit_den"]),
                    "followup_retest_coverage": _rate_metric(b["cov_num"], b["cov_den"]),
                }
                for k, b in type_buckets.items()
            },
            "by_difficulty": {
                k: {
                    "recommendation_hit_rate": _rate_metric(b["hit_num"], b["hit_den"]),
                    "followup_retest_coverage": _rate_metric(b["cov_num"], b["cov_den"]),
                }
                for k, b in diff_buckets.items()
            },
        },
    }


def _difficulty_label(raw_difficulty: Any, raw_score: Any) -> str:
    if isinstance(raw_difficulty, str) and raw_difficulty in _KNOWN_DIFFICULTIES:
        return raw_difficulty
    if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool):
        if raw_score <= 0.35:
            return "easy"
        if raw_score >= 0.65:
            return "hard"
        return "medium"
    return ""


def _map_decision_strategy(raw: dict[str, Any]) -> str:
    explicit = raw.get("strategy")
    if isinstance(explicit, str) and explicit in STRATEGY_ENUM:
        return explicit
    source = str(raw.get("source") or raw.get("decision") or "").strip()
    mapping = {
        "personalization_paused": "personalization_paused",
        "cold_start": "cold_start_diagnose",
        "remediate": "remediate_error",
        "advance": "advance_difficulty",
        "due_review": "due_review",
    }
    return mapping.get(source, "consolidate_practice")


def _fallback_decision_id(raw: dict[str, Any]) -> str:
    payload = json.dumps(
        [
            str(raw.get("agent") or ""),
            str(raw.get("document_id") or ""),
            str(raw.get("timestamp") or ""),
            str(raw.get("session_id") or ""),
            raw.get("turn"),
            str(raw.get("rationale") or ""),
        ],
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return f"dec_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


def _confirmed_concept(controls: dict, document_id: str | None, raw: object) -> str:
    _, name = resolve_confirmed_point(
        controls.get("_concept_state"), document_id=document_id, point=_norm_text(raw)
    )
    return name


def _decision_record_to_replay_input(
    raw: dict[str, Any],
    *,
    controls: dict[str, Any],
) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    agent = str(raw.get("agent") or "")
    if agent == "adapt_writer":
        return None
    if not (
        agent in {"adapt_reader", "adaptive_loop"}
        or raw.get("strategy") in STRATEGY_ENUM
        or raw.get("decision")
    ):
        return None

    doc_id = str(raw.get("document_id") or "")
    raw_targets = raw.get("eligible_targets")
    if not isinstance(raw_targets, list):
        raw_targets = raw.get("target_weak_points")
    normalized_targets = (
        list(dict.fromkeys(_confirmed_concept(controls, doc_id, t) for t in raw_targets if _norm_text(t)))
        if isinstance(raw_targets, list)
        else []
    )
    eligible_targets = [
        t for t in normalized_targets if not lp.is_weak_point_ignored(controls, doc_id, t)
    ]

    # Only assign concept when explicitly recorded or unambiguously single-target.
    concept = _confirmed_concept(controls, doc_id, raw.get("concept"))
    if not concept and len(normalized_targets) == 1:
        concept = normalized_targets[0]
    if concept and lp.is_weak_point_ignored(controls, doc_id, concept):
        return None

    qtype = raw.get("question_type")
    if qtype not in _KNOWN_QUESTION_TYPES:
        qtype = ""

    item: dict[str, Any] = {
        "decision_id": str(raw.get("decision_id") or _fallback_decision_id(raw)),
        "timestamp": str(raw.get("timestamp") or raw.get("created_at") or ""),
        "strategy": _map_decision_strategy(raw),
        "trigger_reason": str(raw.get("trigger_reason") or raw.get("rationale") or ""),
        "document_id": doc_id,
        "concept": concept,
        "eligible_targets": eligible_targets,
        "question_type": qtype,
        "difficulty": _difficulty_label(raw.get("difficulty"), raw.get("difficulty_score")),
        "source_agent": agent or "unknown",
        "source_session_id": raw.get("session_id"),
    }
    actual_concept = _confirmed_concept(controls, doc_id, raw.get("actual_question_concept"))
    if actual_concept:
        item["actual_question_concept"] = actual_concept
    return item


def _session_briefs_to_replay_observations(
    briefs: Sequence[dict[str, Any]],
    *,
    controls: dict[str, Any],
    paused_docs: set[str],
) -> list[dict[str, Any]]:
    observations: list[dict[str, Any]] = []
    for brief in briefs:
        if not isinstance(brief, dict) or brief.get("type") == "archive":
            continue
        doc_id = str(brief.get("document_id") or "")
        if doc_id in paused_docs:
            continue
        session_id = str(brief.get("session_id") or "")
        brief_ts = str(brief.get("timestamp") or brief.get("date") or "")
        qtype = brief.get("question_type")
        if qtype not in _KNOWN_QUESTION_TYPES:
            qtype = ""
        raw_rate = brief.get("correct_rate")
        single_q_score = (
            float(raw_rate)
            if brief.get("total_questions") == 1
            and isinstance(raw_rate, (int, float))
            and not isinstance(raw_rate, bool)
            else None
        )

        raw_review_obs = brief.get("review_observations")
        if isinstance(raw_review_obs, list):
            for idx, obs in enumerate(raw_review_obs):
                if not isinstance(obs, dict):
                    continue
                obs_doc = str(obs.get("document_id") or doc_id)
                if obs_doc != doc_id:
                    continue
                point = _confirmed_concept(controls, obs_doc, obs.get("point"))
                if (
                    not point
                    or obs_doc in paused_docs
                    or lp.is_weak_point_ignored(controls, obs_doc, point)
                ):
                    continue
                obs_key = str(obs.get("schedule_key") or point)
                obs_id = f"{session_id}:{obs.get('min_question_index', idx)}:{obs_key}"
                observations.append(
                    {
                        "observation_id": obs_id,
                        "timestamp": str(obs.get("observed_at") or brief_ts),
                        "document_id": obs_doc,
                        "concept": point,
                        "question_type": qtype,
                        "passed": bool(obs.get("passed")),
                        "score": single_q_score,
                        "source_session_id": session_id,
                        "source_kind": "review_observation",
                    }
                )
        else:
            # Legacy pre-Stage-C brief: only factual wrong-answer gaps, never fabricated passes.
            seen_gaps: set[str] = set()
            for idx, raw_gap in enumerate(brief.get("knowledge_gaps") or []):
                point = _confirmed_concept(controls, doc_id, raw_gap)
                if (
                    not point
                    or point in seen_gaps
                    or lp.is_weak_point_ignored(controls, doc_id, point)
                ):
                    continue
                seen_gaps.add(point)
                observations.append(
                    {
                        "observation_id": f"{session_id}:legacy_gap:{idx}:{point}",
                        "timestamp": brief_ts,
                        "document_id": doc_id,
                        "concept": point,
                        "question_type": qtype,
                        "passed": False,
                        "score": None,
                        "source_session_id": session_id,
                        "source_kind": "legacy_knowledge_gap",
                    }
                )
    return observations


async def collect_user_strategy_replay_inputs(
    user_id: str,
    *,
    document_id: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Collect sourced, control-filtered replay inputs from a user's real memory banks."""
    controls, controls_unavailable = await lp.get_memory_controls_fail_closed(user_id)
    paused = controls_unavailable or (
        document_id is not None and lp.is_document_personalization_paused(controls, document_id)
    )
    if paused:
        return {
            "personalization_paused": True,
            "decisions": [],
            "observations": [],
        }

    paused_docs = lp.paused_document_ids(controls)
    bounded_limit = max(1, min(int(limit), 200))
    raw_decisions = await memory.list_bank_events(
        user_id, "decision_log", limit=bounded_limit * 2
    )
    decisions: list[dict[str, Any]] = []
    for raw in raw_decisions:
        rec_doc = str(raw.get("document_id") or "") if isinstance(raw, dict) else ""
        if document_id is not None and rec_doc != document_id:
            continue
        if rec_doc in paused_docs:
            continue
        mapped = _decision_record_to_replay_input(raw, controls=controls)
        if mapped is not None:
            decisions.append(mapped)
        if len(decisions) >= bounded_limit:
            break

    briefs = await memory.get_session_briefs(
        user_id,
        document_id=document_id,
        limit=max(50, bounded_limit * 2),
    )
    observations = _session_briefs_to_replay_observations(
        briefs,
        controls=controls,
        paused_docs=paused_docs,
    )
    return {
        "personalization_paused": False,
        "decisions": decisions,
        "observations": observations,
    }


async def replay_user_learning_strategy(
    user_id: str,
    *,
    document_id: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Read-only strategy replay over a user's own real decisions and verified observations."""
    collected = await collect_user_strategy_replay_inputs(
        user_id,
        document_id=document_id,
        limit=limit,
    )
    if collected["personalization_paused"]:
        empty = replay_learning_strategy([], [])
        empty["document_id"] = document_id
        empty["personalization_paused"] = True
        empty["input_provenance"] = {
            "decision_records": 0,
            "observation_records": 0,
            "unmapped_decisions": 0,
        }
        return empty

    decisions = collected["decisions"]
    observations = collected["observations"]
    result = replay_learning_strategy(decisions, observations)
    result["document_id"] = document_id
    result["personalization_paused"] = False
    result["input_provenance"] = {
        "decision_records": len(decisions),
        "observation_records": len(observations),
        "unmapped_decisions": sum(1 for d in decisions if not d.get("concept")),
    }
    return result


async def skip_plan_item(
    user_id: str,
    *,
    item_id: str,
    document_id: str | None = None,
) -> dict[str, Any]:
    """Persistently record a user's skip of a next-step plan item so it never resurrects."""
    clean_id = (item_id or "").strip()
    if not clean_id:
        raise ValueError("item_id is required")
    now_iso = _utc_now_iso()

    def _mutate(current: dict | None) -> tuple[dict, dict[str, Any]]:
        state = copy.deepcopy(current) if isinstance(current, dict) else {"skipped": {}}
        skipped = dict(state.get("skipped") or {})
        entry = {
            "item_id": clean_id,
            "document_id": document_id,
            "skipped_at": now_iso,
            "source": "user_action",
        }
        skipped[clean_id] = entry
        state["skipped"] = skipped
        state["updated_at"] = now_iso
        return state, entry

    entry = await memory.mutate_bank_state(user_id, STRATEGY_PLAN_SKIPS_BANK, _mutate)
    await memory.ensure_durable_memory_persistence()
    return entry


def _deferred_errors(state: dict, controls: dict, errors: list[dict]) -> set[str]:
    """A verified variant can defer its source error until due without resolving it."""
    outstanding = {
        err["error_id"]: (err.get("document_id"),
                          _confirmed_concept(controls, err.get("document_id"), err.get("knowledge_gap")))
        for err in errors if isinstance(err, dict) and err.get("error_id")
    }
    targets = set(outstanding.values())
    today = srs._today().isoformat()
    waiting = {
        (item.get("document_id"), item.get("point"))
        for _, item in srs._effective_schedule_items(state, controls.get("_concept_state"))
        if item.get("due", "") > today and item.get("n", 0) > 0
    } & targets
    if not waiting:
        return set()

    latest_failure = {}
    verified = {}
    for group in (state.get("_observations") or {}).values():
        if not isinstance(group, dict):
            continue
        for obs in group.values():
            if not isinstance(obs, dict):
                continue
            doc = obs.get("document_id")
            target = (doc, _confirmed_concept(controls, doc, obs.get("point")))
            if target not in waiting:
                continue
            when = lp._parse_iso(obs.get("observed_at"))
            if when is None:
                continue
            if obs.get("passed") is False:
                latest_failure[target] = max(when, latest_failure.get(target, when))
            error_id = obs.get("variant_source_error_id")
            if (obs.get("passed") is True and obs.get("evidence_kind") == "variant"
                    and obs.get("variant_evidence_id") and outstanding.get(error_id) == target):
                verified[error_id] = max(when, verified.get(error_id, when))

    deferred = set()
    for err in errors:
        error_id = err.get("error_id")
        if error_id not in verified:
            continue
        recorded = lp._parse_iso(err.get("timestamp") or err.get("date"))
        failed = latest_failure.get(outstanding[error_id])
        if recorded and verified[error_id] > recorded and (not failed or verified[error_id] > failed):
            deferred.add(error_id)
    return deferred


async def build_next_step_plan(
    user_id: str,
    *,
    document_id: str | None = None,
    eligible_documents: set[str] | None = None,
    local_day: str | None = None,
) -> dict[str, Any]:
    """Build read-only explainable next-step plan (<= 3 items), strictly honoring Stage F controls."""
    controls, controls_unavailable = await lp.get_memory_controls_fail_closed(user_id)
    paused = controls_unavailable or (
        document_id is not None and lp.is_document_personalization_paused(controls, document_id)
    )
    if paused:
        return {
            "observe_only": True,
            "rule_version": STRATEGY_RULE_VERSION,
            "document_id": document_id,
            "personalization_paused": True,
            "items": [],
        }

    paused_docs = lp.paused_document_ids(controls)
    skip_state = await memory.read_bank_state(user_id, STRATEGY_PLAN_SKIPS_BANK) or {}
    skipped_ids = set((skip_state.get("skipped") or {}).keys())

    now = _utc_now()
    default_expires = (now + timedelta(days=7)).isoformat()
    candidates: list[dict[str, Any]] = []
    seen_targets: set[tuple[str | None, str]] = set()

    # Priority 1: Due & reviewable SRS items
    from services.wrong_questions import mark_variant_availability

    material_filter = {"eligible_documents": eligible_documents} if eligible_documents is not None else {}
    due_items = await srs.get_due_review_items(user_id, document_id, limit=20, **material_filter)
    selected_due = []
    for row in due_items:
        pt = _norm_text(row.get("point"))
        doc = row.get("document_id") or document_id
        if not pt or (doc in paused_docs) or lp.is_weak_point_ignored(controls, doc, pt):
            continue
        item_id = _make_plan_item_id("due_review", doc, pt)
        if item_id in skipped_ids or (doc, pt) in seen_targets:
            continue
        selected_due.append(row)
        seen_targets.add((doc, pt))
        if len(selected_due) == MAX_NEXT_PLAN_ITEMS:
            break
    await mark_variant_availability(user_id, selected_due)
    for row in selected_due:
        pt = _norm_text(row["point"])
        doc = row.get("document_id") or document_id
        item_id = _make_plan_item_id("due_review", doc, pt)
        overdue = int(row.get("overdue_days", 0) or 0)
        candidates.append(
            {
                "item_id": item_id,
                "priority": 1,
                "kind": "due_review",
                "due_target_id": row.get("target_id"),
                "variant_available": row.get("variant_available") is True,
                "original_available": row.get("original_available") is True,
                "document_id": doc,
                "target": pt,
                "evidence_summary": (
                    f"间隔重复计划已到期（逾期 {overdue} 天，到期日 {row.get('due')}）"
                    if overdue > 0
                    else f"间隔重复计划今日到期（{row.get('due')}）"
                ),
                "status": "ready",
                "cancel_condition": "完成该知识点复测、手动跳过、忽略弱点或暂停文档个性化",
                "expires_at": default_expires,
                "rule_version": STRATEGY_RULE_VERSION,
            }
        )

    # Priority 2: Unresolved errors from error_log
    all_errors = [] if len(candidates) >= MAX_NEXT_PLAN_ITEMS else await memory.list_errors(
        user_id, document_id=document_id, limit=100, **material_filter
    )
    deferred = _deferred_errors(
        await memory.read_bank_state(user_id, srs._REVIEW_BANK) or {}, controls, all_errors
    ) if all_errors else set()
    err_counts: dict[tuple[str | None, str], int] = {}
    for err in all_errors:
        if not isinstance(err, dict) or err.get("resolved") or err.get("resolved_at"):
            continue
        if err.get("error_id") in deferred:
            continue
        doc = err.get("document_id") or document_id
        pt = _confirmed_concept(controls, doc, err.get("knowledge_gap"))
        if not pt or (doc in paused_docs) or lp.is_weak_point_ignored(controls, doc, pt):
            continue
        err_counts[(doc, pt)] = err_counts.get((doc, pt), 0) + 1

    for (doc, pt), cnt in sorted(err_counts.items(), key=lambda item: (-item[1], item[0][1])):
        item_id = _make_plan_item_id("unresolved_error", doc, pt)
        if item_id in skipped_ids or (doc, pt) in seen_targets:
            continue
        seen_targets.add((doc, pt))
        candidates.append(
            {
                "item_id": item_id,
                "priority": 2,
                "kind": "unresolved_error",
                "document_id": doc,
                "target": pt,
                "evidence_summary": f"错题本中仍有 {cnt} 条未解决错题记录",
                "status": "ready",
                "cancel_condition": "答对该错题对应重练、手动跳过、忽略弱点或暂停文档个性化",
                "expires_at": default_expires,
                "rule_version": STRATEGY_RULE_VERSION,
            }
        )

    # Priority 3: Active explicit learning_goal from Stage F
    resolved_prefs = await lp.resolve_effective_preferences(user_id, document_id=document_id)
    goal_info = (resolved_prefs.get("effective") or {}).get("learning_goal") or {}
    goal_plan = None
    if goal_info.get("source") == "explicit" and _norm_text(goal_info.get("value")):
        entries = resolved_prefs.get("explicit_" + goal_info["scope"]) or {}
        goal_plan = (entries.get("learning_goal") or {}).get("goal_plan")
        if goal_plan and goal_plan.get("status") == "active" and goal_plan.get("deadline"):
            if goal_plan["deadline"] < (local_day or srs._today().isoformat()):
                goal_plan = {**goal_plan, "status": "overdue"}
        goal_text = _norm_text(goal_info["value"])
        goal_doc = goal_info.get("document_id") or document_id
        item_id = _make_plan_item_id("learning_goal", goal_doc, goal_text)
        active = not goal_plan or goal_plan["status"] == "active"
        binding = {}
        if active and goal_plan and goal_plan.get("goal_id"):
            from services.learning_knowledge import KnowledgeNotFoundError, get_goal_scope

            try:
                scope = await get_goal_scope(user_id, goal_plan["goal_id"])
            except KnowledgeNotFoundError:
                # An explicitly saved goal may not have a knowledge checklist yet.
                scope = None
            if scope:
                bound_doc = scope["document_id"]
                active = (
                    (not goal_doc or goal_doc == bound_doc)
                    and (eligible_documents is None or bound_doc in eligible_documents)
                )
                goal_doc = bound_doc
                binding = {"goal_id": scope["goal_id"], "scope_version": scope["scope_version"]}
        if active and goal_doc not in paused_docs and item_id not in skipped_ids:
            candidates.append(
                {
                    "item_id": item_id,
                    "priority": 3,
                    "kind": "learning_goal",
                    "document_id": goal_doc,
                    "target": goal_text,
                    **binding,
                    "evidence_summary": "你显式设置的短期学习目标",
                    "status": "ready",
                    "cancel_condition": "用户跳过、清除学习目标、达到过期时间或暂停文档个性化",
                    "expires_at": goal_info.get("expires_at"),
                    "rule_version": STRATEGY_RULE_VERSION,
                }
            )

    return {
        "observe_only": True,
        "rule_version": STRATEGY_RULE_VERSION,
        "document_id": document_id,
        "personalization_paused": False,
        "items": candidates[:MAX_NEXT_PLAN_ITEMS],
        "goal": next((item for item in candidates if item["kind"] == "learning_goal"), None),
        "preference_revision": resolved_prefs.get("revision"),
        "goal_plan": goal_plan,
        "current_goal": goal_info.get("value") if goal_info.get("source") == "explicit" else None,
    }
