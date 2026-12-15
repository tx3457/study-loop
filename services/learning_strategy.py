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

        # Strictly visible prior history: ONLY observations strictly BEFORE dec_ts for same (doc, concept)
        prior_same_point = [
            obs
            for obs in dedup_obs
            if str(obs.get("document_id") or "") == doc_id
            and _norm_text(obs.get("concept")) == concept
            and str(obs.get("timestamp") or "") < dec_ts
        ]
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

        # Next same-point outcome: earliest observation strictly AFTER dec_ts for same (doc, concept)
        next_same_point = next(
            (
                obs
                for obs in dedup_obs
                if str(obs.get("document_id") or "") == doc_id
                and _norm_text(obs.get("concept")) == concept
                and str(obs.get("timestamp") or "") > dec_ts
            ),
            None,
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
        trackable = bool(doc_id and concept)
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


async def build_next_step_plan(
    user_id: str,
    *,
    document_id: str | None = None,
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
    due_items = await srs.get_due_review_items(user_id, document_id, limit=20)
    for row in due_items:
        pt = _norm_text(row.get("point"))
        doc = row.get("document_id") or document_id
        if not pt or (doc in paused_docs) or lp.is_weak_point_ignored(controls, doc, pt):
            continue
        item_id = _make_plan_item_id("due_review", doc, pt)
        if item_id in skipped_ids or (doc, pt) in seen_targets:
            continue
        seen_targets.add((doc, pt))
        overdue = int(row.get("overdue_days", 0) or 0)
        candidates.append(
            {
                "item_id": item_id,
                "priority": 1,
                "kind": "due_review",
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
    all_errors = await memory.list_errors(user_id, document_id=document_id, limit=100)
    err_counts: dict[tuple[str | None, str], int] = {}
    for err in all_errors:
        if not isinstance(err, dict) or err.get("resolved"):
            continue
        pt = _norm_text(err.get("knowledge_gap"))
        doc = err.get("document_id") or document_id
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
    if goal_info.get("source") == "explicit" and _norm_text(goal_info.get("value")):
        goal_text = _norm_text(goal_info["value"])
        goal_doc = goal_info.get("document_id") or document_id
        item_id = _make_plan_item_id("learning_goal", goal_doc, goal_text)
        if item_id not in skipped_ids:
            candidates.append(
                {
                    "item_id": item_id,
                    "priority": 3,
                    "kind": "learning_goal",
                    "document_id": goal_doc,
                    "target": goal_text,
                    "evidence_summary": "你显式设置的短期学习目标",
                    "status": "ready",
                    "cancel_condition": "用户跳过、清除学习目标、达到过期时间或暂停文档个性化",
                    "expires_at": goal_info.get("expires_at") or default_expires,
                    "rule_version": STRATEGY_RULE_VERSION,
                }
            )

    return {
        "observe_only": True,
        "rule_version": STRATEGY_RULE_VERSION,
        "document_id": document_id,
        "personalization_paused": False,
        "items": candidates[:MAX_NEXT_PLAN_ITEMS],
    }
