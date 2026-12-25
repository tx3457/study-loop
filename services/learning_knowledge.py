"""Persistent, correctable knowledge views layered over immutable learning evidence.

This bank stores only user-confirmed scope and relation metadata plus inference status.
Answers, question text, chat text, and scheduling state remain in their existing owners.
"""

from __future__ import annotations

import copy
import hashlib
import json
import uuid
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime, timezone
from typing import Any, Literal

import services.memory as memory
from services.learner_preferences import (
    get_declared_preferences_state,
    get_memory_controls_fail_closed,
    is_document_personalization_paused,
    is_weak_point_ignored,
)
from services.concept_identity import make_concept_id

LEARNING_KNOWLEDGE_BANK = "learning_knowledge"
KNOWLEDGE_RULE_VERSION = "learning_knowledge_v1"
_MAX_CONTEXT_ITEMS = 5

EvidenceLoader = Callable[..., Awaitable[list[dict[str, Any]]]]


class KnowledgeValidationError(ValueError):
    def __init__(self, code: str, detail: str):
        self.code = code
        self.detail = detail
        super().__init__(detail)


class KnowledgeNotFoundError(LookupError):
    def __init__(self, code: str, detail: str):
        self.code = code
        self.detail = detail
        super().__init__(detail)


class KnowledgeConflictError(RuntimeError):
    def __init__(self, code: str, detail: str, *, current_revision: int | None = None):
        self.code = code
        self.detail = detail
        self.current_revision = current_revision
        super().__init__(detail)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_active_goal(entry: dict[str, Any], plan: dict[str, Any]) -> bool:
    if plan.get("status") != "active":
        return False
    expires_at = entry.get("expires_at")
    if not expires_at:
        return True
    try:
        parsed = datetime.fromisoformat(str(expires_at).replace("Z", "+00:00"))
    except ValueError:
        return False
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed > datetime.now(timezone.utc)


def _empty_state() -> dict[str, Any]:
    return {
        "revision": 0,
        "goals": {},
        "prerequisites": {},
        "mappings": {},
        "inferences": {},
        "prerequisite_suggestions": {},
        "evidence_attribution_overrides": {},
        "updated_at": None,
    }


def _clean_state(value: dict[str, Any] | None) -> dict[str, Any]:
    state = copy.deepcopy(value) if isinstance(value, dict) else _empty_state()
    for key in (
        "goals",
        "prerequisites",
        "mappings",
        "inferences",
        "prerequisite_suggestions",
        "evidence_attribution_overrides",
    ):
        if not isinstance(state.get(key), dict):
            state[key] = {}
    state["revision"] = int(state.get("revision", 0) or 0)
    return state


def _cas(state: dict[str, Any], expected_revision: int) -> int:
    current = int(state.get("revision", 0))
    if isinstance(expected_revision, bool) or expected_revision != current:
        raise KnowledgeConflictError(
            "revision_conflict",
            "知识模型版本已变化，请刷新后重试",
            current_revision=current,
        )
    return current + 1


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def _evidence_fingerprint(evidence_ids: Sequence[str]) -> str:
    canonical = json.dumps(sorted(set(evidence_ids)), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _concept_dict(value: dict[str, Any]) -> dict[str, str]:
    cid = str(value.get("concept_id") or "").strip()
    label = str(value.get("label") or "").strip()
    if not cid or not label or len(cid) > 128 or len(label) > 200:
        raise KnowledgeValidationError("invalid_concept", "知识点标识和名称不能为空")
    return {"concept_id": cid, "label": label}


def _public_evidence(record: dict[str, Any]) -> dict[str, Any]:
    target = record.get("concept_target") if isinstance(record.get("concept_target"), dict) else {}
    return {
        "evidence_id": str(record.get("evidence_id") or ""),
        "document_id": str(record.get("document_id") or ""),
        "session_id": str(record.get("session_id") or ""),
        "question_index": record.get("question_index"),
        "business_date": record.get("business_date"),
        "accepted_at": record.get("accepted_at"),
        "correct": record.get("correct") if isinstance(record.get("correct"), bool) else None,
        "concept_id": str(record.get("concept_id") or target.get("concept_id") or "") or None,
        "concept_label": str(target.get("label") or "") or None,
        "attribution_status": record.get("attribution_status") or "unknown",
        "hint_status": record.get("hint_status") or "unknown",
        "exposure_status": record.get("exposure_status") or "unknown",
        "novelty_status": record.get("novelty_status") or "unknown",
        "question_fingerprint": record.get("question_fingerprint"),
        "source_kind": record.get("source_kind") or "historical",
        "attribution_correction": copy.deepcopy(record.get("attribution_override")),
    }


def _record_concept_id(record: dict[str, Any]) -> str | None:
    if record.get("concept_id"):
        return str(record["concept_id"])
    target = record.get("concept_target")
    if isinstance(target, dict) and target.get("concept_id"):
        return str(target["concept_id"])
    return None


def _record_concept_label(record: dict[str, Any]) -> str:
    target = record.get("concept_target")
    if isinstance(target, dict):
        return str(target.get("label") or "")
    return str(record.get("concept_label") or "")


def _accepted_time(value: Any) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.timestamp()
        except ValueError:
            return float("-inf")
    return float("-inf")


def _apply_attribution_overrides(
    state: dict[str, Any],
    evidence: Sequence[dict[str, Any]],
    *,
    document_id: str,
) -> list[dict[str, Any]]:
    overrides = state.get("evidence_attribution_overrides") or {}
    effective: list[dict[str, Any]] = []
    for source in evidence:
        row = copy.deepcopy(source)
        evidence_id = str(row.get("evidence_id") or "")
        override = overrides.get(evidence_id)
        if (
            isinstance(override, dict)
            and override.get("document_id") == document_id
        ):
            if override.get("disputed") is True:
                row["attribution_status"] = "disputed"
            row["attribution_override"] = {
                "disputed": bool(override.get("disputed")),
                "history_count": len(override.get("history") or []),
                "updated_at": override.get("updated_at"),
            }
        effective.append(row)
    return effective


def compute_goal_progress(
    scope: dict[str, Any], evidence: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """Compute conservative two-day verification without changing source events."""
    goal_id = str(scope.get("goal_id") or "")
    scope_version = int(scope.get("scope_version", 0) or 0)
    items: list[dict[str, Any]] = []
    verified_count = 0
    for concept in scope.get("concepts") or []:
        cid = str(concept.get("concept_id") or "")
        relevant = []
        for raw in evidence:
            if not isinstance(raw, dict) or _record_concept_id(raw) != cid:
                continue
            # Goal-bound evidence must remain in the frozen scope that accepted it.
            if raw.get("goal_id") != goal_id or raw.get("scope_version") != scope_version:
                continue
            relevant.append(raw)
        relevant.sort(key=lambda row: _accepted_time(row.get("accepted_at")))
        failures = [
            row for row in relevant
            if row.get("correct") is False and row.get("attribution_status") == "verified"
        ]
        latest_failure_at = max(
            (_accepted_time(row.get("accepted_at")) for row in failures), default=float("-inf")
        )
        candidates = []
        for row in relevant:
            if row.get("correct") is not True:
                continue
            if _accepted_time(row.get("accepted_at")) <= latest_failure_at:
                continue
            if row.get("attribution_status") != "verified":
                continue
            if row.get("exposure_status") != "seen":
                continue
            if row.get("hint_status") != "none_recorded":
                continue
            if row.get("novelty_status") != "unseen_before":
                continue
            if not all(row.get(key) for key in ("business_date", "session_id", "question_fingerprint")):
                continue
            candidates.append(row)

        chosen: list[dict[str, Any]] = []
        for row in candidates:
            if not chosen:
                chosen.append(row)
                continue
            first = chosen[0]
            if (
                row["business_date"] != first["business_date"]
                and row["session_id"] != first["session_id"]
                and row["question_fingerprint"] != first["question_fingerprint"]
            ):
                chosen.append(row)
                break
        is_verified = len(chosen) >= 2
        if is_verified:
            verified_count += 1
            status = "verified"
            reason = "两个不同业务日、不同会话的无提示新题已通过"
        elif failures and not candidates:
            status = "needs_retest"
            reason = "最近有效失败后尚缺少合格复测"
        elif chosen:
            status = "in_progress"
            reason = "已有一次合格证据，仍需隔日无提示新题复测"
        else:
            status = "unverified"
            reason = "尚无满足范围和独立性要求的证据"
        items.append(
            {
                "concept_id": cid,
                "label": str(concept.get("label") or cid),
                "status": status,
                "qualifying_evidence_ids": [str(row.get("evidence_id") or "") for row in chosen],
                "qualifying_dates": [str(row["business_date"]) for row in chosen],
                "latest_failure_date": (
                    max((str(row.get("business_date") or "") for row in failures), default=None)
                ),
                "reason": reason,
            }
        )
    return {
        "goal_id": goal_id,
        "scope_version": scope_version,
        "verified": verified_count,
        "total": len(items),
        "items": items,
        "rule_version": KNOWLEDGE_RULE_VERSION,
    }


async def _default_evidence_loader(
    subject: str,
    *,
    document_id: str,
    goal_id: str | None = None,
    scope_version: int | None = None,
    limit: int = 1000,
) -> list[dict[str, Any]]:
    try:
        from services.learning_evidence import list_learning_evidence
    except ImportError:
        return []
    rows = await list_learning_evidence(
        subject,
        document_id=document_id,
        goal_id=goal_id,
        scope_version=scope_version,
        limit=None if goal_id and scope_version else limit,
    )
    if not rows:
        return []
    from services.quiz_concepts import current_material_version

    current = await current_material_version(subject, document_id)
    result = []
    for row in rows:
        target = row.get("concept_target") or {}
        if row.get("attribution_status") == "verified" and (
            not current or target.get("document_version") != current
        ):
            # A deleted and re-uploaded file can have the same public name.
            row = {**row, "attribution_status": "historical"}
        result.append(row)
    return result


class LearningKnowledgeService:
    def __init__(self, *, evidence_loader: EvidenceLoader | None = None):
        self._evidence_loader = evidence_loader or _default_evidence_loader

    async def _state(self, subject: str) -> dict[str, Any]:
        return _clean_state(await memory.read_bank_state(subject, LEARNING_KNOWLEDGE_BANK))

    async def _mutate(self, subject: str, expected_revision: int, fn):
        def apply(current):
            state = _clean_state(current)
            new_revision = _cas(state, expected_revision)
            item = fn(state)
            state["revision"] = new_revision
            state["updated_at"] = _now_iso()
            return state, {"revision": new_revision, "item": copy.deepcopy(item)}

        result = await memory.mutate_bank_state(subject, LEARNING_KNOWLEDGE_BANK, apply)
        await memory.ensure_durable_memory_persistence()
        return result

    async def _declared_goal(self, subject: str, goal_id: str) -> dict[str, Any]:
        declared = await get_declared_preferences_state(subject)
        for entries in (declared.get("scopes") or {}).values():
            entry = entries.get("learning_goal") if isinstance(entries, dict) else None
            plan = entry.get("goal_plan") if isinstance(entry, dict) else None
            if isinstance(plan, dict) and plan.get("goal_id") == goal_id:
                if not _is_active_goal(entry, plan):
                    break
                return {"entry": entry, "goal_plan": plan}
        raise KnowledgeNotFoundError("goal_not_found", "未找到仍有效的现有学习目标")

    async def list_goals(self, subject: str, *, document_id: str | None = None) -> list[dict[str, Any]]:
        declared = await get_declared_preferences_state(subject)
        state = await self._state(subject)
        goals = []
        for entries in (declared.get("scopes") or {}).values():
            entry = entries.get("learning_goal") if isinstance(entries, dict) else None
            plan = entry.get("goal_plan") if isinstance(entry, dict) else None
            if not isinstance(entry, dict) or not isinstance(plan, dict) or not plan.get("goal_id"):
                continue
            if not _is_active_goal(entry, plan):
                continue
            entry_doc = entry.get("document_id")
            if document_id is not None and entry_doc not in (None, document_id):
                continue
            bound = (state["goals"].get(str(plan["goal_id"])) or {})
            current = (bound.get("versions") or {}).get(str(bound.get("current_version")))
            if document_id is not None and current and current.get("document_id") != document_id:
                current = None
            goals.append(
                {
                    "goal_id": str(plan["goal_id"]),
                    "title": str(entry.get("value") or ""),
                    "goal_plan": copy.deepcopy(plan),
                    "document_id": entry_doc,
                    "bound_scope": copy.deepcopy(current),
                }
            )
        return goals

    async def list_concepts(
        self, subject: str, *, document_id: str, limit: int = 100
    ) -> list[dict[str, Any]]:
        bounded = max(1, min(int(limit), 100))
        controls, unavailable = await get_memory_controls_fail_closed(subject)
        if unavailable:
            return []
        by_id: dict[str, dict[str, Any]] = {}
        state = await self._state(subject)
        for goal in state["goals"].values():
            if not isinstance(goal, dict):
                continue
            scope = (goal.get("versions") or {}).get(str(goal.get("current_version")))
            if not isinstance(scope, dict) or scope.get("document_id") != document_id:
                continue
            for concept in scope.get("concepts") or []:
                cid = str(concept.get("concept_id") or "")
                label = str(concept.get("label") or "")
                if cid and label and not is_weak_point_ignored(controls, document_id, label):
                    by_id[cid] = {
                        "concept_id": cid,
                        "label": label,
                        "document_id": document_id,
                        "source_kind": "goal_scope",
                    }
        evidence = _apply_attribution_overrides(
            state,
            await self._evidence_loader(subject, document_id=document_id, limit=1000),
            document_id=document_id,
        )
        for row in evidence:
            cid = _record_concept_id(row)
            label = _record_concept_label(row)
            if (
                cid
                and label
                and row.get("attribution_status") == "verified"
                and not is_weak_point_ignored(controls, document_id, label)
            ):
                by_id[cid] = {
                    "concept_id": cid,
                    "label": label,
                    "document_id": document_id,
                    "source_kind": "verified_evidence",
                }
        return sorted(by_id.values(), key=lambda item: (item["label"], item["concept_id"]))[:bounded]

    async def set_evidence_attribution_dispute(
        self,
        subject: str,
        *,
        document_id: str,
        evidence_id: str,
        disputed: bool,
        expected_revision: int,
    ) -> dict[str, Any]:
        clean_evidence_id = str(evidence_id or "").strip()
        if not clean_evidence_id or len(clean_evidence_id) > 256:
            raise KnowledgeValidationError("invalid_evidence_id", "证据标识无效")
        source = await self._evidence_loader(
            subject, document_id=document_id, limit=1000
        )
        legacy = await self._legacy_evidence(subject, document_id, limit=1000)
        found = next(
            (
                row
                for row in [*source, *legacy]
                if row.get("evidence_id") == clean_evidence_id
                and row.get("document_id") == document_id
                and row.get("subject", subject) == subject
            ),
            None,
        )
        if found is None:
            raise KnowledgeNotFoundError(
                "evidence_not_found", "未找到该材料内可核验的题级证据"
            )
        now = _now_iso()

        def change(state):
            overrides = state["evidence_attribution_overrides"]
            current = copy.deepcopy(overrides.get(clean_evidence_id) or {})
            history = list(current.get("history") or [])
            history.append({"disputed": bool(disputed), "changed_at": now})
            overrides[clean_evidence_id] = {
                "evidence_id": clean_evidence_id,
                "document_id": document_id,
                "disputed": bool(disputed),
                "source_attribution_status": found.get("attribution_status") or "unknown",
                "updated_at": now,
                "history": history[-50:],
            }
            return {
                "evidence_id": clean_evidence_id,
                "document_id": document_id,
                "disputed": bool(disputed),
                "history_count": len(history),
                "updated_at": now,
            }

        return await self._mutate(subject, expected_revision, change)

    async def observe_repeated_error_candidates(
        self, subject: str, document_id: str
    ) -> list[dict[str, Any]]:
        """Materialize server-evidence candidates after an accepted answer, never from UI text."""
        controls, unavailable = await get_memory_controls_fail_closed(subject)
        if unavailable or is_document_personalization_paused(controls, document_id):
            return []
        current_state = await self._state(subject)
        evidence = _apply_attribution_overrides(
            current_state,
            await self._evidence_loader(subject, document_id=document_id, limit=1000),
            document_id=document_id,
        )
        grouped: dict[str, list[dict[str, Any]]] = {}
        labels: dict[str, str] = {}
        for row in evidence:
            cid = _record_concept_id(row)
            label = _record_concept_label(row)
            if (
                cid
                and label
                and row.get("correct") is False
                and row.get("attribution_status") == "verified"
                and not is_weak_point_ignored(controls, document_id, label)
            ):
                grouped.setdefault(cid, []).append(row)
                labels[cid] = label

        candidates: list[tuple[str, str, list[str], str]] = []
        for cid, rows in grouped.items():
            sessions = {str(row.get("session_id") or "") for row in rows if row.get("session_id")}
            evidence_ids = sorted(
                {str(row.get("evidence_id") or "") for row in rows if row.get("evidence_id")}
            )[-20:]
            if len(sessions) < 2 or len(evidence_ids) < 2:
                continue
            candidates.append((cid, labels[cid], evidence_ids, _evidence_fingerprint(evidence_ids)))

        def apply(current):
            state = _clean_state(current)
            existing_fingerprints = {
                str(item.get("evidence_fingerprint") or "")
                for item in state["inferences"].values()
            }
            created = []
            now = _now_iso()
            for cid, label, evidence_ids, fingerprint in candidates:
                if fingerprint in existing_fingerprints:
                    continue
                inference_id = f"inf_{fingerprint[:16]}"
                item = {
                    "inference_id": inference_id,
                    "document_id": document_id,
                    "concept_id": cid,
                    "label": label,
                    "description": f"在至少两个会话中重复出现与“{label}”相关的错误，建议核对后复测。",
                    "evidence_ids": evidence_ids,
                    "evidence_fingerprint": fingerprint,
                    "status": "candidate",
                    "created_at": now,
                    "source_kind": "verified_repeated_errors",
                }
                state["inferences"][inference_id] = item
                existing_fingerprints.add(fingerprint)
                created.append(copy.deepcopy(item))
            suggested_relations = {
                str(item.get("prerequisite_id") or "")
                for item in state["prerequisite_suggestions"].values()
            }
            suggestion_created = False
            for prerequisite_id, relation in sorted(state["prerequisites"].items()):
                if (
                    relation.get("document_id") != document_id
                    or relation.get("status") != "confirmed"
                    or prerequisite_id in suggested_relations
                    or is_weak_point_ignored(
                        controls,
                        document_id,
                        str(relation.get("prerequisite", {}).get("label") or ""),
                    )
                    or is_weak_point_ignored(
                        controls,
                        document_id,
                        str(relation.get("dependent", {}).get("label") or ""),
                    )
                ):
                    continue
                dependent_id = str(relation.get("dependent", {}).get("concept_id") or "")
                failures = grouped.get(dependent_id) or []
                if not failures:
                    continue
                basis = max(
                    failures,
                    key=lambda row: (
                        _accepted_time(row.get("accepted_at")),
                        str(row.get("evidence_id") or ""),
                    ),
                )
                evidence_id = str(basis.get("evidence_id") or "")
                if not evidence_id:
                    continue
                identity = json.dumps(
                    [document_id, prerequisite_id, evidence_id],
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                suggestion_id = "sug_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
                state["prerequisite_suggestions"][suggestion_id] = {
                    "suggestion_id": suggestion_id,
                    "prerequisite_id": prerequisite_id,
                    "document_id": document_id,
                    "concept": copy.deepcopy(relation["prerequisite"]),
                    "dependent": copy.deepcopy(relation["dependent"]),
                    "based_on_evidence_id": evidence_id,
                    "status": "pending",
                    "optional": True,
                    "created_at": now,
                    "source_kind": "confirmed_single_hop_prerequisite",
                }
                suggestion_created = True
                break
            if created or suggestion_created:
                state["revision"] = int(state.get("revision", 0)) + 1
                state["updated_at"] = now
            return state, {"inferences": created, "changed": bool(created or suggestion_created)}

        result = await memory.mutate_bank_state(subject, LEARNING_KNOWLEDGE_BANK, apply)
        if result["changed"]:
            await memory.ensure_durable_memory_persistence()
        return result["inferences"]

    async def _legacy_evidence(
        self, subject: str, document_id: str, *, limit: int
    ) -> list[dict[str, Any]]:
        briefs = await memory.get_session_briefs(subject, document_id=document_id, limit=limit)
        rows: list[dict[str, Any]] = []
        for brief in briefs:
            session_id = str(brief.get("session_id") or "")
            observations = brief.get("review_observations")
            if isinstance(observations, list) and observations:
                for index, obs in enumerate(observations):
                    if not isinstance(obs, dict):
                        continue
                    label = str(obs.get("point") or "").strip()
                    if not label:
                        continue
                    question_index = obs.get("min_question_index", index)
                    identity = json.dumps(
                        [subject, session_id, question_index, obs.get("schedule_key") or label],
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    rows.append(
                        {
                            "evidence_id": "legacy_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24],
                            "session_id": session_id,
                            "document_id": document_id,
                            "question_index": question_index,
                            "business_date": obs.get("review_date") or brief.get("review_date") or brief.get("date"),
                            "accepted_at": obs.get("observed_at") or brief.get("timestamp"),
                            "correct": bool(obs.get("passed")),
                            "concept_target": {
                                "concept_id": make_concept_id(subject, document_id, label),
                                "label": label,
                            },
                            "attribution_status": "historical",
                            "hint_status": "unknown",
                            "exposure_status": "unknown",
                            "novelty_status": "unknown",
                            "source_kind": "legacy_review_observation",
                        }
                    )
            else:
                identity = json.dumps([subject, session_id], separators=(",", ":"))
                rows.append(
                    {
                        "evidence_id": "legacy_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24],
                        "session_id": session_id,
                        "document_id": document_id,
                        "question_index": None,
                        "business_date": brief.get("review_date") or brief.get("date"),
                        "accepted_at": brief.get("timestamp"),
                        "correct": None,
                        "concept_target": None,
                        "attribution_status": "unknown",
                        "hint_status": "unknown",
                        "exposure_status": "unknown",
                        "novelty_status": "unknown",
                        "source_kind": "legacy_session_summary",
                    }
                )
        return rows[:limit]

    async def bind_goal_scope(
        self,
        subject: str,
        *,
        goal_id: str,
        document_id: str,
        concepts: Sequence[dict[str, Any]],
        expected_revision: int,
    ) -> dict[str, Any]:
        declared = await self._declared_goal(subject, goal_id)
        entry_doc = declared["entry"].get("document_id")
        if entry_doc is not None and entry_doc != document_id:
            raise KnowledgeNotFoundError("goal_not_found", "该目标不属于所选材料")
        clean = [_concept_dict(item) for item in concepts]
        if not clean or len({item["concept_id"] for item in clean}) != len(clean):
            raise KnowledgeValidationError("invalid_scope", "目标范围必须包含不重复的知识点")

        def change(state):
            if goal_id in state["goals"]:
                raise KnowledgeConflictError(
                    "goal_already_bound", "目标已绑定，请使用范围更新接口", current_revision=state["revision"]
                )
            now = _now_iso()
            item = {
                "goal_id": goal_id,
                "title": str(declared["entry"].get("value") or ""),
                "scope_version": 1,
                "document_id": document_id,
                "concepts": clean,
                "created_at": now,
                "updated_at": now,
            }
            state["goals"][goal_id] = {"current_version": 1, "versions": {"1": item}}
            return item

        return await self._mutate(subject, expected_revision, change)

    async def update_goal_scope(
        self,
        subject: str,
        *,
        goal_id: str,
        concepts: Sequence[dict[str, Any]],
        expected_revision: int,
    ) -> dict[str, Any]:
        clean = [_concept_dict(item) for item in concepts]
        if not clean or len({item["concept_id"] for item in clean}) != len(clean):
            raise KnowledgeValidationError("invalid_scope", "目标范围必须包含不重复的知识点")

        def change(state):
            goal = state["goals"].get(goal_id)
            if not isinstance(goal, dict):
                raise KnowledgeNotFoundError("goal_scope_not_found", "未找到目标范围")
            current_version = int(goal.get("current_version", 0))
            old = (goal.get("versions") or {}).get(str(current_version))
            if not isinstance(old, dict):
                raise KnowledgeNotFoundError("goal_scope_not_found", "未找到目标范围")
            version = current_version + 1
            item = {
                **{key: copy.deepcopy(old[key]) for key in ("goal_id", "title", "document_id", "created_at")},
                "scope_version": version,
                "concepts": clean,
                "updated_at": _now_iso(),
            }
            goal.setdefault("versions", {})[str(version)] = item
            goal["current_version"] = version
            return item

        return await self._mutate(subject, expected_revision, change)

    async def get_goal_scope(
        self, subject: str, goal_id: str, scope_version: int | None = None
    ) -> dict[str, Any]:
        await self._declared_goal(subject, goal_id)
        state = await self._state(subject)
        goal = state["goals"].get(goal_id)
        if not isinstance(goal, dict):
            raise KnowledgeNotFoundError("goal_scope_not_found", "未找到目标范围")
        version = int(scope_version or goal.get("current_version", 0))
        item = (goal.get("versions") or {}).get(str(version))
        if not isinstance(item, dict):
            raise KnowledgeNotFoundError("goal_scope_not_found", "未找到目标范围版本")
        return copy.deepcopy(item)

    async def add_prerequisite(
        self,
        subject: str,
        *,
        document_id: str,
        prerequisite: dict[str, Any],
        dependent: dict[str, Any],
        status: Literal["candidate", "confirmed"],
        source_evidence_ids: Sequence[str],
        expected_revision: int,
    ) -> dict[str, Any]:
        pre = _concept_dict(prerequisite)
        dep = _concept_dict(dependent)
        if pre["concept_id"] == dep["concept_id"]:
            raise KnowledgeConflictError("cycle_detected", "知识点不能依赖自身")
        if status not in {"candidate", "confirmed"}:
            raise KnowledgeValidationError("invalid_status", "不支持的先修关系状态")

        def change(state):
            active = [
                item for item in state["prerequisites"].values()
                if item.get("document_id") == document_id and item.get("status") == "confirmed"
            ]
            if status == "confirmed":
                graph: dict[str, set[str]] = {}
                for item in active:
                    graph.setdefault(item["prerequisite"]["concept_id"], set()).add(
                        item["dependent"]["concept_id"]
                    )
                graph.setdefault(pre["concept_id"], set()).add(dep["concept_id"])
                stack = [dep["concept_id"]]
                seen: set[str] = set()
                while stack:
                    node = stack.pop()
                    if node == pre["concept_id"]:
                        raise KnowledgeConflictError(
                            "cycle_detected", "该先修关系会形成环路", current_revision=state["revision"]
                        )
                    if node in seen:
                        continue
                    seen.add(node)
                    stack.extend(graph.get(node, ()))
            relation_id = _new_id("pre")
            item = {
                "prerequisite_id": relation_id,
                "document_id": document_id,
                "prerequisite": pre,
                "dependent": dep,
                "status": status,
                "source_evidence_ids": sorted(set(source_evidence_ids)),
                "created_at": _now_iso(),
            }
            state["prerequisites"][relation_id] = item
            return item

        return await self._mutate(subject, expected_revision, change)

    async def set_prerequisite_status(
        self, subject: str, *, prerequisite_id: str, status: str, expected_revision: int
    ) -> dict[str, Any]:
        if status not in {"confirmed", "revoked"}:
            raise KnowledgeValidationError("invalid_status", "不支持的先修关系状态")

        def change(state):
            item = state["prerequisites"].get(prerequisite_id)
            if not isinstance(item, dict):
                raise KnowledgeNotFoundError("prerequisite_not_found", "未找到先修关系")
            if status == "confirmed" and item.get("status") != "confirmed":
                # Reuse cycle validation logic in the same atomic snapshot.
                pre = item["prerequisite"]["concept_id"]
                dep = item["dependent"]["concept_id"]
                graph: dict[str, set[str]] = {}
                for other_id, other in state["prerequisites"].items():
                    if other_id == prerequisite_id or other.get("status") != "confirmed":
                        continue
                    if other.get("document_id") == item.get("document_id"):
                        graph.setdefault(other["prerequisite"]["concept_id"], set()).add(other["dependent"]["concept_id"])
                stack = [dep]
                while stack:
                    node = stack.pop()
                    if node == pre:
                        raise KnowledgeConflictError("cycle_detected", "该先修关系会形成环路", current_revision=state["revision"])
                    stack.extend(graph.pop(node, ()))
            item["status"] = status
            item["updated_at"] = _now_iso()
            return item

        return await self._mutate(subject, expected_revision, change)

    async def add_mapping(
        self,
        subject: str,
        *,
        left: dict[str, Any],
        right: dict[str, Any],
        expected_revision: int,
    ) -> dict[str, Any]:
        clean_left = {"document_id": str(left.get("document_id") or "").strip(), **_concept_dict(left)}
        clean_right = {"document_id": str(right.get("document_id") or "").strip(), **_concept_dict(right)}
        if not clean_left["document_id"] or not clean_right["document_id"]:
            raise KnowledgeValidationError("invalid_mapping", "跨材料关联必须包含两个材料")
        if clean_left["document_id"] == clean_right["document_id"]:
            raise KnowledgeValidationError("invalid_mapping", "材料内概念请使用已有别名关系")

        def change(state):
            mapping_id = _new_id("map")
            item = {
                "mapping_id": mapping_id,
                "left": clean_left,
                "right": clean_right,
                "kind": "equivalent",
                "status": "confirmed",
                "created_at": _now_iso(),
            }
            state["mappings"][mapping_id] = item
            return item

        return await self._mutate(subject, expected_revision, change)

    async def remove_mapping(
        self, subject: str, *, mapping_id: str, expected_revision: int
    ) -> dict[str, Any]:
        def change(state):
            item = state["mappings"].get(mapping_id)
            if not isinstance(item, dict):
                raise KnowledgeNotFoundError("mapping_not_found", "未找到跨材料关联")
            item["status"] = "revoked"
            item["revoked_at"] = _now_iso()
            return item

        return await self._mutate(subject, expected_revision, change)

    async def add_inference(
        self,
        subject: str,
        *,
        document_id: str,
        concept_id: str,
        label: str,
        description: str,
        evidence_ids: Sequence[str],
        expected_revision: int,
    ) -> dict[str, Any]:
        unique_ids = sorted(set(evidence_ids))
        if len(unique_ids) < 2:
            raise KnowledgeValidationError("insufficient_evidence", "误解候选至少需要两条独立错误证据")
        state = await self._state(subject)
        available = _apply_attribution_overrides(
            state,
            await self._evidence_loader(subject, document_id=document_id, limit=1000),
            document_id=document_id,
        )
        selected = [row for row in available if row.get("evidence_id") in unique_ids]
        if (
            len(selected) != len(unique_ids)
            or any(
                row.get("correct") is not False
                or row.get("attribution_status") != "verified"
                or _record_concept_id(row) != concept_id
                for row in selected
            )
        ):
            raise KnowledgeValidationError("insufficient_evidence", "误解候选只能引用现有错误证据")
        sessions = {row.get("session_id") for row in selected if row.get("session_id")}
        if len(sessions) < 2:
            raise KnowledgeValidationError("insufficient_evidence", "重复错误须来自至少两个会话")
        fingerprint = _evidence_fingerprint(unique_ids)

        def change(state):
            for prior in state["inferences"].values():
                if prior.get("evidence_fingerprint") == fingerprint:
                    raise KnowledgeConflictError(
                        "duplicate_evidence_set", "同一批证据已有推断或用户纠偏记录", current_revision=state["revision"]
                    )
            inference_id = _new_id("inf")
            item = {
                "inference_id": inference_id,
                "document_id": document_id,
                "concept_id": concept_id,
                "label": label,
                "description": description,
                "evidence_ids": unique_ids,
                "evidence_fingerprint": fingerprint,
                "status": "candidate",
                "created_at": _now_iso(),
            }
            state["inferences"][inference_id] = item
            return item

        return await self._mutate(subject, expected_revision, change)

    async def set_inference_status(
        self,
        subject: str,
        *,
        inference_id: str,
        status: Literal["confirmed", "disputed", "denied", "pending_retest"],
        expected_revision: int,
    ) -> dict[str, Any]:
        if status not in {"confirmed", "disputed", "denied", "pending_retest"}:
            raise KnowledgeValidationError("invalid_status", "不支持的推断状态")

        def change(state):
            item = state["inferences"].get(inference_id)
            if not isinstance(item, dict):
                raise KnowledgeNotFoundError("inference_not_found", "未找到误解推断")
            item["status"] = status
            item["updated_at"] = _now_iso()
            return item

        return await self._mutate(subject, expected_revision, change)

    async def add_prerequisite_suggestion(
        self,
        subject: str,
        *,
        document_id: str,
        concept: dict[str, Any],
        based_on_evidence_id: str,
        expected_revision: int,
    ) -> dict[str, Any]:
        clean = _concept_dict(concept)
        state = await self._state(subject)
        available = _apply_attribution_overrides(
            state,
            await self._evidence_loader(subject, document_id=document_id, limit=1000),
            document_id=document_id,
        )
        basis = next(
            (row for row in available if row.get("evidence_id") == based_on_evidence_id),
            None,
        )
        if (
            not isinstance(basis, dict)
            or basis.get("correct") is not False
            or basis.get("attribution_status") != "verified"
        ):
            raise KnowledgeValidationError(
                "invalid_suggestion_basis", "先修微测建议必须引用现有错误证据"
            )

        def change(state):
            for item in state["prerequisite_suggestions"].values():
                if (
                    item.get("document_id") == document_id
                    and item.get("concept", {}).get("concept_id") == clean["concept_id"]
                    and item.get("based_on_evidence_id") == based_on_evidence_id
                ):
                    raise KnowledgeConflictError("duplicate_suggestion", "相同依据的微测建议已存在", current_revision=state["revision"])
            suggestion_id = _new_id("sug")
            item = {
                "suggestion_id": suggestion_id,
                "document_id": document_id,
                "concept": clean,
                "based_on_evidence_id": based_on_evidence_id,
                "status": "pending",
                "optional": True,
                "created_at": _now_iso(),
            }
            state["prerequisite_suggestions"][suggestion_id] = item
            return item

        return await self._mutate(subject, expected_revision, change)

    async def decide_prerequisite_suggestion(
        self,
        subject: str,
        *,
        suggestion_id: str,
        decision: Literal["continue", "accept", "dismiss"],
        expected_revision: int,
    ) -> dict[str, Any]:
        statuses = {"continue": "continued", "accept": "accepted", "dismiss": "dismissed"}
        if decision not in statuses:
            raise KnowledgeValidationError("invalid_decision", "不支持的建议处理方式")

        def change(state):
            item = state["prerequisite_suggestions"].get(suggestion_id)
            if not isinstance(item, dict):
                raise KnowledgeNotFoundError("suggestion_not_found", "未找到先修微测建议")
            item["status"] = statuses[decision]
            item["updated_at"] = _now_iso()
            return item

        return await self._mutate(subject, expected_revision, change)

    async def _teaching_reviews(
        self, subject: str, document_id: str, evidence: Sequence[dict[str, Any]], limit: int
    ) -> list[dict[str, Any]]:
        decisions = await memory.list_bank_events(subject, "decision_log", limit=min(limit * 4, 100))
        allowed = {"example", "hint", "explanation", "recall", "teach_back"}
        reviews = []
        # The question-level ledger is itself a record of delivered hints.
        # Only a later independent attempt can describe delayed performance.
        eligible = [
            row for row in evidence
            if row.get("attribution_status") == "verified" and row.get("business_date")
        ]
        for hint in reversed(eligible):
            if hint.get("hint_status") != "shown" or not _record_concept_id(hint):
                continue
            later = [
                row for row in eligible
                if _record_concept_id(row) == _record_concept_id(hint)
                and row.get("session_id") != hint.get("session_id")
                and row["business_date"] > hint["business_date"]
                and _accepted_time(row.get("accepted_at")) > _accepted_time(hint.get("accepted_at"))
                and row.get("hint_status") == "none_recorded"
                and row.get("novelty_status") == "unseen_before"
                and row.get("exposure_status") == "seen"
            ][:5]
            reviews.append({
                "review_id": "hint_" + hint["evidence_id"], "method": "hint",
                "label": f"{_record_concept_label(hint)} · 提示引导",
                "document_id": document_id, "decision_at": hint["business_date"],
                "observations": [
                    {key: row.get(key) for key in ("evidence_id", "business_date", "correct", "source_kind")}
                    for row in later
                ],
                "status": "observed" if later else "unknown",
                "summary": f"提示后有 {len(later)} 次跨日新题复测" if later else "尚无跨日独立复测",
                "causal_claim": False,
            })
            if len(reviews) >= limit:
                return reviews
        for decision in decisions:
            if decision.get("document_id") != document_id:
                continue
            method = str(decision.get("teaching_method") or decision.get("method") or "")
            if method not in allowed:
                continue
            session_id = decision.get("session_id")
            outcomes = [
                row for row in evidence
                if session_id and row.get("session_id") == session_id and row.get("business_date")
                and row.get("attribution_status") not in {"disputed", "historical"}
            ]
            reviews.append(
                {
                    "review_id": str(decision.get("decision_id") or ""),
                    "label": {
                        "example": "例子讲解",
                        "hint": "提示引导",
                        "explanation": "直接讲解",
                        "recall": "回忆练习",
                        "teach_back": "复述检查",
                    }[method],
                    "method": method,
                    "document_id": document_id,
                    "decision_at": decision.get("timestamp") or decision.get("created_at"),
                    "observations": [
                        {
                            "evidence_id": row.get("evidence_id"),
                            "business_date": row.get("business_date"),
                            "correct": row.get("correct"),
                            "source_kind": row.get("source_kind") or "historical",
                        }
                        for row in outcomes[:5]
                    ],
                    "status": "observed" if outcomes else "unknown",
                    "summary": (
                        f"这种教学方式后记录到 {len(outcomes[:5])} 条有日期和来源的观察"
                        if outcomes
                        else "后续效果未知：尚无可关联的带日期观察"
                    ),
                    "causal_claim": False,
                }
            )
            if len(reviews) >= limit:
                break
        return reviews

    async def overview(
        self,
        subject: str,
        *,
        document_id: str | None = None,
        goal_id: str | None = None,
        scope_version: int | None = None,
        limit: int = 20,
        include_inactive: bool = False,
    ) -> dict[str, Any]:
        bounded_limit = max(1, min(int(limit), 100))
        state = await self._state(subject)
        controls, unavailable = await get_memory_controls_fail_closed(subject)
        goals = await self.list_goals(subject, document_id=document_id)
        scope = None
        if goal_id is not None:
            scope = await self.get_goal_scope(subject, goal_id, scope_version)
            if document_id is not None and scope.get("document_id") != document_id:
                raise KnowledgeNotFoundError("goal_scope_not_found", "目标范围不属于所选材料")
            document_id = str(scope["document_id"])
            scope_version = scope["scope_version"]
        paused = unavailable or is_document_personalization_paused(controls, document_id)
        evidence = []
        if document_id is not None:
            evidence = _apply_attribution_overrides(
                state,
                await self._evidence_loader(
                    subject,
                    document_id=document_id,
                    goal_id=goal_id,
                    scope_version=scope_version,
                    limit=1000,
                ),
                document_id=document_id,
            )
        goal_progress = compute_goal_progress(scope, evidence) if scope else None
        legacy_evidence = (
            await self._legacy_evidence(subject, document_id, limit=bounded_limit * 2)
            if document_id is not None
            else []
        )
        if document_id is not None:
            legacy_evidence = _apply_attribution_overrides(
                state, legacy_evidence, document_id=document_id
            )
        new_sessions = {str(row.get("session_id") or "") for row in evidence}
        display_evidence = evidence + [
            row for row in legacy_evidence
            if not row.get("session_id") or str(row.get("session_id")) not in new_sessions
        ]
        display_evidence.sort(key=lambda row: _accepted_time(row.get("accepted_at")))

        def ignored(item: dict[str, Any]) -> bool:
            if document_id is None:
                return False
            labels = [_record_concept_label(item), str(item.get("label") or "")]
            for key in ("concept", "prerequisite", "dependent"):
                ref = item.get(key)
                if isinstance(ref, dict):
                    labels.append(str(ref.get("label") or ""))
            return any(
                label and is_weak_point_ignored(controls, document_id, label)
                for label in labels
            )

        def visible(items: dict[str, Any], *, statuses: set[str] | None = None):
            rows = []
            for item in items.values():
                if document_id is not None:
                    docs = {item.get("document_id")}
                    for side in ("left", "right"):
                        if isinstance(item.get(side), dict):
                            docs.add(item[side].get("document_id"))
                    if document_id not in docs:
                        continue
                if statuses is not None and item.get("status") not in statuses:
                    continue
                if ignored(item):
                    continue
                rows.append(copy.deepcopy(item))
            rows.sort(key=lambda row: str(row.get("created_at") or ""), reverse=True)
            return rows[:bounded_limit]

        inference_statuses = None if include_inactive else {"candidate", "confirmed"}
        disputed_evidence_ids = {
            evidence_id
            for evidence_id, override in state["evidence_attribution_overrides"].items()
            if isinstance(override, dict)
            and (not document_id or override.get("document_id") == document_id)
            and override.get("disputed") is True
        }
        disputed_evidence_ids.update(
            row["evidence_id"] for row in display_evidence
            if row.get("attribution_status") == "historical" and row.get("evidence_id")
        )
        prerequisites = visible(state["prerequisites"], statuses={"candidate", "confirmed"})
        mappings = visible(state["mappings"], statuses={"confirmed"})
        suggestions = [] if paused else [
            item
            for item in visible(
                state["prerequisite_suggestions"],
                statuses=None if include_inactive else {"pending", "accepted"},
            )
            if item.get("based_on_evidence_id") not in disputed_evidence_ids
        ]
        inferences = [] if paused else [
            item
            for item in visible(state["inferences"], statuses=inference_statuses)
            if disputed_evidence_ids.isdisjoint(item.get("evidence_ids") or [])
        ]
        teaching = [] if paused or document_id is None else await self._teaching_reviews(
            subject, document_id, [row for row in display_evidence if not ignored(row)], bounded_limit
        )
        return {
            "revision": state["revision"],
            "document_id": document_id,
            "goals": goals,
            "goal_progress": goal_progress,
            "recent_evidence": [
                _public_evidence(row)
                for row in display_evidence
                if not ignored(row)
            ][-bounded_limit:],
            "inferences": inferences,
            "prerequisites": prerequisites,
            "prerequisite_suggestions": suggestions,
            "mappings": mappings,
            "teaching_reviews": teaching,
            "personalization_paused": paused,
        }

    async def tutor_knowledge_context(self, subject: str, document_id: str) -> dict[str, Any]:
        view = await self.overview(subject, document_id=document_id, limit=_MAX_CONTEXT_ITEMS)
        if view["personalization_paused"]:
            return {
                "document_id": document_id,
                "personalization_paused": True,
                "goal_progress": [],
                "inferences": [],
                "prerequisites": [],
                "prerequisite_suggestions": [],
            }
        controls, unavailable = await get_memory_controls_fail_closed(subject)
        if unavailable:
            return {
                "document_id": document_id,
                "personalization_paused": True,
                "goal_progress": [],
                "inferences": [],
                "prerequisites": [],
                "prerequisite_suggestions": [],
            }
        state = await self._state(subject)
        goals = []
        for goal in view["goals"]:
            scope = goal.get("bound_scope")
            if not isinstance(scope, dict) or scope.get("document_id") != document_id:
                continue
            allowed_concepts = [
                item
                for item in scope.get("concepts") or []
                if not is_weak_point_ignored(
                    controls, document_id, str(item.get("label") or "")
                )
            ]
            if not allowed_concepts:
                continue
            safe_scope = {**scope, "concepts": allowed_concepts}
            evidence = _apply_attribution_overrides(
                state,
                await self._evidence_loader(
                    subject,
                    document_id=document_id,
                    goal_id=scope.get("goal_id"),
                    scope_version=scope.get("scope_version"),
                    limit=1000,
                ),
                document_id=document_id,
            )
            progress = compute_goal_progress(safe_scope, evidence)
            goals.append(
                {
                    "scope_version": scope.get("scope_version"),
                    "concepts": [
                        str(item.get("label") or "") for item in allowed_concepts
                    ][:_MAX_CONTEXT_ITEMS],
                    "verified": progress["verified"],
                    "total": progress["total"],
                }
            )
            if len(goals) >= _MAX_CONTEXT_ITEMS:
                break
        context = {
            "document_id": document_id,
            "personalization_paused": False,
            "goal_progress": goals,
            "inferences": [
                {"concept": str(item.get("label") or ""), "status": "confirmed"}
                for item in view["inferences"]
                if item.get("status") == "confirmed"
            ][:_MAX_CONTEXT_ITEMS],
            "prerequisites": [
                {
                    "prerequisite": str(item.get("prerequisite", {}).get("label") or ""),
                    "dependent": str(item.get("dependent", {}).get("label") or ""),
                }
                for item in view["prerequisites"]
                if item.get("status") == "confirmed"
            ][:_MAX_CONTEXT_ITEMS],
            "prerequisite_suggestions": [
                {
                    "concept": str(item.get("concept", {}).get("label") or ""),
                    "optional": True,
                }
                for item in view["prerequisite_suggestions"]
                if item.get("status") in {"pending", "accepted"}
            ][:_MAX_CONTEXT_ITEMS],
        }
        # Prompt injection is deliberately bounded by character count as well as item count.
        sections = ("prerequisite_suggestions", "prerequisites", "inferences", "goal_progress")
        while len(json.dumps(context, ensure_ascii=False, separators=(",", ":"))) > 1024:
            for section in sections:
                if context[section]:
                    context[section].pop()
                    break
            else:
                break
        return context


learning_knowledge_service = LearningKnowledgeService()


async def get_goal_scope(
    subject: str, goal_id: str, scope_version: int | None = None
) -> dict[str, Any]:
    return await learning_knowledge_service.get_goal_scope(subject, goal_id, scope_version)


async def tutor_knowledge_context(subject: str, document_id: str) -> dict[str, Any]:
    return await learning_knowledge_service.tutor_knowledge_context(subject, document_id)


async def refresh_learning_suggestions(
    subject: str, document_id: str
) -> list[dict[str, Any]]:
    """Call after durable evidence acceptance; safe to retry and never changes scores."""
    return await learning_knowledge_service.observe_repeated_error_candidates(
        subject, document_id
    )
