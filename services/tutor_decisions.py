"""Conservative, evidence-bound recommendations for the Web tutor."""

from __future__ import annotations

import logging
import math
import re
from datetime import date
from typing import Any

from services.learner_preferences import (
    get_memory_controls_fail_closed,
    is_document_personalization_paused,
    is_weak_point_ignored,
)
from services.learning_knowledge import (
    _accepted_time,
    _apply_attribution_overrides,
    _record_concept_id,
    _record_concept_label,
    compute_goal_progress,
    learning_knowledge_service,
)


logger = logging.getLogger(__name__)
_MAX_CONCEPT_LENGTH = 80
_INSTRUCTION_LIKE = re.compile(
    r"(?:ignore (?:all |the )?(?:above|previous)|system prompt|developer message|"
    r"</?memory-context|assistant\s*:|忽略(?:以上|此前|之前)|你必须|输出(?:原题|答案)|泄露)",
    re.IGNORECASE,
)


def _business_date() -> str:
    return date.today().isoformat()


def _safe_concept(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    clean = " ".join(value.split())
    if not clean or len(clean) > _MAX_CONCEPT_LENGTH or _INSTRUCTION_LIKE.search(clean):
        return None
    return clean


def _valid_evidence(
    row: dict[str, Any],
    *,
    subject: str,
    document_id: str,
) -> bool:
    question_index = row.get("question_index")
    business_date = row.get("business_date")
    try:
        if date.fromisoformat(business_date).isoformat() != business_date or business_date > _business_date():
            return False
    except (TypeError, ValueError):
        return False
    return (
        row.get("subject") == subject
        and row.get("document_id") == document_id
        and row.get("attribution_status") == "verified"
        and isinstance(row.get("correct"), bool)
        and isinstance(question_index, int)
        and not isinstance(question_index, bool)
        and question_index >= 0
        and math.isfinite(_accepted_time(row.get("accepted_at")))
        and bool(_record_concept_id(row))
        and bool(_safe_concept(_record_concept_label(row)))
    )


def _public_evidence(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "business_date": str(row["business_date"]),
        "question_index": int(row["question_index"]),
        "correct": bool(row["correct"]),
        "hint_status": str(row.get("hint_status") or "unknown"),
        "novelty_status": str(row.get("novelty_status") or "unknown"),
    }


def decide_attempt_next_step(
    attempt: dict[str, Any] | None,
    *,
    verified: bool = False,
    current_business_date: str | None = None,
) -> tuple[str, str] | None:
    """Classify one attempt without allowing a supported pass to imply mastery.

    ``verified`` is an internal input for callers that already checked durable
    evidence. Public tools must not derive it from model-authored fields.
    """
    if not attempt:
        return "diagnose", "这个知识点还没有可核实的作答记录，先试一道基础题。"
    if attempt.get("correct") is False:
        return "explain", "最近在这个知识点上答错了，先找出卡住的那一步。"
    if attempt.get("correct") is not True:
        return None
    if attempt.get("hint_status") in ("shown", "requested"):
        return "retest", "这次答对前申请过提示，换一道题再试。"
    if attempt.get("novelty_status") == "previously_seen":
        return "retest", "这道题以前见过，换个情境再试。"
    if (
        attempt.get("exposure_status") != "seen"
        or attempt.get("hint_status") != "none_recorded"
        or attempt.get("novelty_status") != "unseen_before"
        or not attempt.get("question_fingerprint")
    ):
        return "retest", "这次答对了，但无法确认提示或原题记录，换道新题再试。"
    if verified:
        return None
    if attempt.get("business_date") == (current_business_date or _business_date()):
        return "recall", "今天这道新题答对了，先用自己的话讲一遍思路。"
    return "retest", "已经答对过一道新题，隔天再换一道题看看是否稳定。"


def _move(rows: list[dict], *, verified: bool) -> tuple[str, str, dict | None] | None:
    """Choose a response to the latest attempt without treating support as mastery."""
    if not rows:
        action, reason = decide_attempt_next_step(None)
        return action, reason, None
    latest = rows[-1]
    for row in reversed(rows):
        if row["session_id"] == latest["session_id"] and not row["correct"]:
            action, reason = decide_attempt_next_step(row, verified=verified)
            return action, reason, row
    move = decide_attempt_next_step(latest, verified=verified)
    return (*move, latest) if move else None


def _for_scope(scope, rows, task_id, task_session_id=None):
    """Rank a whole goal, using the original denominator even when some topics are hidden."""
    by_concept: dict[str, list[dict]] = {}
    labels = {}
    if scope:
        labels = {item["concept_id"]: item["label"] for item in scope["concepts"]}
    for row in sorted(rows, key=lambda r: (_accepted_time(r["accepted_at"]), r["evidence_id"])):
        cid = _record_concept_id(row)
        by_concept.setdefault(cid, []).append(row)
        if not scope:
            labels[cid] = _safe_concept(_record_concept_label(row))
    verified = set()
    if scope:
        progress = compute_goal_progress(scope, rows)
        verified = {item["concept_id"] for item in progress["items"] if item["status"] == "verified"}

    def candidate(label, action, reason, evidence):
        public_evidence = _public_evidence(evidence) if evidence else None
        question_index = evidence.get("question_index") if evidence else None
        if (
            public_evidence is not None
            and task_id
            and task_session_id
            and evidence.get("task_id") == task_id
            and evidence.get("session_id") == task_session_id
            and isinstance(question_index, int)
            and not isinstance(question_index, bool)
            and question_index >= 0
        ):
            public_evidence["from_current_task"] = True
        return {
            "action": action, "concept": label, "reason": reason,
            "evidence": public_evidence,
            "goal_id": scope["goal_id"] if scope else None,
            "scope_version": scope["scope_version"] if scope else None,
            "task_id": task_id,
        }

    choices = []
    for cid, label in labels.items():
        attempts = by_concept.get(cid, [])
        move = _move(attempts, verified=cid in verified)
        if move:
            latest = _accepted_time(attempts[-1]["accepted_at"]) if attempts else float("-inf")
            choices.append((move[0] == "explain", latest, candidate(label, *move)))
    if choices:
        return max(choices, key=lambda item: item[:2])
    if scope and labels and len(verified) == scope["original_total"]:
        cid = next(reversed(labels))
        latest = by_concept[cid][-1]
        return False, float("-inf"), candidate(
            labels[cid], "advance", "这个目标里的知识点都已通过跨日复测，试试把方法用到新情境中。", latest,
        )
    return None


def _eligible_task(task, subject, document_id):
    if task is None:
        return True
    goal_id, version = task.get("goal_id"), task.get("scope_version")
    return (
        task.get("subject", subject) == subject and task.get("document_id") == document_id
        and task.get("context_memory_allowed") is True
        and task.get("kind") == "quiz" and task.get("state") == "completed"
        and bool(task.get("task_id")) and bool(task.get("engine_ref"))
        and ((goal_id is None and version is None)
             or (isinstance(goal_id, str) and bool(goal_id) and type(version) is int and version > 0))
    )


async def _recommend(subject: str, document_id: str, task: dict | None) -> dict | None:
    if not subject or not document_id or not _eligible_task(task, subject, document_id):
        return None
    controls, unavailable = await get_memory_controls_fail_closed(subject)
    if unavailable or is_document_personalization_paused(controls, document_id):
        return None
    state = await learning_knowledge_service._state(subject)
    task_id = task["task_id"] if task else None
    bound = task and task.get("goal_id") is not None
    goals = (
        await learning_knowledge_service.list_goals(subject, document_id=document_id)
        if not task or bound else []
    )

    def allowed(label):
        return bool(label) and not is_weak_point_ignored(controls, document_id, label)

    async def read(goal_id=None, version=None):
        loaded = await learning_knowledge_service._evidence_loader(
            subject, document_id=document_id, goal_id=goal_id, scope_version=version, limit=1000,
        )
        return [
            row for row in _apply_attribution_overrides(state, loaded, document_id=document_id)
            if row.get("goal_id") == goal_id and row.get("scope_version") == version
            and _valid_evidence(row, subject=subject, document_id=document_id)
            and allowed(_safe_concept(_record_concept_label(row)))
        ]

    def belongs_to_task(row):
        return not task or (row.get("task_id") == task_id and row.get("session_id") == task["engine_ref"])

    choices = []
    for goal in goals:
        scope = goal.get("bound_scope")
        if not scope or scope.get("document_id") != document_id:
            continue
        goal_id, version = scope.get("goal_id"), scope.get("scope_version")
        if not goal_id or type(version) is not int or version < 1:
            continue
        if bound and (task["goal_id"], task["scope_version"]) != (goal_id, version):
            continue
        concepts = {}
        for item in scope["concepts"]:
            label = _safe_concept(item.get("label"))
            if item.get("concept_id") and allowed(label):
                concepts[item["concept_id"]] = label
        if not concepts:
            continue
        rows = [row for row in await read(goal_id, version) if _record_concept_id(row) in concepts]
        # The task must have a real observation in this scope. Once linked, use
        # all of this version's attempts so a later failure can override it.
        if task and not any(belongs_to_task(row) for row in rows):
            continue
        visible = {
            **scope, "original_total": len(scope["concepts"]),
            "concepts": [{"concept_id": cid, "label": label} for cid, label in concepts.items()],
        }
        choice = _for_scope(visible, rows, task_id, task.get("engine_ref") if task else None)
        if choice:
            choices.append(choice)

    if choices:
        return max(choices, key=lambda item: (item[2]["action"] != "advance", *item[:2]))[2]
    if bound:
        return None  # Never carry a superseded goal over to a different version.
    rows = [row for row in await read() if belongs_to_task(row)]
    choice = _for_scope(None, rows, task_id, task.get("engine_ref") if task else None)
    return choice[2] if choice else None


async def recommend_next_step(
    subject: str, document_id: str, *, task: dict | None = None,
) -> dict | None:
    """Optional coaching must not block a lesson when private state is unavailable."""
    try:
        return await _recommend(subject, document_id, task)
    except Exception as exc:
        logger.warning("tutor guidance unavailable error_type=%s", type(exc).__name__)
        return None
