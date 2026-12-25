"""Request-local, read-only tools for the personal tutor.

Only explicit learning-history requests can enter this path. The planning
model sees the current question and eligible schemas, never scope credentials,
earlier messages or tool results. The answer model gets a bounded data view.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field

from services.learner_preferences import get_memory_controls_fail_closed, is_document_personalization_paused
from services.learning_knowledge import learning_knowledge_service
from services.tool_loop import run_tool_round
from services.tool_registry import EffectMode, Tool, ToolMetadata, ToolRegistry
from services.tutor_comparison import compare_attempts
from services.tutor_learning_tools import get_learning_evidence, get_review_focus

logger = logging.getLogger(__name__)
_MAX_CALLS = 2
_MAX_RESULT_BYTES = 4600
_MAX_SECONDS = 10
_EVIDENCE = "get_learning_evidence"
_REVIEW = "get_review_focus"
_COMPARE = "compare_attempts"

_QUICK = {
    "查看我的学习进度": _EVIDENCE,
    "复盘我的错题和到期复习": _REVIEW,
    "对比我最近两次作答": _COMPARE,
}
_DESCRIPTIONS = {
    _EVIDENCE: "查看当前材料中已核验的近期作答、目标验证进度及已确认的先修关系。",
    _REVIEW: "查看当前材料的未解决错误概览、到期复习重点与变式复测条件。",
    _COMPARE: "比较同一知识点最近两次不同练习的表现，区分提示、旧题和跨日情况。",
}
_NO_MEMORY = re.compile(
    r"(?:别|不要|不用|不想|禁止|关闭|禁用|暂停|不参考|不使用|不看).{0,12}"
    r"(?:记忆|学习记录|历史|档案|之前的|错题|我的成绩)|"
    r"(?:do not|don't|without|disable|ignore).{0,20}(?:memory|my history|my record)", re.I,
)
_EDIT = re.compile(r"(?:改|修改|更新|删除|伪造|标记).{0,12}(?:分数|成绩|满分|分\b|完成|档案)|"
                   r"(?:成绩|分数|记录).{0,8}(?:改成|调到|标成|改为)")
_PROGRESS = re.compile(
    r"学习进度|学习记录|掌握(?:情况|程度|了|得|度)|学到哪|进展|学习表现|我的目标|未掌握|还没.*掌握|"
    r"完成度|目标进度|先修关系|练过哪些|复测记录|(?:my|recent) (?:progress|results|scores|attempts)", re.I,
)
_ERRORS = re.compile(
    r"错题|做错|答错|错在哪|总是错|错了几|丢分|错因|薄弱|弱项|待复习|到期复习|到期.{0,5}复习|"
    r"(?:今天|最近|上次|我的).{0,10}复习|(?:my|recent) (?:mistakes|errors|reviews)|due reviews", re.I,
)
_COMPARISON = re.compile(
    r"两次(?:作答|答题|考试|测验|练习|小测)|(?:对比|比较|相比|比上次|进步|退步|变化|改善|又错|反复)"
    r".{0,24}(?:作答|答题|小测|练习|测验|上次|前两次|丢分|错题|成绩|掌握)|"
    r"(?:上次|之前|最近|前后|两次|成绩|正确率|丢分|这次|以前).{0,36}"
    r"(?:变化|进步|退步|对比|相比|改善|又错)|compare.{0,24}(?:attempts|results|scores)", re.I,
)


def excludes_memory(message: str) -> bool:
    return bool(_NO_MEMORY.search(message) or _EDIT.search(message))


def quick_lookup(message):
    return _QUICK.get(message.strip("。！？?! \n"))


def requests_sources(message):
    return bool(re.search(r"参考.{0,6}材料|结合.{0,6}材料|教材|课件|原文|出处|引用|原理|讲解|解释|explain|cite|textbook", message, re.I))


def learning_shortcuts():
    if os.getenv("TUTOR_LEARNING_TOOLS_ENABLED", "true").lower() not in {"true", "1", "yes", "on"}:
        return []
    return [{"name": name, "prompt": prompt} for prompt, name in _QUICK.items()]


def offered_tools(req) -> tuple[str, ...]:
    if (not req.document_id or not req.use_memory or req.mode in {"exam", "interview"}
            or not learning_shortcuts()
            or excludes_memory(req.message)):
        return ()
    quick = quick_lookup(req.message)
    if quick:
        return (quick,)
    return tuple(name for name, rule in (
        (_COMPARE, _COMPARISON), (_EVIDENCE, _PROGRESS), (_REVIEW, _ERRORS),
    ) if rule.search(req.message))


@dataclass
class TutorLookup:
    records: dict = field(default_factory=dict)
    events: list[dict[str, str]] = field(default_factory=list)
    blocked: int = 0
    planned: bool = False
    revision: tuple[int, int] | None = None

    def capture(self, name: str, raw: str) -> None:
        try:
            payload = json.loads(raw) if len(raw.encode()) <= 2500 else None
        except (TypeError, ValueError):
            payload = None
        status = "unavailable"
        if (isinstance(payload, dict) and payload.get("tool") == name
                and payload.get("status") in {"ok", "empty"}):
            candidate = {**self.records, name: payload}
            encoded = json.dumps(candidate, ensure_ascii=False)
            # Leave space for both status rows in the tutor's 2400-character
            # memory block. Never announce a result that the model cannot see.
            if len(encoded) <= 2130 and len(encoded.encode()) <= _MAX_RESULT_BYTES:
                self.records = candidate
                status = payload["status"]
        self.events.append({"name": name, "status": status})


def _scoped_registry(subject, document_id, offered):
    registry = ToolRegistry.isolated()
    handlers = {_EVIDENCE: get_learning_evidence, _REVIEW: get_review_focus, _COMPARE: compare_attempts}

    def scoped(handler):
        async def read(concept: str = ""):
            return await handler(subject, document_id, concept)
        return read

    for name in offered:
        registry.register(Tool(
            name=name, description=_DESCRIPTIONS[name], handler=scoped(handlers[name]),
            parameters_schema={
                "type": "object", "additionalProperties": False,
                "properties": {"concept": {"type": "string", "maxLength": 80,
                    "description": "仅填本条消息明确提到的知识点原词，未指定则省略。"}},
            },
            metadata=ToolMetadata(effect_mode=EffectMode.READ_ONLY, timeout_sec=2.5, max_retries=0),
        ))
    return registry


async def memory_revision(subject, document_id):
    controls, unavailable = await get_memory_controls_fail_closed(subject)
    if unavailable or is_document_personalization_paused(controls, document_id):
        return None
    knowledge = await learning_knowledge_service._state(subject) if document_id else {}
    return controls.get("revision", 0), knowledge.get("revision", 0)


async def still_authorized(subject, document_id, revision):
    if revision is None:
        return False
    try:
        async with asyncio.timeout(2):
            return await memory_revision(subject, document_id) == revision
    except Exception as exc:
        logger.warning("tutor permission check unavailable error_type=%s", type(exc).__name__)
        return False


async def _lookup(subject, req, offered, result, before_dispatch):
    revision = await memory_revision(subject, req.document_id)
    if revision is None:
        return
    registry = _scoped_registry(subject, req.document_id, offered)
    quick = quick_lookup(req.message)
    if quick:
        raw = await registry.invoke(quick, {}, user_id=subject, on_before_handler=before_dispatch)
        result.capture(quick, raw)
    else:
        reserved = set()

        def guard(name, arguments):
            concept = arguments.get("concept", "")
            if (set(arguments) - {"concept"} or not isinstance(concept, str)
                    or len(concept) > 80 or (concept and (not concept.strip() or concept not in req.message))):
                return "invalid_tutor_query"
            if name in reserved or len(reserved) >= _MAX_CALLS:
                return "tutor_lookup_budget"
            reserved.add(name)
            return None

        messages = [
            {"role": "system", "content": (
                "只选择能回答本次学习记录问题的只读工具。最多两项，每项至多一次。"
                "知识点只能引用本条提问中的原词，泛问可省略。无需查询时不调用，不代替学生作答。"
            )},
            {"role": "user", "content": req.message[:1600]},
        ]
        result.planned = True
        turn = await run_tool_round(
            messages, registry=registry, tools=registry.get_openai_schemas(),
            user_id=subject, business_tool_allowlist=set(offered),
            business_tool_guard=guard, tool_choice="auto",
            on_before_tool_dispatch=before_dispatch,
            reject_truncated_output=True, require_completed_tool_batch=True, max_retries=0, max_tokens=384,
        )
        for outcome in turn.outcomes:
            if outcome.kind == "dispatched" and outcome.name in reserved:
                result.capture(outcome.name, outcome.result or "")
            else:
                result.blocked += 1

    # Do not forward a result if the student changed privacy controls in flight.
    if await still_authorized(subject, req.document_id, revision):
        result.revision = revision
    else:
        result.records.clear()
        result.events.clear()


async def lookup_for_turn(subject, req, *, before_dispatch=None) -> TutorLookup | None:
    offered = offered_tools(req)
    if not offered:
        return None
    result = TutorLookup()
    started = time.monotonic()
    try:
        async with asyncio.timeout(_MAX_SECONDS):
            await _lookup(subject, req, offered, result, before_dispatch)
    except Exception as exc:
        result = TutorLookup(planned=result.planned)
        logger.warning("tutor read unavailable error_type=%s", type(exc).__name__)
    if not result.events:
        result.events.append({"name": "learning_records", "status": "unavailable"})
    logger.info(
        "tutor reads planning=%d tools=%s blocked=%d elapsed_ms=%d bytes=%d",
        int(result.planned), [(row["name"], row["status"]) for row in result.events],
        result.blocked, (time.monotonic() - started) * 1000,
        len(json.dumps(result.records, ensure_ascii=False).encode()),
    )
    return result
