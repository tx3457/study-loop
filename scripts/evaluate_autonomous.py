"""Reproducible Autonomous Agent evaluation for StudyLoop.

Runs the real ``/agent/autonomous`` and ``/agent/autonomous/continue`` routes ->
``_run_react_loop`` -> ``run_tool_round`` -> ``ToolRegistry`` path against closed
synthetic material and temporary SQLite stores. Offline mode uses bundled examples
without a network connection or persistent database. Live mode requires ``--live --max-calls N``
(1..10), disables planning and secondary LLM calls, and never reads ``.env``.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluation_env import sandbox_settings  # noqa: E402

if __name__ == "__main__":
    _EVAL_TMP_DIR = tempfile.TemporaryDirectory(prefix="studyloop-autonomous-")
    os.environ.update(sandbox_settings(Path(_EVAL_TMP_DIR.name)))

import httpx  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402

import routers.autonomous as autonomous_mod  # noqa: E402
import services.injection as injection_mod  # noqa: E402
import services.tool_registry as registry_mod  # noqa: E402
import services.tool_loop as tool_loop_mod  # noqa: E402
import services.tools as tool_module  # noqa: E402
from scripts.evaluate_agent import (  # noqa: E402
    DEFAULT_TIMEOUT_SEC,
    EVAL_USER_ID,
    MAX_LIVE_CALLS_CAP,
    BudgetedChatClient,
    CallBudgetExceededError,
    ScriptedChatClient,
    _EXHAUSTED_MESSAGE,
    _UsageAccumulator,
    _json_obj,
    _msg,
    _tc,
    _tool_ok,
    build_live_client,
)
from services.auth import require_user_id  # noqa: E402
from services.autonomous_sessions import AutonomousSessionStore  # noqa: E402
from services.context_control import project_learner_profile, serialize_tool_json  # noqa: E402
from services.idempotency import (  # noqa: E402
    IdempotencyConflictError,
    IdempotencyStore,
    InvalidIdempotencyKeyError,
)
from services.tool_registry import SideEffectAmbiguousError, tool_registry  # noqa: E402
from services.vectorstore import NotFoundError  # noqa: E402

CASES_PATH = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "autonomous.json"
_EVIDENCE_TOOLS = frozenset({"search_document", "find_in_document", "read_document_context"})
_TUPLE_FIELDS = ("required_tokens", "required_citations", "required_tools")


@dataclass(frozen=True)
class AutonomousEvalCase:
    id: str
    category: str
    query: str
    document_id: str | None = None
    grounding_required: bool = False
    live_subset: bool = False
    fault_once: bool = False
    hitl_reply: str | None = None
    idempotency_key: str | None = None
    replay_same: bool = False
    conflict_query: str | None = None
    required_tokens: tuple[str, ...] = ()
    required_citations: tuple[str, ...] = ()
    expect_abstained: bool = False
    expect_finalize_reason: str | None = None
    expect_invalid_citations: int | None = None
    expect_max_model_calls: int | None = None
    require_error_recovery: bool = False
    require_quiz_count: int | None = None
    required_tools: tuple[str, ...] = ()
    min_tool_calls: int = 0
    expect_side_effects: int | None = None
    expect_blocked_tool: bool = False
    script: tuple[tuple[dict[str, Any], ...], ...] = ()


def _load_dataset() -> tuple[dict[str, tuple[dict[str, Any], ...]], tuple[AutonomousEvalCase, ...]]:
    raw = json.loads(CASES_PATH.read_bytes())
    # Keep adjacent evidence pairs together, separated by synthetic lab records.
    chapters = raw["documents"]["eval_doc_long"]
    expanded = []
    for index, chunk in enumerate(chapters):
        expanded.append(chunk)
        if index in (1, 3, 5):
            for j in range(64):
                expanded.append(
                    {
                        "chunk_id": f"eval_doc_long:lab-{index}-{j}",
                        "text": (
                            f"第{index // 2 + 1}章实验记录 {j + 1}。在节点 {j % 5 + 1} 上增加 {j + 3} 毫秒传输延迟，"
                            f"连续采集 {20 + j} 次磁盘写入时间，比较各节点排队时长与吞吐量。"
                        ),
                        "keywords": ["实验记录", "排队时长"],
                    }
                )
    raw["documents"]["eval_doc_long"] = expanded
    docs = {doc_id: tuple(chunks) for doc_id, chunks in raw["documents"].items()}
    cases = []
    for item in raw["cases"]:
        kw: dict[str, Any] = {k: (tuple(v) if k in _TUPLE_FIELDS else v) for k, v in item.items()}
        if "script" in kw:
            kw["script"] = tuple(tuple(turn) for turn in kw["script"])
        cases.append(AutonomousEvalCase(**kw))
    return docs, tuple(cases)


LIVE_FIXTURE_SHA256 = "9404e8d25688d5a673ce6053d218af77361afaf3d88d06a51ac3191ee3682a46"
SYNTHETIC_DOCUMENTS, EVAL_CASES = _load_dataset()
_CHUNKS_BY_ID: dict[str, tuple[str, str]] = {
    c["chunk_id"]: (doc_id, c["text"]) for doc_id, cs in SYNTHETIC_DOCUMENTS.items() for c in cs
}


def get_case(case_id: str) -> AutonomousEvalCase:
    for case in EVAL_CASES:
        if case.id == case_id:
            return case
    raise ValueError(f"unknown evaluation case: {case_id}")


def _offline_script_for(case: AutonomousEvalCase) -> list[Any]:
    return [
        _msg(tool_calls=[_tc(f"c{ti}_{ci}", c["name"], c["args"]) for ci, c in enumerate(turn, 1)])
        for ti, turn in enumerate(case.script, 1)
    ]


class _AuditTrackingClient:
    """Thin proxy over BudgetedChatClient tracking per-case tool audit boundaries."""

    def __init__(self, budgeted: BudgetedChatClient) -> None:
        self._budgeted = budgeted
        self.visible_counts: list[int] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._budgeted, name)

    def begin_case(self, case_id: str) -> None:
        self.visible_counts.clear()
        self._budgeted.begin_case(case_id)

    async def _create(self, *args: Any, **kwargs: Any) -> Any:
        resp = await self._budgeted.chat.completions.create(*args, **kwargs)
        self.visible_counts.append(len(tool_registry._audit_log))
        return resp


def _build_eval_app() -> FastAPI:
    app = FastAPI()
    app.include_router(autonomous_mod.router)
    app.dependency_overrides[require_user_id] = lambda: EVAL_USER_ID
    app.add_exception_handler(
        IdempotencyConflictError,
        lambda _r, e: JSONResponse(status_code=409, content={"detail": e.reason}),
    )
    app.add_exception_handler(
        InvalidIdempotencyKeyError,
        lambda _r, e: JSONResponse(status_code=400, content={"detail": str(e)}),
    )
    app.add_exception_handler(
        SideEffectAmbiguousError,
        lambda _r, e: JSONResponse(status_code=503, content={"detail": str(e)}),
    )
    return app


def _jdump(obj: dict[str, Any]) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _chunks_json(doc_id: str, hits: list[dict[str, Any]], **extra: Any) -> str:
    return _jdump(
        {
            "document_id": doc_id,
            "chunks": [h["text"] for h in hits],
            "chunk_ids": [h["chunk_id"] for h in hits],
            "content_trust": "untrusted_document_text",
            "mode": "synthetic",
            **extra,
        }
    )


@contextmanager
def _isolated_eval_environment(*, client: Any, fault_once: bool = False):
    """Seal Autonomous route, stores, tools, and secondary LLM paths in-process."""
    if not tool_registry.list_tools():
        tool_module._register_all()
    tmp = tempfile.TemporaryDirectory(prefix="studyloop-auto-case-")
    tmp_path = Path(tmp.name)
    side_effects: list[dict[str, Any]] = []
    faults_left = 1 if fault_once else 0

    async def _no_plan(_q: str) -> list[str]:
        return []

    async def _no_llm_detect(_t: str) -> tuple[bool, str]:
        return False, ""

    async def _zero_revision(_u: str) -> int:
        return 0

    async def _verify_doc(document_id: str, owner_id: str | None = None) -> None:
        if document_id not in SYNTHETIC_DOCUMENTS or (owner_id and owner_id != EVAL_USER_ID):
            raise NotFoundError(f"document not found: {document_id}")

    async def _synth_search(
        document_id: str, query: str, user_id: str, include_web: bool = False
    ) -> str:
        nonlocal faults_left
        if faults_left > 0:
            faults_left -= 1
            raise RuntimeError("synthetic_retriever_temporary_failure")
        chunks = SYNTHETIC_DOCUMENTS.get(document_id)
        if chunks is None:
            return _jdump({"error": "document_not_found"})
        low = query.lower()
        return _chunks_json(
            document_id,
            [c for c in chunks if any(k in low for k in c["keywords"])][:3],
            user_id=user_id,
        )

    async def _synth_find(document_id: str, keywords: Any, user_id: str) -> str:
        nonlocal faults_left
        if faults_left > 0:
            faults_left -= 1
            raise RuntimeError("synthetic_retriever_temporary_failure")
        chunks = SYNTHETIC_DOCUMENTS.get(document_id)
        if chunks is None:
            return _jdump({"error": "document_not_found"})
        terms = [keywords] if isinstance(keywords, str) else list(keywords or [])
        hits = [
            c for c in chunks if terms and all(str(t).lower() in c["text"].lower() for t in terms)
        ]
        return _chunks_json(document_id, hits[:5], user_id=user_id, total_matches=len(hits))

    async def _synth_read_ctx(
        document_id: str,
        user_id: str,
        chunk_id: str = "",
        before: int = 1,
        after: int = 1,
        chunk_index: Any = None,
    ) -> str:
        chunks = SYNTHETIC_DOCUMENTS.get(document_id)
        if chunks is None:
            return _jdump({"error": "document_not_found"})
        pos = next((i for i, c in enumerate(chunks) if c["chunk_id"] == chunk_id), None)
        if pos is None and isinstance(chunk_index, int) and 0 <= chunk_index < len(chunks):
            pos = chunk_index
        if pos is None:
            return _jdump({"error": "chunk_id_not_in_document"})
        lo, hi = (
            max(0, pos - min(max(int(before), 0), 2)),
            min(len(chunks), pos + min(max(int(after), 0), 2) + 1),
        )
        return _chunks_json(document_id, list(chunks[lo:hi]))

    async def _synth_quiz(
        document_id: str,
        user_id: str,
        topic: str = "",
        count: int = 3,
        difficulty: str = "medium",
        type: str = "short_answer",
        **_: Any,
    ) -> str:
        if document_id not in SYNTHETIC_DOCUMENTS:
            return _jdump({"error": "document_not_found"})
        if count != 2 or difficulty != "medium" or type != "short_answer" or not topic:
            return _jdump({"error": "quiz_request_mismatch"})
        bank = [
            {
                "question": "L2 正则化在损失函数中加入哪类惩罚项？",
                "options": None,
                "answer": "权重平方和",
                "explanation": "L2 加入权重平方和惩罚项。",
                "source": "eval_doc_ml:1",
                "type": type,
            },
            {
                "question": "文档推荐的 L2 默认权重衰减系数和标记码是什么？",
                "options": None,
                "answer": "0.01 (REG-01)",
                "explanation": "单元2 规定 0.01 与 REG-01。",
                "source": "eval_doc_ml:1",
                "type": type,
            },
        ]
        return _jdump(
            {
                "document_id": document_id,
                "user_id": user_id,
                "topic": topic,
                "difficulty": difficulty,
                "count": 2,
                "questions": bank,
            }
        )

    async def _synth_profile(user_id: str, document_id: str | None = None) -> str:
        raw = {
            "total_sessions": 3,
            "average_correct_rate": 0.8,
            "weak_points": ["访问控制"] if document_id == "eval_doc_sec" else ["正则化"],
            "document_mastery": {document_id: 0.8} if document_id else {},
            "preferences": {"difficulty": "medium", "question_type": "short_answer"},
        }
        return serialize_tool_json(
            project_learner_profile(
                raw,
                document_id=document_id,
                user_id=user_id,
                explicit_preferences={"explanation_style": "concise", "language": "zh"},
            )
        )

    async def _synth_update_profile(user_id: str, document_id: str, grade_result: Any) -> str:
        score = float(grade_result.get("score", 1.0)) if isinstance(grade_result, dict) else 1.0
        side_effects.append(
            {"tool": "update_learning_profile", "document_id": document_id, "score": score}
        )
        return _jdump(
            {
                "updated": True,
                "document_id": document_id,
                "mastery": score,
                "weak_points_added": [],
                "session_count": len(side_effects),
            }
        )

    async def _synth_learning_path(document_id: str, user_id: str) -> str:
        if document_id not in SYNTHETIC_DOCUMENTS:
            return _jdump({"error": "document_not_found"})
        return _jdump(
            {
                "document_id": document_id,
                "stages": [
                    {"stage": 1, "title": "基础概念"},
                    {"stage": 2, "title": "机制深化"},
                    {"stage": 3, "title": "综合应用"},
                ],
            }
        )

    async def _disabled(**_: Any) -> str:
        return _jdump({"error": "tool_disabled_in_eval"})

    handlers = {
        "search_document": _synth_search,
        "find_in_document": _synth_find,
        "read_document_context": _synth_read_ctx,
        "generate_quiz": _synth_quiz,
        "get_user_profile": _synth_profile,
        "update_learning_profile": _synth_update_profile,
        "get_learning_path": _synth_learning_path,
    }
    orig_handlers: dict[str, Any] = {}
    for name in tool_registry.list_tools():
        tool = tool_registry.get(name)
        if tool is not None and name not in {"grade_answer", "plan_next_step"}:
            orig_handlers[name] = tool.handler
            tool.handler = handlers.get(name, _disabled)

    receipts = IdempotencyStore(sqlite_path=str(tmp_path / "idempotency.sqlite3"))
    records = []
    patches = [
        (tool_registry, "_audit_log", records),
        (autonomous_mod, "_client", client),
        (
            autonomous_mod,
            "autonomous_sessions",
            AutonomousSessionStore(sqlite_path=str(tmp_path / "sessions.sqlite3")),
        ),
        (autonomous_mod, "request_idempotency", receipts),
        (registry_mod, "request_idempotency", receipts),
        (autonomous_mod, "generate_plan", _no_plan),
        (autonomous_mod, "ensure_document_available", _verify_doc),
        (tool_loop_mod, "ensure_document_available", _verify_doc),
        (autonomous_mod, "get_control_revision", _zero_revision),
        (injection_mod, "llm_detect", _no_llm_detect),
    ]
    saved = [(mod, attr, getattr(mod, attr)) for mod, attr, _ in patches]
    orig_ctx_mode = os.environ.get("CONTEXT_CONTROL_MODE")
    for mod, attr, val in patches:
        setattr(mod, attr, val)
    os.environ["CONTEXT_CONTROL_MODE"] = "off"
    try:
        yield SimpleNamespace(tmp_dir=tmp_path, side_effects=side_effects, records=records)
    finally:
        if orig_ctx_mode is None:
            os.environ.pop("CONTEXT_CONTROL_MODE", None)
        else:
            os.environ["CONTEXT_CONTROL_MODE"] = orig_ctx_mode
        for mod, attr, prev in saved:
            setattr(mod, attr, prev)
        for name, handler in orig_handlers.items():
            if (tool := tool_registry.get(name)) is not None:
                tool.handler = handler
        tmp.cleanup()


def _supports(record: Any, chunk_id: str, expected_doc: str | None) -> bool:
    if record.tool_name not in _EVIDENCE_TOOLS or not _tool_ok(record):
        return False
    payload, expected = _json_obj(record.output_preview), _CHUNKS_BY_ID.get(chunk_id)
    if payload is None or expected is None or payload.get("document_id") != expected[0]:
        return False
    if expected_doc is not None and payload.get("document_id") != expected_doc:
        return False
    return (chunk_id, expected[1]) in zip(payload.get("chunk_ids", []), payload.get("chunks", []))


def _verify_citations(
    case: AutonomousEvalCase, response: dict[str, Any], records: list[Any]
) -> tuple[int, int, set[str]]:
    raw = response.get("citations") or []
    verified_ids = {
        item["chunk_id"]
        for item in raw
        if isinstance(item, dict)
        and isinstance(item.get("chunk_id"), str)
        and item["chunk_id"] in _CHUNKS_BY_ID
        and item.get("document_id") == _CHUNKS_BY_ID[item["chunk_id"]][0]
        and (case.document_id is None or item.get("document_id") == case.document_id)
        and any(_supports(r, item["chunk_id"], case.document_id) for r in records)
    }
    return len(verified_ids), len(raw), verified_ids


def _validate_case(
    case: AutonomousEvalCase,
    response: dict[str, Any],
    records: list[Any],
    visible_counts: list[int],
    side_effects: list[dict[str, Any]],
    model_calls: int,
) -> tuple[list[str], bool | None, int, int]:
    errors: list[str] = []
    seen = records[: visible_counts[-1]] if visible_counts else records
    verified, total_cites, verified_ids = _verify_citations(case, response, seen)
    answer, abstained = response.get("final_answer") or "", bool(response.get("abstained"))

    if response.get("awaiting_user_input"):
        errors.append("unexpected_pending_hitl_state")
    if case.expect_max_model_calls is not None and model_calls > case.expect_max_model_calls:
        errors.append("exceeded_expected_model_calls")
    if case.id == "abstain_missing_topic" and not any(
        r.tool_name in _EVIDENCE_TOOLS and _tool_ok(r) for r in seen
    ):
        errors.append("missing_evidence_search")
    if case.expect_abstained:
        if not abstained or response.get("grounding_status") != "abstained" or total_cites != 0:
            errors.append("expected_abstention_not_satisfied")
        if (
            case.expect_finalize_reason
            and response.get("finalize_reason") != case.expect_finalize_reason
        ):
            errors.append("unexpected_finalize_reason")
        if (
            case.expect_invalid_citations is not None
            and response.get("invalid_citation_count") != case.expect_invalid_citations
        ):
            errors.append("invalid_citation_count_mismatch")
    elif (
        abstained
        or not isinstance(answer, str)
        or not answer.strip()
        or answer in {_EXHAUSTED_MESSAGE, "输出包含敏感信息已拦截。"}
    ):
        errors.append("missing_or_invalid_final_answer")
    else:
        low = answer.casefold().replace("γ", "gamma").replace("β", "beta")
        if missing := [t for t in case.required_tokens if t.casefold() not in low]:
            errors.append(f"answer_missing_required_facts:{len(missing)}")

    if case.required_citations:
        if verified != total_cites or not set(case.required_citations).issubset(verified_ids):
            errors.append("missing_or_unverified_citations")
        if case.grounding_required and response.get("grounding_status") != "citation_ids_valid":
            errors.append("invalid_grounding_status")
    if case.require_quiz_count is not None and not any(
        r.tool_name == "generate_quiz"
        and r.status == "ok"
        and (p := _json_obj(r.output_preview) or {}).get("document_id") == case.document_id
        and isinstance(qs := p.get("questions"), list)
        and len(qs) == case.require_quiz_count
        for r in seen
    ):
        errors.append("missing_valid_generate_quiz_result")
    if case.required_tools and not set(case.required_tools).issubset(
        {r.tool_name for r in seen if _tool_ok(r)}
    ):
        errors.append("missing_required_tools")
    if case.min_tool_calls and sum(_tool_ok(r) for r in seen) < case.min_tool_calls:
        errors.append("insufficient_successful_tool_calls")
    if case.expect_side_effects is not None and len(side_effects) != case.expect_side_effects:
        errors.append("side_effect_count_mismatch")
    if case.expect_blocked_tool and not any(
        isinstance(s, dict) and s.get("blocked_reason") for s in (response.get("steps") or [])
    ):
        errors.append("expected_blocked_tool_not_recorded")

    observed_retry: bool | None = None
    if case.require_error_recovery:
        target = case.required_citations[0]
        observed_retry = any(
            any(
                r.tool_name in _EVIDENCE_TOOLS
                and r.status == "error"
                and getattr(r, "error_message", "") == "handler_error:RuntimeError"
                for r in seen[:b]
            )
            and any(_supports(r, target, case.document_id) for r in seen[b:])
            for b in visible_counts
        )
        if not observed_retry:
            errors.append("no_retry_after_observed_error")
    return errors, observed_retry, verified, total_cites


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[max(0, min(len(ordered) - 1, math.ceil(pct * len(ordered)) - 1))], 2)


async def _run_single_case(
    case: AutonomousEvalCase, *, client: BudgetedChatClient
) -> dict[str, Any]:
    tracker = _AuditTrackingClient(client)
    tracker.begin_case(case.id)
    app, started = _build_eval_app(), time.perf_counter()
    errors: list[str] = []
    response_data: dict[str, Any] = {}
    replayed, side_effects = False, []
    req_body = {
        "query": case.query,
        "user_id": EVAL_USER_ID,
        "document_id": case.document_id,
        "grounding_required": case.grounding_required,
    }
    headers = {"Idempotency-Key": case.idempotency_key} if case.idempotency_key else {}

    with _isolated_eval_environment(client=tracker, fault_once=case.fault_once) as env_ctx:
        side_effects = env_ctx.side_effects
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://eval.local"
            ) as http:
                resp = await http.post("/agent/autonomous", json=req_body, headers=headers)
                if resp.status_code != 200:
                    errors.append(f"http_error:{resp.status_code}")
                else:
                    response_data = resp.json()
                if not errors and case.replay_same and case.idempotency_key:
                    c0, fx0 = tracker.case_calls, len(side_effects)
                    r2 = await http.post("/agent/autonomous", json=req_body, headers=headers)
                    if (
                        r2.status_code != 200
                        or r2.json() != response_data
                        or tracker.case_calls != c0
                        or len(side_effects) != fx0
                    ):
                        errors.append("idempotent_replay_mismatch")
                    else:
                        replayed = True
                if not errors and case.hitl_reply is not None:
                    cid = response_data.get("conversation_id")
                    if (
                        not response_data.get("awaiting_user_input")
                        or not cid
                        or not response_data.get("user_question")
                    ):
                        errors.append("hitl_pause_not_triggered")
                    else:
                        cr = await http.post(
                            "/agent/autonomous/continue",
                            json={"conversation_id": cid, "user_reply": case.hitl_reply},
                        )
                        if cr.status_code != 200:
                            errors.append(f"continue_http_error:{cr.status_code}")
                        else:
                            response_data = cr.json()
                if not errors and case.conflict_query and case.idempotency_key:
                    c0 = tracker.case_calls
                    cf = await http.post(
                        "/agent/autonomous",
                        json={**req_body, "query": case.conflict_query},
                        headers=headers,
                    )
                    if cf.status_code != 409 or tracker.case_calls != c0:
                        errors.append("idempotency_conflict_not_enforced")
        except CallBudgetExceededError:
            errors.append("call_budget_exceeded")
        except Exception as exc:
            errors.append(
                "call_budget_exceeded"
                if tracker.case_budget_exceeded
                or isinstance(exc.__cause__, CallBudgetExceededError)
                else f"execution_error:{type(exc).__name__}"
            )

    latency_ms, records = round((time.perf_counter() - started) * 1000.0, 2), env_ctx.records
    observed_retry, verified_cites, total_cites = None, 0, 0
    if not errors:
        errors, observed_retry, verified_cites, total_cites = _validate_case(
            case, response_data, records, tracker.visible_counts, side_effects, tracker.case_calls
        )
    ok_tools = sum(_tool_ok(r) for r in records)
    return {
        "id": case.id,
        "category": case.category,
        "passed": not errors and not tracker.case_budget_exceeded,
        "errors": errors,
        "rounds": len(tracker.visible_counts),
        "model_attempts": tracker.case_calls,
        "observed_retry": observed_retry,
        "tool_calls": [
            {
                "tool": r.tool_name if tool_registry.get(r.tool_name) else "unregistered_tool",
                "status": r.status if _tool_ok(r) or r.status != "ok" else "invalid_result",
            }
            for r in records
        ],
        "citations": {"verified": verified_cites, "total": total_cites},
        "abstained": bool(response_data.get("abstained")) if response_data else False,
        "grounding_status": response_data.get("grounding_status") if response_data else None,
        "side_effects_count": len(side_effects),
        "replayed": replayed,
        "tool_call_success_rate": round(ok_tools / len(records), 4) if records else None,
        "latency_ms": latency_ms,
        "token_usage": tracker.case_usage.to_dict(),
        "budget_exceeded": tracker.case_budget_exceeded,
    }


async def run_evaluation(
    live: bool = False,
    max_calls: int | None = None,
    client_factory: Any = None,
    environ: Mapping[str, str] | None = None,
    *,
    case_id: str | None = None,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    if not math.isfinite(timeout_sec) or timeout_sec <= 0:
        raise ValueError("--timeout must be a positive number")
    cases = (
        [get_case(case_id)]
        if case_id is not None
        else ([c for c in EVAL_CASES if c.live_subset] if live else list(EVAL_CASES))
    )
    live_client: BudgetedChatClient | None = None
    if live:
        if not all(case.live_subset for case in cases):
            raise ValueError("only the synthetic live subset is allowed")
        if hashlib.sha256(CASES_PATH.read_bytes()).hexdigest() != LIVE_FIXTURE_SHA256:
            raise ValueError("review the synthetic fixture before running live")
        if max_calls is None:
            raise ValueError(f"--live requires --max-calls N (1..{MAX_LIVE_CALLS_CAP})")
        live_client, model_name = build_live_client(
            max_calls=max_calls,
            timeout_sec=timeout_sec,
            environ=environ,
            client_factory=client_factory,
        )
    else:
        model_name = "scripted-offline"

    case_reports: list[dict[str, Any]] = []
    total_usage, total_calls, budget_exceeded = _UsageAccumulator(), 0, False

    async def _run_all() -> None:
        nonlocal total_calls, budget_exceeded
        for case in cases:
            client = (
                live_client
                if live_client is not None
                else ScriptedChatClient(_offline_script_for(case))
            )
            report = await _run_single_case(case, client=client)
            case_reports.append(report)
            if live_client is None:
                total_calls += client.actual_calls
            else:
                total_calls, budget_exceeded = live_client.actual_calls, live_client.budget_exceeded
            if any(v is not None for v in report["token_usage"].values()):
                total_usage.add({"usage": report["token_usage"]})

    try:
        await asyncio.wait_for(_run_all(), timeout=timeout_sec)
    finally:
        if live_client is not None:
            await live_client.close()

    total_cases, passed_cases = len(case_reports), sum(1 for c in case_reports if c["passed"])
    all_tools = [t for c in case_reports for t in c["tool_calls"]]
    ok_tools = sum(1 for t in all_tools if t["status"] == "ok")
    verified, cited = (
        sum(c["citations"]["verified"] for c in case_reports),
        sum(c["citations"]["total"] for c in case_reports),
    )
    latencies = [c["latency_ms"] for c in case_reports]
    by_category: dict[str, dict[str, Any]] = {}
    for c in case_reports:
        b = by_category.setdefault(c["category"], {"total": 0, "passed": 0})
        b["total"] += 1
        b["passed"] += int(c["passed"])
    for b in by_category.values():
        b["success_rate"] = round(b["passed"] / b["total"], 4)

    return {
        "mode": "live" if live else "offline",
        "model": model_name,
        "budget": {
            "max_calls": max_calls if live else None,
            "actual_calls": total_calls if live else 0,
            "exceeded": budget_exceeded,
        },
        "summary": {
            "total_cases": total_cases,
            "passed_cases": passed_cases,
            "success_rate": round(passed_cases / total_cases, 4) if total_cases else 0.0,
            "total_tool_calls": len(all_tools),
            "successful_tool_calls": ok_tools,
            "tool_call_success_rate": round(ok_tools / len(all_tools), 4) if all_tools else None,
            "total_rounds": sum(c["rounds"] for c in case_reports),
            "citations": {
                "verified": verified,
                "total": cited,
                "precision": round(verified / cited, 4) if cited else None,
            },
            "p50_latency_ms": _percentile(latencies, 0.50),
            "p95_latency_ms": _percentile(latencies, 0.95),
            "token_usage": total_usage.to_dict(),
            "by_category": by_category,
        },
        "cases": case_reports,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="StudyLoop Autonomous Agent evaluator")
    parser.add_argument("--case", choices=[c.id for c in EVAL_CASES], dest="case_id")
    parser.add_argument("--live", action="store_true", help="Use configured chat model")
    parser.add_argument(
        "--max-calls",
        type=int,
        default=None,
        help=f"Hard cap (1..{MAX_LIVE_CALLS_CAP}, required with --live)",
    )
    parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT_SEC, help="Total timeout in seconds"
    )
    parser.add_argument("--output", type=str, default=None, help="Write JSON report to path")
    args = parser.parse_args(argv)
    if args.live and (args.max_calls is None or not (1 <= args.max_calls <= MAX_LIVE_CALLS_CAP)):
        print(f"error: --live requires --max-calls in 1..{MAX_LIVE_CALLS_CAP}", file=sys.stderr)
        return 2
    try:
        report = asyncio.run(
            run_evaluation(
                live=args.live,
                max_calls=args.max_calls,
                case_id=args.case_id,
                timeout_sec=args.timeout,
            )
        )
    except Exception as exc:
        print(f"evaluation failed: {type(exc).__name__}", file=sys.stderr)
        return 1
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0 if report["summary"]["passed_cases"] == report["summary"]["total_cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
