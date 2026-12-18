"""Reproducible Agent execution-chain evaluation for StudyLoop.

Runs the real ``assistant_agent`` -> ``run_tool_round`` -> ``ToolRegistry`` path
against closed synthetic material. Offline mode is default (no API key or disk
user DB). Live mode requires ``--live --max-calls N`` (1..10) and never reads
``.env``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import sys
import tempfile
import time
import uuid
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
    _EVAL_TMP_DIR = tempfile.TemporaryDirectory(prefix="studyloop-agent-")
    os.environ.update(sandbox_settings(Path(_EVAL_TMP_DIR.name)))

import agents.assistant_agent as assistant_mod  # noqa: E402
import services.tools as tool_module  # noqa: E402
from services.provider_config import build_managed_async_openai, load_provider_configs  # noqa: E402
from services.tool_registry import tool_registry  # noqa: E402

EVAL_USER_ID = "eval_user"
EVAL_DOCUMENT_ID = "eval_doc_ml"
MAX_LIVE_CALLS_CAP = 10
DEFAULT_TIMEOUT_SEC = 60.0
_EXHAUSTED_MESSAGE = "EVAL: scripted client exhausted."
_EVIDENCE_TOOLS = frozenset({"search_document", "find_in_document", "read_document_context"})

SYNTHETIC_CHUNKS = (
    {
        "chunk_id": "eval_doc_ml:0",
        "text": "单元1 反向传播：反向传播使用链式法则将损失梯度传回各层参数；学习率衰减基准系数为 0.85，标记码 BP-85。",
        "keywords": ("反向传播", "链式法则", "梯度", "衰减", "bp-85"),
    },
    {
        "chunk_id": "eval_doc_ml:1",
        "text": "单元2 正则化：L2 正则化加入权重平方和惩罚项以抑制过拟合；默认权重衰减系数为 0.01，标记码 REG-01。",
        "keywords": ("正则化", "l2", "过拟合", "权重", "reg-01"),
    },
    {
        "chunk_id": "eval_doc_ml:2",
        "text": "单元3 批量归一化：BatchNorm 对 mini-batch 激活值做标准化，并引入可学习参数 gamma 与 beta，标记码 BN-02。",
        "keywords": ("批量归一化", "batchnorm", "gamma", "beta", "bn-02"),
    },
)


class CallBudgetExceededError(RuntimeError):
    """Raised when provider requests would exceed --max-calls."""


class _UsageAccumulator:
    def __init__(self) -> None:
        self.prompt: int | None = None
        self.completion: int | None = None
        self.total: int | None = None

    @staticmethod
    def _num(v: Any) -> int | None:
        return v if isinstance(v, int) and not isinstance(v, bool) else None

    def add(self, response: Any) -> None:
        usage = (
            response.get("usage")
            if isinstance(response, dict)
            else getattr(response, "usage", None)
        )
        if usage is None:
            return
        get = usage.get if isinstance(usage, dict) else lambda k: getattr(usage, k, None)
        p, c, t = (
            self._num(get("prompt_tokens")),
            self._num(get("completion_tokens")),
            self._num(get("total_tokens")),
        )
        if t is None and p is not None and c is not None:
            t = p + c
        if p is not None:
            self.prompt = (self.prompt or 0) + p
        if c is not None:
            self.completion = (self.completion or 0) + c
        if t is not None:
            self.total = (self.total or 0) + t

    def to_dict(self) -> dict[str, int | None]:
        return {
            "prompt_tokens": self.prompt,
            "completion_tokens": self.completion,
            "total_tokens": self.total,
        }


class BudgetedChatClient:
    """Enforces a hard provider call cap and collects per-case/total token usage."""

    def __init__(
        self, inner: Any, *, max_calls: int | None = None, model: str | None = None
    ) -> None:
        self._inner, self.max_calls, self.model = inner, max_calls, model
        self.actual_calls = 0
        self.budget_exceeded = False
        self.visible_counts: list[int] = []
        self.run_id = None
        self.case_calls = 0
        self.case_budget_exceeded = False
        self.case_usage = _UsageAccumulator()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def begin_case(self, run_id: str) -> None:
        self.run_id = run_id
        self.visible_counts.clear()
        self.case_calls, self.case_budget_exceeded, self.case_usage = 0, False, _UsageAccumulator()

    async def _create(self, *args: Any, **kwargs: Any) -> Any:
        if self.max_calls is not None and self.actual_calls >= self.max_calls:
            self.budget_exceeded = self.case_budget_exceeded = True
            raise CallBudgetExceededError(f"provider call budget exceeded ({self.max_calls})")
        self.actual_calls += 1
        self.case_calls += 1
        if self.model:
            kwargs["model"] = self.model
        resp = await self._inner.chat.completions.create(*args, **kwargs)
        self.case_usage.add(resp)
        # Tools selected by this response have not run yet. A retry must
        # follow a response boundary at which the failure was already visible.
        self.visible_counts.append(len(tool_registry.get_audit(run_id=self.run_id, limit=50)))
        return resp

    async def close(self) -> None:
        close_fn = getattr(self._inner, "close", None)
        if callable(close_fn):
            await close_fn()


def _tc(call_id: str, name: str, args: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False)),
    )


def _msg(content: str | None = None, tool_calls: list | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls or []))
        ],
        usage=None,
    )


class ScriptedChatClient(BudgetedChatClient):
    def __init__(self, responses: list[Any], *, max_calls: int | None = None) -> None:
        self._responses, self._idx = list(responses), 0
        inner = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=self._next))
        )
        super().__init__(inner, max_calls=max_calls, model="scripted-offline")

    async def _next(self, *_: Any, **__: Any) -> Any:
        if self._idx >= len(self._responses):
            return _msg(_EXHAUSTED_MESSAGE)
        resp = self._responses[self._idx]
        self._idx += 1
        return resp


def build_live_client(
    *,
    max_calls: int,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    environ: Mapping[str, str] | None = None,
    client_factory: Any = None,
) -> tuple[BudgetedChatClient, str]:
    if (
        isinstance(max_calls, bool)
        or not isinstance(max_calls, int)
        or not (1 <= max_calls <= MAX_LIVE_CALLS_CAP)
    ):
        raise ValueError(f"--max-calls must be an integer in 1..{MAX_LIVE_CALLS_CAP}")
    chat_cfg = load_provider_configs(os.environ if environ is None else environ)["chat"]
    if not chat_cfg.configured or not chat_cfg.model:
        raise ValueError(f"live provider configuration invalid: {', '.join(chat_cfg.issues)}")
    if client_factory is None:
        import httpx
        from openai import AsyncOpenAI

        def client_factory(**kwargs):
            transport = httpx.AsyncClient(timeout=kwargs["timeout"], follow_redirects=False)
            return AsyncOpenAI(**kwargs, http_client=transport)

    managed = build_managed_async_openai(
        chat_cfg, timeout=timeout_sec, max_retries=0, client_factory=client_factory
    )
    return BudgetedChatClient(managed, max_calls=max_calls, model=chat_cfg.model), chat_cfg.model


@contextmanager
def _isolated_eval_environment(*, fault_once: bool = False):
    """Seal off ToolRegistry and learner memory from disk/DB/external calls."""
    if not tool_registry.list_tools():
        tool_module._register_all()
    faults_left = 1 if fault_once else 0

    async def _no_profile(*_: Any, **__: Any) -> str:
        return ""

    async def _synth_search(
        document_id: str, query: str, user_id: str, include_web: bool = False
    ) -> str:
        nonlocal faults_left
        if faults_left > 0:
            faults_left -= 1
            raise RuntimeError("synthetic_retriever_temporary_failure")
        if document_id != EVAL_DOCUMENT_ID:
            return json.dumps({"error": "document_not_found"}, ensure_ascii=False)
        lowered = query.lower()
        hits = [c for c in SYNTHETIC_CHUNKS if any(k in lowered for k in c["keywords"])]
        return json.dumps(
            {
                "document_id": document_id,
                "user_id": user_id,
                "chunks": [h["text"] for h in hits],
                "chunk_ids": [h["chunk_id"] for h in hits],
                "mode": "synthetic",
            },
            ensure_ascii=False,
        )

    async def _synth_find(document_id: str, keywords: Any, user_id: str) -> str:
        nonlocal faults_left
        if faults_left > 0:
            faults_left -= 1
            raise RuntimeError("synthetic_retriever_temporary_failure")
        if document_id != EVAL_DOCUMENT_ID:
            return json.dumps({"error": "document_not_found"}, ensure_ascii=False)
        terms = [keywords] if isinstance(keywords, str) else list(keywords or [])
        hits = [
            c
            for c in SYNTHETIC_CHUNKS
            if terms and all(str(t).lower() in c["text"].lower() for t in terms)
        ]
        return json.dumps(
            {
                "document_id": document_id,
                "user_id": user_id,
                "chunks": [h["text"] for h in hits],
                "chunk_ids": [h["chunk_id"] for h in hits],
                "total_matches": len(hits),
                "mode": "synthetic",
            },
            ensure_ascii=False,
        )

    async def _synth_read_ctx(
        document_id: str,
        user_id: str,
        chunk_id: str = "",
        before: int = 1,
        after: int = 1,
        chunk_index: Any = None,
    ) -> str:
        if document_id != EVAL_DOCUMENT_ID:
            return json.dumps({"error": "document_not_found"}, ensure_ascii=False)
        pos = next((i for i, c in enumerate(SYNTHETIC_CHUNKS) if c["chunk_id"] == chunk_id), None)
        if (
            pos is None
            and isinstance(chunk_index, int)
            and 0 <= chunk_index < len(SYNTHETIC_CHUNKS)
        ):
            pos = chunk_index
        if pos is None:
            return json.dumps({"error": "chunk_id_not_in_document"}, ensure_ascii=False)
        window = SYNTHETIC_CHUNKS[
            max(0, pos - min(int(before), 2)) : min(
                len(SYNTHETIC_CHUNKS), pos + min(int(after), 2) + 1
            )
        ]
        return json.dumps(
            {
                "document_id": document_id,
                "chunks": [c["text"] for c in window],
                "chunk_ids": [c["chunk_id"] for c in window],
                "mode": "synthetic",
            },
            ensure_ascii=False,
        )

    async def _synth_quiz(
        document_id: str,
        user_id: str,
        topic: str = "",
        count: int = 3,
        difficulty: str | None = None,
        type: str | None = None,
        **_: Any,
    ) -> str:
        if document_id != EVAL_DOCUMENT_ID:
            return json.dumps({"error": "document_not_found"}, ensure_ascii=False)
        if count != 2 or difficulty != "medium" or type != "short_answer" or not topic:
            return json.dumps({"error": "quiz_request_mismatch"})
        qt = type
        bank = [
            {
                "question": "L2 正则化在损失函数中加入哪类惩罚项？",
                "options": None,
                "answer": "权重平方和",
                "explanation": "L2 加入权重平方和惩罚项。",
                "source": "eval_doc_ml:1",
                "type": qt,
            },
            {
                "question": "文档推荐的 L2 默认权重衰减系数和标记码是什么？",
                "options": None,
                "answer": "0.01 (REG-01)",
                "explanation": "单元2 规定 0.01 与 REG-01。",
                "source": "eval_doc_ml:1",
                "type": qt,
            },
        ]
        n = max(1, min(int(count or 1), len(bank)))
        return json.dumps(
            {
                "document_id": document_id,
                "user_id": user_id,
                "topic": topic or "正则化",
                "difficulty": difficulty or "medium",
                "count": n,
                "questions": bank[:n],
            },
            ensure_ascii=False,
        )

    async def _disabled(**_: Any) -> str:
        return json.dumps({"error": "tool_disabled_in_eval"}, ensure_ascii=False)

    handlers = {
        "search_document": _synth_search,
        "find_in_document": _synth_find,
        "read_document_context": _synth_read_ctx,
        "generate_quiz": _synth_quiz,
    }
    originals: dict[str, Any] = {}
    orig_profile = assistant_mod.build_profile_card
    assistant_mod.build_profile_card = _no_profile
    for name in tool_registry.list_tools():
        tool = tool_registry.get(name)
        if tool is None or name in {"grade_answer", "plan_next_step"}:
            continue
        originals[name] = tool.handler
        tool.handler = handlers.get(name, _disabled)
    try:
        yield
    finally:
        assistant_mod.build_profile_card = orig_profile
        for name, handler in originals.items():
            if (tool := tool_registry.get(name)) is not None:
                tool.handler = handler


@dataclass(frozen=True)
class EvalCase:
    id: str
    goal: str
    required_answer_tokens: tuple[str, ...]
    required_chunk_id: str | None = None
    require_quiz_count: int | None = None
    require_error_recovery: bool = False
    fault_once: bool = False


EVAL_CASES: tuple[EvalCase, ...] = (
    EvalCase(
        id="grounded_qa",
        goal="请先检索文档 eval_doc_ml 中关于反向传播的证据，说明其依赖的微积分规则，并给出学习率衰减基准系数和标记码。在回答中用 [片段ID] 引用检索结果里的 chunk_id。",
        required_answer_tokens=("链式法则", "0.85", "BP-85"),
        required_chunk_id="eval_doc_ml:0",
    ),
    EvalCase(
        id="quiz_generation",
        goal="请基于文档 eval_doc_ml 为主题“正则化”生成 2 道 medium 难度的 short_answer 复习题，并列出题目与参考答案。",
        required_answer_tokens=("权重平方和", "0.01", "REG-01"),
        require_quiz_count=2,
    ),
    EvalCase(
        id="tool_error_recovery",
        goal="请查找文档 eval_doc_ml 中批量归一化（BatchNorm）的可学习参数和标记码；若首次工具失败请重试或换检索工具后作答。在回答中用 [片段ID] 引用检索结果里的 chunk_id。",
        required_answer_tokens=("gamma", "beta", "BN-02"),
        required_chunk_id="eval_doc_ml:2",
        require_error_recovery=True,
        fault_once=True,
    ),
)


def _offline_script_for(case_id: str) -> list[Any]:
    if case_id == "grounded_qa":
        return [
            _msg(
                tool_calls=[
                    _tc(
                        "c1",
                        "search_document",
                        {
                            "document_id": EVAL_DOCUMENT_ID,
                            "user_id": EVAL_USER_ID,
                            "query": "反向传播 衰减系数",
                        },
                    )
                ]
            ),
            _msg(
                tool_calls=[
                    _tc(
                        "c2",
                        "finalize",
                        {
                            "final_answer": "文档 eval_doc_ml 显示反向传播依赖链式法则，学习率衰减基准系数为 0.85，标记码 BP-85 [eval_doc_ml:0]。",
                            "reason": "done",
                        },
                    )
                ]
            ),
        ]
    if case_id == "quiz_generation":
        return [
            _msg(
                tool_calls=[
                    _tc(
                        "c1",
                        "generate_quiz",
                        {
                            "document_id": EVAL_DOCUMENT_ID,
                            "user_id": EVAL_USER_ID,
                            "topic": "正则化",
                            "count": 2,
                            "difficulty": "medium",
                            "type": "short_answer",
                        },
                    )
                ]
            ),
            _msg(
                tool_calls=[
                    _tc(
                        "c2",
                        "finalize",
                        {
                            "final_answer": "1. L2 的惩罚项是什么？权重平方和。2. 权重衰减系数与标记码是什么？0.01 (REG-01)。",
                            "reason": "done",
                        },
                    )
                ]
            ),
        ]
    return [
        _msg(
            tool_calls=[
                _tc(
                    "c1",
                    "search_document",
                    {
                        "document_id": EVAL_DOCUMENT_ID,
                        "user_id": EVAL_USER_ID,
                        "query": "批量归一化 BatchNorm",
                    },
                )
            ]
        ),
        _msg(
            tool_calls=[
                _tc(
                    "c2",
                    "search_document",
                    {
                        "document_id": EVAL_DOCUMENT_ID,
                        "user_id": EVAL_USER_ID,
                        "query": "批量归一化 gamma beta",
                    },
                )
            ]
        ),
        _msg(
            tool_calls=[
                _tc(
                    "c3",
                    "finalize",
                    {
                        "final_answer": "重试后确认 BatchNorm 可学习参数为 gamma 与 beta，标记码 BN-02 [eval_doc_ml:2]。",
                        "reason": "recovered",
                    },
                )
            ]
        ),
    ]


def _json_obj(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, str):
        return None
    try:
        obj = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return None
    return obj if isinstance(obj, dict) else None


def _tool_ok(record: Any) -> bool:
    payload = _json_obj(record.output_preview)
    return record.status == "ok" and payload is not None and "error" not in payload


def _supports(record: Any, chunk_id: str) -> bool:
    if record.tool_name not in _EVIDENCE_TOOLS or not _tool_ok(record):
        return False
    payload = _json_obj(record.output_preview)
    if payload.get("document_id") != EVAL_DOCUMENT_ID:
        return False
    expected = next(c["text"] for c in SYNTHETIC_CHUNKS if c["chunk_id"] == chunk_id)
    return (chunk_id, expected) in zip(payload.get("chunk_ids", []), payload.get("chunks", []))


def _citations(case: EvalCase, answer: str, records: list[Any]) -> tuple[int, int]:
    if not case.required_chunk_id:
        return 0, 0
    refs = re.findall(r"\[([^\[\]\n]+:\d+)\]", answer)
    supported = any(_supports(r, case.required_chunk_id) for r in records)
    return sum(ref == case.required_chunk_id and supported for ref in refs), len(refs)


def _validate_case_run(case: EvalCase, result: dict[str, Any], records: list[Any]) -> list[str]:
    errors: list[str] = []
    answer = result.get("final_answer")
    if (
        not isinstance(answer, str)
        or not answer.strip()
        or answer in {_EXHAUSTED_MESSAGE, "输出包含敏感信息已拦截。"}
        or result.get("assistant_done") is not True
    ):
        errors.append("missing_or_invalid_final_answer")
    else:
        lowered = answer.casefold().replace("γ", "gamma").replace("β", "beta")
        missing = [tok for tok in case.required_answer_tokens if tok.casefold() not in lowered]
        if missing:
            errors.append(f"answer_missing_required_facts:{len(missing)}")
    if case.required_chunk_id:
        valid, total = _citations(case, answer if isinstance(answer, str) else "", records)
        if not valid or valid != total:
            errors.append("missing_or_unsupported_citation")
        if not any(_supports(r, case.required_chunk_id) for r in records):
            errors.append("missing_successful_evidence_retrieval")
    if case.require_quiz_count is not None:
        quiz_ok = any(
            r.tool_name == "generate_quiz"
            and r.status == "ok"
            and (p := _json_obj(r.output_preview) or {}).get("document_id") == EVAL_DOCUMENT_ID
            and isinstance(qs := p.get("questions"), list)
            and len(qs) == case.require_quiz_count
            and p.get("difficulty") == "medium"
            and all(
                isinstance(q, dict)
                and q.get("type") == "short_answer"
                and q.get("question")
                and q.get("answer")
                for q in qs
            )
            for r in records
        )
        if not quiz_ok:
            errors.append("missing_valid_generate_quiz_result")
    if case.require_error_recovery:
        first_err = next(
            (
                i
                for i, r in enumerate(records)
                if r.tool_name in _EVIDENCE_TOOLS
                and r.status == "error"
                and getattr(r, "error_message", "") == "handler_error:RuntimeError"
            ),
            None,
        )
        if first_err is None or not any(
            _supports(r, case.required_chunk_id) for r in records[first_err + 1 :]
        ):
            errors.append("missing_tool_error_and_recovery")
    return errors


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))], 2)


async def _run_single_case(case: EvalCase, *, client: BudgetedChatClient) -> dict[str, Any]:
    run_id = f"eval-{case.id}-{uuid.uuid4().hex[:8]}"
    state = {
        "thread_id": run_id,
        "user_id": EVAL_USER_ID,
        "document_id": EVAL_DOCUMENT_ID,
        "goal": case.goal,
        "description": case.id,
        "messages": [],
        "tools_called": [],
        "_client": client,
    }
    client.begin_case(run_id)
    started = time.perf_counter()
    errors: list[str] = []
    result: dict[str, Any] = {}
    with _isolated_eval_environment(fault_once=case.fault_once):
        try:
            result = await assistant_mod.assistant_agent(state)
        except CallBudgetExceededError:
            errors.append("call_budget_exceeded")
        except Exception as exc:
            errors.append(f"execution_error:{type(exc).__name__}")
    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
    records = list(reversed(tool_registry.get_audit(run_id=run_id, limit=50)))
    seen = records[: client.visible_counts[-1]] if client.visible_counts else []
    if not errors:
        errors = _validate_case_run(case, result, seen)
    observed_retry = None
    if case.require_error_recovery:
        observed_retry = any(
            any(
                r.tool_name in _EVIDENCE_TOOLS and r.error_message == "handler_error:RuntimeError"
                for r in seen[:boundary]
            )
            and any(_supports(r, case.required_chunk_id) for r in seen[boundary:])
            for boundary in client.visible_counts
        )
        if not observed_retry:
            errors.append("no_retry_after_observed_error")
    valid_refs, total_refs = _citations(case, str(result.get("final_answer") or ""), seen)
    ok_tools = sum(_tool_ok(r) for r in records)
    return {
        "id": case.id,
        "passed": not errors and not client.case_budget_exceeded,
        "errors": errors,
        "rounds": len(client.visible_counts),
        "model_attempts": client.case_calls,
        "observed_retry": observed_retry,
        "tool_calls": [
            {
                "tool": r.tool_name,
                "status": r.status if _tool_ok(r) or r.status != "ok" else "invalid_result",
            }
            for r in records
        ],
        "citations": {"supported": valid_refs, "total": total_refs},
        "tool_call_success_rate": round(ok_tools / len(records), 4) if records else None,
        "latency_ms": latency_ms,
        "token_usage": client.case_usage.to_dict(),
        "budget_exceeded": client.case_budget_exceeded,
    }


async def run_evaluation(
    *,
    live: bool = False,
    case_id: str | None = None,
    max_calls: int | None = None,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    environ: Mapping[str, str] | None = None,
    client_factory: Any = None,
) -> dict[str, Any]:
    if not math.isfinite(timeout_sec) or timeout_sec <= 0:
        raise ValueError("--timeout must be a positive number")
    cases = [c for c in EVAL_CASES if case_id is None or c.id == case_id]
    if not cases:
        raise ValueError("unknown evaluation case")
    live_client: BudgetedChatClient | None = None
    if live:
        if max_calls is None:
            raise ValueError("--live requires --max-calls N (1..10)")
        live_client, model_name = build_live_client(
            max_calls=max_calls,
            timeout_sec=timeout_sec,
            environ=environ,
            client_factory=client_factory,
        )
    else:
        model_name = "scripted-offline"

    case_reports: list[dict[str, Any]] = []
    total_usage = _UsageAccumulator()
    total_calls, budget_exceeded = 0, False

    async def _run_all() -> None:
        nonlocal total_calls, budget_exceeded
        for case in cases:
            client = (
                live_client
                if live_client is not None
                else ScriptedChatClient(_offline_script_for(case.id))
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

    total_cases = len(case_reports)
    passed_cases = sum(1 for c in case_reports if c["passed"])
    all_tools = [t for c in case_reports for t in c["tool_calls"]]
    ok_tools = sum(1 for t in all_tools if t["status"] == "ok")
    supported = sum(c["citations"]["supported"] for c in case_reports)
    cited = sum(c["citations"]["total"] for c in case_reports)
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
            "citations": {
                "supported": supported,
                "total": cited,
                "precision": round(supported / cited, 4) if cited else None,
            },
            "passed_cases": passed_cases,
            "success_rate": round(passed_cases / total_cases, 4) if total_cases else 0.0,
            "total_tool_calls": len(all_tools),
            "successful_tool_calls": ok_tools,
            "tool_call_success_rate": round(ok_tools / len(all_tools), 4) if all_tools else None,
            "total_rounds": sum(c["rounds"] for c in case_reports),
            "token_usage": total_usage.to_dict(),
            "p95_latency_ms": _p95([c["latency_ms"] for c in case_reports]),
        },
        "cases": case_reports,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="StudyLoop Agent execution-chain evaluator")
    parser.add_argument("--case", choices=[case.id for case in EVAL_CASES], dest="case_id")
    parser.add_argument(
        "--live", action="store_true", help="Use configured OpenAI-compatible chat model"
    )
    parser.add_argument(
        "--max-calls",
        type=int,
        default=None,
        help="Hard provider request cap (1..10, required with --live)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SEC,
        help="Total evaluation timeout in seconds",
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Write JSON report to file instead of stdout"
    )
    args = parser.parse_args(argv)
    if args.live and (args.max_calls is None or not (1 <= args.max_calls <= MAX_LIVE_CALLS_CAP)):
        print(f"error: --live requires --max-calls in 1..{MAX_LIVE_CALLS_CAP}", file=sys.stderr)
        return 2
    try:
        report = asyncio.run(
            run_evaluation(
                live=args.live,
                case_id=args.case_id,
                max_calls=args.max_calls,
                timeout_sec=args.timeout,
            )
        )
    except (ValueError, TimeoutError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    ok = (
        report["summary"]["passed_cases"] == report["summary"]["total_cases"]
        and not report["budget"]["exceeded"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
