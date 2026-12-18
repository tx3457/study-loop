"""
Deterministic React Tutor Agent demo.

This script does not call a real LLM or vector database. It injects a fake
tool-calling client and fake tool handlers, but still exercises the real
assistant_agent -> run_tool_round -> ToolRegistry path.

Run:
  python scripts/demo_react_tutor_agent.py
"""
import asyncio
import json
import os
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Imports create OpenAI-compatible clients, but this deterministic demo injects
# a fake client and never performs network I/O. Defaults keep the demo runnable
# without a real provider key and make accidental calls fail locally.
os.environ.setdefault("LLM_API_KEY", "deterministic-demo-only")
os.environ.setdefault("LLM_BASE_URL", "http://127.0.0.1:9/v1")
os.environ.setdefault("LLM_MODEL", "deterministic-demo-only")
os.environ.setdefault("STRUCTURED_API_KEY", "deterministic-demo-only")
os.environ.setdefault("STRUCTURED_BASE_URL", "http://127.0.0.1:9/v1")
os.environ.setdefault("STRUCTURED_MODEL", "deterministic-demo-only")
os.environ.setdefault("EMBEDDING_API_KEY", "deterministic-demo-only")
os.environ.setdefault("EMBEDDING_BASE_URL", "http://127.0.0.1:9/v1")
os.environ.setdefault("LLM_EMBEDDING_MODEL", "deterministic-demo-only")

import services.tools as tool_module
from agents.assistant_agent import assistant_agent
from services.tool_registry import tool_registry

DEMO_USER_ID = "demo_user"
DEMO_DOCUMENT_ID = "demo_doc"
EXPECTED_DEMO_TOOLS = (
    "search_document",
    "generate_quiz",
    "grade_answer",
    "plan_next_step",
)
_EXHAUSTED_MESSAGE = "DEMO: fake client exhausted."


def _tool_call(call_id: str, name: str, args: dict):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(
            name=name,
            arguments=json.dumps(args, ensure_ascii=False),
        ),
    )


def _assistant_message(content: str | None = None, tool_calls: list | None = None):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=tool_calls or [])
            )
        ]
    )


class _FakeCompletions:
    def __init__(self, responses: list):
        self._responses = responses
        self._index = 0

    async def create(self, *_, **__):
        if self._index >= len(self._responses):
            return _assistant_message(_EXHAUSTED_MESSAGE)
        response = self._responses[self._index]
        self._index += 1
        return response


class _FakeClient:
    def __init__(self, responses: list):
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=_FakeCompletions(responses).create)
        )


async def _fake_search_document(
    document_id: str,
    query: str,
    user_id: str,
    include_web: bool = False,
) -> str:
    return json.dumps(
        {
            "chunks": [
                "反向传播通过链式法则把损失函数梯度从输出层传回每一层参数。",
                "复习时重点区分前向计算、损失计算、梯度回传和参数更新。",
            ],
            "document_id": document_id,
            "query": query,
            "user_id": user_id,
            "mode": "fake_retriever",
        },
        ensure_ascii=False,
    )


async def _fake_generate_quiz(
    document_id: str,
    user_id: str,
    topic: str = "",
    count: int = 1,
    difficulty: str = "medium",
    type: str = "short_answer",
    *,
    difficulty_explicit: bool | None = None,
    type_explicit: bool | None = None,
) -> str:
    return json.dumps(
        {
            "questions": [
                {
                    "question": "反向传播主要依赖哪条微积分规则来计算各层梯度？",
                    "options": None,
                    "answer": "链式法则",
                    "explanation": "链式法则可以把复合函数的梯度逐层拆开并向前一层传播。",
                    "source": "fake course material",
                    "type": type,
                }
            ],
            "document_id": document_id,
            "topic": topic,
            "user_id": user_id,
            "difficulty": difficulty,
            "count": count,
        },
        ensure_ascii=False,
    )


async def _fake_plan_next_step(
    profile: dict | str | None = None,
    last_result: dict | str | None = None,
) -> str:
    result_dict = last_result if isinstance(last_result, dict) else {}
    return json.dumps(
        {
            "action": "advance",
            "recommendation": "下一步做 2 道包含多层复合函数的梯度推导题。",
            "focus": ["链式法则", "梯度回传"],
            "based_on_score": result_dict.get("score", 1.0),
        },
        ensure_ascii=False,
    )


@contextmanager
def _patched_demo_tools(overrides: dict | None = None):
    replacements = {
        "search_document": _fake_search_document,
        "generate_quiz": _fake_generate_quiz,
        "plan_next_step": _fake_plan_next_step,
    }
    if overrides:
        replacements.update(overrides)
    if not tool_registry.list_tools():
        tool_module._register_all()
    originals = {}
    for name, handler in replacements.items():
        tool = tool_registry.get(name)
        if tool is None:
            raise RuntimeError(f"missing registered tool: {name}")
        originals[name] = tool.handler
        tool.handler = handler
    try:
        yield
    finally:
        for name, handler in originals.items():
            tool = tool_registry.get(name)
            if tool is not None:
                tool.handler = handler


def _build_demo_responses(
    user_id: str = DEMO_USER_ID,
    document_id: str = DEMO_DOCUMENT_ID,
) -> list:
    grade_result = {
        "question": "反向传播主要依赖哪条微积分规则来计算各层梯度？",
        "user_answer": "链式法则",
        "correct_answer": "链式法则",
        "is_correct": True,
        "score": 1.0,
        "feedback": "回答正确，可以进入下一步。",
        "knowledge_gap": None,
    }
    profile_snapshot = {
        "user_id": user_id,
        "document_id": document_id,
        "score": 1.0,
        "mastery": 0.74,
        "weak_points_added": [],
    }
    return [
        _assistant_message(tool_calls=[_tool_call("c1", "search_document", {
            "document_id": document_id,
            "query": "反向传播 链式法则",
            "user_id": user_id,
        })]),
        _assistant_message(tool_calls=[_tool_call("c2", "generate_quiz", {
            "document_id": document_id,
            "topic": "反向传播",
            "user_id": user_id,
            "count": 1,
            "difficulty": "medium",
            "type": "short_answer",
        })]),
        _assistant_message(tool_calls=[_tool_call("c3", "grade_answer", {
            "question": grade_result["question"],
            "answer": grade_result["user_answer"],
            "correct_answer": grade_result["correct_answer"],
            "evidence": "反向传播通过链式法则把梯度逐层传回。",
            "explanation": "链式法则用于复合函数求导。",
            "question_type": "short_answer",
        })]),
        _assistant_message(tool_calls=[_tool_call("c4", "plan_next_step", {
            "profile": profile_snapshot,
            "last_result": grade_result,
        })]),
        _assistant_message(tool_calls=[_tool_call("c5", "finalize", {
            "final_answer": (
                "已基于课程材料生成 1 道反向传播复习题，批改结果为正确；"
                "建议下一步练习多层复合函数的梯度推导。"
            ),
            "reason": "检索、复习题、批改和下一步计划均已完成",
        })]),
    ]


def _parse_json_dict(raw: object) -> dict | None:
    if not isinstance(raw, str):
        return None
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _extract_tool_transcript(messages: list) -> tuple[list[dict], list[dict]]:
    calls_by_id: dict[str, dict] = {}
    ordered_calls: list[dict] = []
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                call_id = tc.get("id")
                fn = tc.get("function") or {}
                name = fn.get("name")
                if call_id and name:
                    entry = {
                        "call_id": call_id,
                        "name": name,
                        "raw_arguments": fn.get("arguments"),
                        "response": None,
                    }
                    calls_by_id[call_id] = entry
                    ordered_calls.append(entry)
        elif role == "tool":
            call_id = msg.get("tool_call_id")
            if call_id in calls_by_id:
                calls_by_id[call_id]["response"] = msg.get("content")
    finalize_entries = [entry for entry in ordered_calls if entry["name"] == "finalize"]
    return ordered_calls, finalize_entries


def _validate_tool_observation(
    tool_name: str,
    payload: dict | None,
    *,
    user_id: str,
    document_id: str,
) -> str | None:
    if payload is None:
        return f"{tool_name} observation is not a JSON object"
    if "error" in payload:
        return f"{tool_name} observation reported error: {payload.get('error')}"
    if tool_name == "search_document":
        chunks = payload.get("chunks")
        if not (
            isinstance(chunks, list)
            and chunks
            and all(isinstance(c, str) and c.strip() for c in chunks)
        ):
            return "search_document observation missing non-empty chunks"
        if payload.get("document_id") != document_id or payload.get("user_id") != user_id:
            return "search_document observation context mismatch"
    elif tool_name == "generate_quiz":
        questions = payload.get("questions")
        if not (
            isinstance(questions, list)
            and questions
            and isinstance(questions[0], dict)
            and str(questions[0].get("question") or "").strip()
            and str(questions[0].get("answer") or "").strip()
        ):
            return "generate_quiz observation missing valid questions"
        if payload.get("document_id") != document_id or payload.get("user_id") != user_id:
            return "generate_quiz observation context mismatch"
    elif tool_name == "grade_answer":
        score = payload.get("score")
        if (
            payload.get("is_correct") is not True
            or isinstance(score, bool)
            or not isinstance(score, (int, float))
            or score != 1.0
            or not str(payload.get("feedback") or "").strip()
        ):
            return "grade_answer observation invalid"
    elif tool_name == "plan_next_step":
        if (
            not str(payload.get("action") or "").strip()
            or not str(payload.get("recommendation") or "").strip()
        ):
            return "plan_next_step observation missing action or recommendation"
    return None


def _validate_demo_run(
    result: dict,
    records: list,
    *,
    user_id: str,
    document_id: str,
    expected_tools: tuple[str, ...] = EXPECTED_DEMO_TOOLS,
) -> tuple[str, list[str]]:
    expected = list(expected_tools)
    errors: list[str] = []
    ordered_calls, finalize_entries = _extract_tool_transcript(result.get("messages") or [])
    business_entries = [entry for entry in ordered_calls if entry["name"] != "finalize"]

    bad_records = [
        f"{r.tool_name}(status={r.status}, error={r.error_message})"
        for r in records
        if r.status != "ok"
    ]
    if bad_records:
        errors.append(f"business tool execution failed: {', '.join(bad_records)}")

    for record in records:
        if record.status == "ok" and not (
            isinstance(record.output_preview, str) and record.output_preview.strip()
        ):
            errors.append(f"{record.tool_name} missing output_preview")

    audit_tools = [record.tool_name for record in records]
    transcript_tools = [entry["name"] for entry in business_entries]
    if audit_tools != expected:
        errors.append(
            f"unexpected audit tool order: expected {expected}, got {audit_tools}"
        )
    if transcript_tools != expected:
        errors.append(
            f"unexpected transcript tool order: expected {expected}, got {transcript_tools}"
        )
    if result.get("tools_called") != expected:
        errors.append(
            f"unexpected tools_called: expected {expected}, got {result.get('tools_called')}"
        )

    for entry in business_entries:
        obs_error = _validate_tool_observation(
            entry["name"],
            _parse_json_dict(entry.get("response")),
            user_id=user_id,
            document_id=document_id,
        )
        if obs_error:
            errors.append(obs_error)

    final_answer = result.get("final_answer")
    has_valid_answer = (
        isinstance(final_answer, str)
        and bool(final_answer.strip())
        and final_answer != _EXHAUSTED_MESSAGE
        and final_answer != "输出包含敏感信息已拦截。"
    )
    if not finalize_entries:
        finalize_status = "incomplete"
        errors.append("agent did not complete via finalize")
    else:
        last_finalize = finalize_entries[-1]
        fin_resp = last_finalize.get("response")
        fin_resp_payload = _parse_json_dict(fin_resp)
        fin_args = _parse_json_dict(last_finalize.get("raw_arguments"))
        if fin_resp_payload is not None and "error" in fin_resp_payload:
            finalize_status = "blocked"
            errors.append(
                f"finalize blocked: {fin_resp_payload.get('reason') or fin_resp_payload.get('error')}"
            )
        elif fin_resp != "Acknowledged." or result.get("assistant_done") is not True:
            finalize_status = "incomplete"
            errors.append("finalize did not complete")
        elif (
            not has_valid_answer
            or not isinstance(fin_args, dict)
            or fin_args.get("final_answer") != final_answer
        ):
            finalize_status = "error"
            errors.append("missing or invalid final_answer")
        elif len(finalize_entries) > 1:
            finalize_status = "error"
            errors.append("unexpected multiple finalize calls")
        else:
            finalize_status = "ok"

    return finalize_status, errors


async def run_demo(
    *,
    responses: list | None = None,
    user_id: str = DEMO_USER_ID,
    document_id: str = DEMO_DOCUMENT_ID,
    run_id: str | None = None,
    handler_overrides: dict | None = None,
) -> tuple[dict, list]:
    active_run_id = run_id or f"demo-react-tutor-agent-{uuid.uuid4().hex[:8]}"
    demo_responses = (
        list(responses)
        if responses is not None
        else _build_demo_responses(user_id=user_id, document_id=document_id)
    )
    state = {
        "thread_id": active_run_id,
        "user_id": user_id,
        "document_id": document_id,
        "goal": "根据课程材料帮我复习反向传播，并批改我的答案：链式法则。",
        "description": "复习反向传播",
        "messages": [],
        "tools_called": [],
        "_client": _FakeClient(demo_responses),
    }

    with _patched_demo_tools(handler_overrides):
        result = await assistant_agent(state)

    records = list(reversed(tool_registry.get_audit(run_id=active_run_id, limit=20)))
    finalize_status, errors = _validate_demo_run(
        result,
        records,
        user_id=user_id,
        document_id=document_id,
    )

    print("ReactTutorAgent deterministic trace")
    print("=" * 42)
    for index, record in enumerate(records, 1):
        print(f"{index}. action=tool tool={record.tool_name} status={record.status}")
        print(f"   args={json.dumps(record.arguments, ensure_ascii=False)}")
        print(f"   observation={record.output_preview}")
    print(f"{len(records) + 1}. action=finalize tool=finalize status={finalize_status}")
    print(f"   final_answer={result.get('final_answer')}")
    print(f"tools_called={result.get('tools_called')}")

    if errors:
        raise RuntimeError("ReactTutorAgent demo failed: " + "; ".join(errors))
    return result, records


async def main() -> None:
    await run_demo(run_id="demo-react-tutor-agent")


if __name__ == "__main__":
    asyncio.run(main())
