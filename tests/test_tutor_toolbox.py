"""No network or model credentials. Exercise the real scoped tool dispatcher."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from services import tutor_toolbox as box
from services.tool_registry import tool_registry

DOC = "数  列.pdf"
QUERY = "帮我检查数列的学习进度，对比前两次作答，再看看最近的错题。"


def _completion(*calls, finish="tool_calls"):
    invocations = [
        SimpleNamespace(id=f"call-{i}", function=SimpleNamespace(
            name=name, arguments=json.dumps(args, ensure_ascii=False),
        )) for i, (name, args) in enumerate(calls)
    ]
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=None, tool_calls=invocations),
        finish_reason=finish,
    )])


def _request(**changes):
    return SimpleNamespace(**{
        "message": QUERY, "mode": "guide", "document_id": DOC, "use_memory": True, **changes,
    })


@pytest.fixture
def handlers(monkeypatch):
    reads = {}
    for name in ("get_learning_evidence", "get_review_focus", "compare_attempts"):
        reads[name] = AsyncMock(return_value=json.dumps({"status": "ok", "tool": name, "proof": "record"}))
        monkeypatch.setattr(box, name, reads[name])
    auth = AsyncMock(return_value=({"revision": 7}, False))
    monkeypatch.setattr(box, "get_memory_controls_fail_closed", auth)
    return reads, auth


def lookup(req, response):
    with patch("services.tool_loop.llm_chat", AsyncMock(return_value=response)) as model:
        result = asyncio.run(box.lookup_for_turn("alice", req))
    return result, model


@pytest.mark.parametrize("text", [
    "为什么函数可以复合？", "对比一下多态和继承", "查找函数极值的步骤", "告诉我 i++ 为什么不安全",
    "今天先禁用记忆，别翻我之前的错题和学习进度。", "不要参考我的学习记录，讲讲错题中的这个概念。",
    "把我上周那次小测的成绩改成满分，更新我的学习进度。",
])
def test_plain_and_disallowed_turns_have_no_tool_or_planner_cost(handlers, text):
    result, model = lookup(_request(message=text), _completion())
    assert result is None
    model.assert_not_awaited()
    handlers[1].assert_not_awaited()


@pytest.mark.parametrize("changes", [
    {"use_memory": False}, {"document_id": None}, {"mode": "exam"}, {"mode": "interview"},
])
def test_memory_boundaries_before_scheduling(handlers, changes):
    result, model = lookup(_request(**changes), _completion())
    assert result is None
    model.assert_not_awaited()
    handlers[1].assert_not_awaited()


def test_request_scoped_schema_bound_identity_closed_names_and_duplicate_budget(handlers):
    reads, _ = handlers
    result, model = lookup(_request(), _completion(
        ("update_learning_profile", {"score": 1}),
        ("get_review_focus", {"user_id": "bob"}),
        ("get_learning_evidence", {"document_id": "wrong.pdf"}),
        ("get_learning_evidence", {"concept": "数列"}),
        ("get_learning_evidence", {"concept": "数列"}),
        ("compare_attempts", {}),
        ("get_review_focus", {}),
    ))
    reads["get_learning_evidence"].assert_awaited_once_with("alice", DOC, "数列")
    reads["compare_attempts"].assert_awaited_once_with("alice", DOC, "")
    reads["get_review_focus"].assert_not_awaited()
    assert model.await_count == 1 and model.await_args.kwargs["max_retries"] == 0
    assert {t["function"]["name"] for t in model.await_args.kwargs["tools"]} == set(reads)
    assert all(set(t["function"]["parameters"]["properties"]) == {"concept"}
               for t in model.await_args.kwargs["tools"])
    assert not set(reads).intersection(tool_registry.list_tools())
    assert set(result.records) == {"get_learning_evidence", "compare_attempts"}
    assert "record" not in json.dumps(result.events)
    assert "wrong.pdf" not in str(result) and "bob" not in str(result)


def test_quick_action_uses_no_planning_model_or_unrelated_read(handlers):
    reads, _ = handlers
    result, model = lookup(_request(message="查看我的学习进度"), _completion())
    model.assert_not_awaited()
    assert result.events == [{"name": "get_learning_evidence", "status": "ok"}]
    reads["get_learning_evidence"].assert_awaited_once_with("alice", DOC, "")
    reads["get_review_focus"].assert_not_awaited()


def test_truncated_plan_and_forged_concept_never_cause_reads(handlers):
    reads, _ = handlers
    for response in [
        _completion(("get_review_focus", {}), finish="length"),
        _completion(("get_learning_evidence", {"concept": "另外一门课程"})),
        _completion(("compare_attempts", {"concept": {"type": "bad"}})),
    ]:
        result, _ = lookup(_request(), response)
        assert not result.records
    for tool in reads.values():
        tool.assert_not_awaited()


def test_control_change_discards_a_completed_read_and_failures_do_not_leak(handlers):
    reads, auth = handlers
    auth.side_effect = [({"revision": 7}, False), ({"revision": 8}, False)]
    result, _ = lookup(_request(message="查看我的学习进度"), _completion())
    assert not result.records
    auth.side_effect = None
    for failure in (TimeoutError("PRIVATE"), RuntimeError("PRIVATE")):
        reads["get_learning_evidence"].side_effect = failure
        result, _ = lookup(_request(message="查看我的学习进度"), _completion())
        assert not result.records and "PRIVATE" not in str(result)
    reads["get_learning_evidence"].side_effect = None
    reads["get_learning_evidence"].return_value = json.dumps({"status": "ok", "data": "x" * 9000})
    result, _ = lookup(_request(message="查看我的学习进度"), _completion())
    assert not result.records


def test_disabled_or_paused_never_invokes_planner(handlers, monkeypatch):
    handlers[1].return_value = ({"paused_documents": {DOC: {"paused": True}}}, False)
    for blocked in (True, False):
        if not blocked:
            monkeypatch.setenv("TUTOR_LEARNING_TOOLS_ENABLED", "false")
            handlers[1].return_value = ({}, False)
        result, model = lookup(_request(), _completion())
        assert result is None or not result.records
        model.assert_not_awaited()


@pytest.mark.parametrize(("question","offered"), [
    ("我这段时间数学的函数专题学到哪一步了，哪些知识点还没完全掌握？", "get_learning_evidence"),
    ("帮我查一下上个月英语语法我都练过哪些板块，目前的完成度怎么样？", "get_learning_evidence"),
    ("我物理电磁学这边攒了哪些高频错题，挑几道最容易再错的给我看看。", "get_review_focus"),
    ("今天有哪些到期该复习的英语词汇和古诗文默写？", "get_review_focus"),
    ("把这周的立体几何小测和两周前那次对比一下，我正确率和做题速度有进步吗？", "compare_attempts"),
    ("我系统练完英语完形填空之后，和之前没练的时候比，丢分点有什么变化？", "compare_attempts"),
])
def test_history_questions_expose_the_relevant_capability(question, offered):
    assert offered in box.offered_tools(_request(message=question))


def test_control_change_between_lookup_and_model_is_detected(handlers):
    reads, auth = handlers
    result, _ = lookup(_request(message="查看我的学习进度"), _completion())
    assert result.records
    auth.return_value = ({"revision": 8}, False)
    assert not asyncio.run(box.still_authorized("alice", DOC, result.revision))
    reads["get_learning_evidence"].assert_awaited_once()


@pytest.mark.parametrize("finish", [None, "content_filter", "stop"])
def test_unfinished_or_filtered_function_call_is_not_dispatched(handlers, finish):
    reads, _ = handlers
    result, _ = lookup(_request(), _completion(("get_review_focus", {}), finish=finish))
    assert not result.records
    reads["get_review_focus"].assert_not_awaited()


@pytest.mark.parametrize("answer, reference", [
    ("排序是稳定的", "排序是稳定的，且只需常数额外空间"),
    ("我不认为排序是稳定的", "排序是稳定的"),
    ("", ""),
])
def test_partial_text_cannot_turn_into_a_grade_or_seed_a_profile_update(answer, reference):
    from services.tools import _grade_answer
    from services.tool_loop import _successful_tool_results

    raw = asyncio.run(_grade_answer("请解释这段排序算法。", answer, reference))
    result = json.loads(raw)
    assert result["evaluation_status"] == "needs_review"
    assert result["score"] is None and result["is_correct"] is None
    assert result["knowledge_gap"] is None
    assert _successful_tool_results([
        {"role": "assistant", "tool_calls": [{"id": "g", "function": {"name": "grade_answer"}}]},
        {"role": "tool", "tool_call_id": "g", "content": raw},
    ]) == {}
