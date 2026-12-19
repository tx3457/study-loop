"""Regression tests for scripts/evaluate_autonomous.py (offline, zero network)."""

import asyncio
import json
from types import SimpleNamespace

import pytest

import routers.autonomous as autonomous_mod
import scripts.evaluate_agent as agent_eval_mod
import scripts.evaluate_autonomous as eval_mod
import services.injection as injection_mod
from services.tool_registry import tool_registry


def _msg(content=None, tool_calls=None, usage=None):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls or []))
        ],
        usage=usage,
    )


def test_offline_examples_cover_real_autonomous_route(monkeypatch, tmp_path):
    for key in (
        "LLM_API_KEY",
        "LLM_BASE_URL",
        "LLM_MODEL",
        "STRUCTURED_API_KEY",
        "EMBEDDING_API_KEY",
        "STUDYLOOP_AUTH_TOKEN",
    ):
        monkeypatch.delenv(key, raising=False)
    out_file = tmp_path / "autonomous_report.json"

    rc = eval_mod.main(["--output", str(out_file)])
    assert rc == 0
    report = json.loads(out_file.read_text(encoding="utf-8"))
    assert report["mode"] == "offline"
    summary = report["summary"]
    assert summary["total_cases"] == 13
    assert summary["passed_cases"] == 13
    assert summary["success_rate"] == 1.0
    assert summary["total_rounds"] >= 13
    assert summary["total_tool_calls"] == 21
    assert 0.0 < summary["tool_call_success_rate"] < 1.0
    assert summary["citations"]["verified"] > 0
    assert summary["citations"]["verified"] == summary["citations"]["total"]
    assert summary["p50_latency_ms"] is not None
    assert summary["p95_latency_ms"] is not None
    assert summary["p50_latency_ms"] <= summary["p95_latency_ms"]
    assert summary["token_usage"] == {
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
    }
    assert report["budget"] == {"max_calls": None, "actual_calls": 0, "exceeded": False}
    categories = {case["category"] for case in report["cases"]}
    assert len(categories) == 8
    # Never persist raw prompts, document text, answers, or secrets
    serialized = json.dumps(report, ensure_ascii=False)
    for forbidden in ("BP-85", "REG-01", "BN-02", "RFT-01", "SEC-15", "链式法则"):
        assert forbidden not in serialized


def test_rejects_fake_success_and_same_batch_retry():
    ground_case = eval_mod.get_case("ground_ml_bp")
    bad_client = agent_eval_mod.ScriptedChatClient([_msg(content="随便回答，不查文档。")])
    ground_report = asyncio.run(eval_mod._run_single_case(ground_case, client=bad_client))
    assert ground_report["passed"] is False
    assert ground_report["errors"]

    retry_case = eval_mod.get_case("retry_search_ml_bn")
    first, second, final = eval_mod._offline_script_for(retry_case)
    combined = _msg(
        tool_calls=(first.choices[0].message.tool_calls + second.choices[0].message.tool_calls)
    )
    same_batch_client = agent_eval_mod.ScriptedChatClient([combined, final])
    retry_report = asyncio.run(eval_mod._run_single_case(retry_case, client=same_batch_client))
    assert retry_report["passed"] is False
    assert "no_retry_after_observed_error" in retry_report["errors"]


def test_real_route_hitl_idempotency_and_cross_doc_cases():
    hitl = asyncio.run(eval_mod.run_evaluation(live=False, case_id="hitl_clarify_topic"))
    assert hitl["cases"][0]["passed"] is True
    assert hitl["cases"][0]["citations"]["verified"] == 1

    idem = asyncio.run(eval_mod.run_evaluation(live=False, case_id="idem_replay_side_effect"))
    assert idem["cases"][0]["passed"] is True
    assert idem["cases"][0]["replayed"] is True
    assert idem["cases"][0]["side_effects_count"] == 1

    conflict = asyncio.run(eval_mod.run_evaluation(live=False, case_id="idem_conflict_mismatch"))
    assert conflict["cases"][0]["passed"] is True

    iso = asyncio.run(eval_mod.run_evaluation(live=False, case_id="iso_cross_doc_blocked"))
    assert iso["cases"][0]["passed"] is True
    assert iso["cases"][0]["citations"]["verified"] == 1


def test_live_mode_budget_subset_and_no_secondary_calls(monkeypatch):
    seen_factory_kwargs = {}
    plan_called = False
    llm_detect_called = False

    async def _boom_plan(*args, **kwargs):
        nonlocal plan_called
        plan_called = True
        raise AssertionError("generate_plan must be disabled in live eval")

    async def _boom_llm_detect(*args, **kwargs):
        nonlocal llm_detect_called
        llm_detect_called = True
        raise AssertionError("secondary injection LLM must be disabled in eval")

    monkeypatch.setattr(autonomous_mod, "generate_plan", _boom_plan)
    monkeypatch.setattr(injection_mod, "llm_detect", _boom_llm_detect)

    class _CountingRawClient:
        def __init__(self, **kwargs):
            seen_factory_kwargs.update(kwargs)
            self.calls = 0
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        async def _create(self, **kwargs):
            self.calls += 1
            return _msg(
                content="无关回答",
                usage=SimpleNamespace(prompt_tokens=12, completion_tokens=6, total_tokens=18),
            )

        async def close(self):
            return None

    env = {
        "LLM_API_KEY": "sk-autonomous-unit-test-only",
        "LLM_BASE_URL": "http://127.0.0.1:9/v1",
        "LLM_MODEL": "mock-autonomous-model",
        "INJECTION_LLM_CHECK": "true",
    }
    report = asyncio.run(
        eval_mod.run_evaluation(
            live=True,
            max_calls=2,
            client_factory=_CountingRawClient,
            environ=env,
            timeout_sec=15.0,
        )
    )
    assert seen_factory_kwargs["max_retries"] == 0
    assert plan_called is False
    assert llm_detect_called is False
    assert report["mode"] == "live"
    assert report["model"] == "mock-autonomous-model"
    assert report["summary"]["total_cases"] == 4
    assert report["budget"]["max_calls"] == 2
    assert report["budget"]["actual_calls"] == 2
    assert report["budget"]["exceeded"] is True
    assert report["summary"]["token_usage"] == {
        "prompt_tokens": 24,
        "completion_tokens": 12,
        "total_tokens": 36,
    }
    assert any(c["budget_exceeded"] and not c["passed"] for c in report["cases"])
    assert "sk-autonomous-unit-test-only" not in json.dumps(report)


def test_live_cli_validation_and_unknown_case_id(monkeypatch):
    for key in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(key, raising=False)
    assert eval_mod.main(["--live"]) != 0
    assert eval_mod.main(["--live", "--max-calls", "0"]) != 0
    assert eval_mod.main(["--live", "--max-calls", "11"]) != 0
    with pytest.raises(ValueError, match="case"):
        asyncio.run(eval_mod.run_evaluation(live=False, case_id="nonexistent_case"))


def test_isolation_uses_temp_stores_and_restores_globals():
    orig_sessions = autonomous_mod.autonomous_sessions
    orig_idempotency = autonomous_mod.request_idempotency
    orig_client = autonomous_mod._client
    orig_plan = autonomous_mod.generate_plan
    orig_verify = autonomous_mod.ensure_document_available
    orig_ctrl = autonomous_mod.get_control_revision
    orig_handlers = {
        name: tool.handler
        for name in tool_registry.list_tools()
        if (tool := tool_registry.get(name))
    }

    client = agent_eval_mod.ScriptedChatClient([])
    with eval_mod._isolated_eval_environment(client=client) as ctx:
        assert autonomous_mod.autonomous_sessions is not orig_sessions
        assert autonomous_mod.request_idempotency is not orig_idempotency
        assert str(ctx.tmp_dir) in autonomous_mod.autonomous_sessions._sqlite_path
        assert str(ctx.tmp_dir) in autonomous_mod.request_idempotency._sqlite_path

    assert autonomous_mod.autonomous_sessions is orig_sessions
    assert autonomous_mod.request_idempotency is orig_idempotency
    assert autonomous_mod._client is orig_client
    assert autonomous_mod.generate_plan is orig_plan
    assert autonomous_mod.ensure_document_available is orig_verify
    assert autonomous_mod.get_control_revision is orig_ctrl
    for name, handler in orig_handlers.items():
        tool = tool_registry.get(name)
        assert tool is not None and tool.handler is handler


def test_autonomous_does_not_pollute_audit_history():
    before = list(tool_registry._audit_log)
    result = asyncio.run(eval_mod.run_evaluation(case_id="long_ctx_cross_section"))
    assert result["cases"][0]["passed"]
    assert tool_registry._audit_log == before
    chunks = eval_mod.SYNTHETIC_DOCUMENTS["eval_doc_long"]
    assert len(chunks) >= 200
    assert chunks[0]["chunk_id"] == "eval_doc_long:0"
    assert chunks[-1]["chunk_id"] == "eval_doc_long:7"


def test_live_inputs_are_explicitly_allowlisted():
    with pytest.raises(ValueError, match="live subset"):
        asyncio.run(
            eval_mod.run_evaluation(
                live=True, case_id="idem_replay_side_effect", max_calls=3, environ={}
            )
        )


def test_abstention_must_follow_a_search_for_missing_topic():
    case = eval_mod.get_case("abstain_missing_topic")
    response = {"abstained": True, "grounding_status": "abstained"}
    errors, *_ = eval_mod._validate_case(case, response, [], [0], [], 1)
    assert "missing_evidence_search" in errors
