"""Regression tests for scripts/evaluate_agent.py (offline, zero network)."""

import asyncio
import json
from types import SimpleNamespace

import pytest

import agents.assistant_agent as assistant_mod
import scripts.evaluate_agent as eval_mod
from services.tool_registry import tool_registry


def _msg(content=None, tool_calls=None, usage=None):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls or []))
        ],
        usage=usage,
    )


def test_offline_default_runs_real_production_path_without_credentials(monkeypatch, tmp_path):
    for key in (
        "LLM_API_KEY",
        "LLM_BASE_URL",
        "LLM_MODEL",
        "STRUCTURED_API_KEY",
        "EMBEDDING_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    out_file = tmp_path / "report.json"

    rc = eval_mod.main(["--output", str(out_file)])
    assert rc == 0
    report = json.loads(out_file.read_text(encoding="utf-8"))
    assert report["mode"] == "offline"
    assert report["summary"]["total_cases"] == 3
    assert report["summary"]["passed_cases"] == 3
    assert report["summary"]["success_rate"] == 1.0
    assert 0.0 < report["summary"]["tool_call_success_rate"] < 1.0
    assert report["summary"]["total_rounds"] >= 7
    assert report["summary"]["p95_latency_ms"] is not None
    assert report["summary"]["token_usage"] == {
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
    }
    assert report["budget"]["exceeded"] is False
    # Never persist raw secrets or raw document/answer text
    serialized = json.dumps(report, ensure_ascii=False)
    assert "BP-85" not in serialized
    assert "REG-01" not in serialized


def test_rejects_fake_success_arbitrary_nonempty_answer():
    case = eval_mod.EVAL_CASES[0]
    bad_client = eval_mod.ScriptedChatClient([_msg(content="随便给一个非空回答，不查文档。")])
    case_report = asyncio.run(eval_mod._run_single_case(case, client=bad_client))
    assert case_report["passed"] is False
    assert case_report["errors"]

    recovery_case = eval_mod.EVAL_CASES[2]
    no_tool_client = eval_mod.ScriptedChatClient([_msg(content="gamma beta BN-02")])
    rec_report = asyncio.run(eval_mod._run_single_case(recovery_case, client=no_tool_client))
    assert rec_report["passed"] is False
    assert any(
        "error" in err or "recovery" in err or "retrieval" in err for err in rec_report["errors"]
    )


def test_live_mode_requires_credentials_and_never_reads_dotenv(monkeypatch):
    for key in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(ValueError, match="credentials|configuration"):
        eval_mod.build_live_client(max_calls=3, timeout_sec=10.0, environ={})

    assert eval_mod.main(["--live"]) != 0
    assert eval_mod.main(["--live", "--max-calls", "0"]) != 0
    assert eval_mod.main(["--live", "--max-calls", "11"]) != 0


def test_live_budget_enforced_and_sdk_retries_disabled():
    seen_factory_kwargs = {}

    class _CountingRawClient:
        def __init__(self, **kwargs):
            seen_factory_kwargs.update(kwargs)
            self.calls = 0
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        async def _create(self, **kwargs):
            self.calls += 1
            return _msg(
                content="无关回答",
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

        async def close(self):
            return None

    env = {
        "LLM_API_KEY": "sk-unit-test-only",
        "LLM_BASE_URL": "http://127.0.0.1:9/v1",
        "LLM_MODEL": "mock-live-model",
    }
    report = asyncio.run(
        eval_mod.run_evaluation(
            live=True,
            max_calls=2,
            timeout_sec=10.0,
            environ=env,
            client_factory=_CountingRawClient,
        )
    )
    assert seen_factory_kwargs["max_retries"] == 0
    assert report["mode"] == "live"
    assert report["model"] == "mock-live-model"
    assert report["budget"]["max_calls"] == 2
    assert report["budget"]["actual_calls"] == 2
    assert report["budget"]["exceeded"] is True
    assert report["summary"]["token_usage"] == {
        "prompt_tokens": 20,
        "completion_tokens": 10,
        "total_tokens": 30,
    }
    assert any(c["budget_exceeded"] and not c["passed"] for c in report["cases"])
    assert "sk-unit-test-only" not in json.dumps(report)


def test_isolation_blocks_disk_profile_and_restores_registry(monkeypatch):
    called_disk = False

    async def _boom(*args, **kwargs):
        nonlocal called_disk
        called_disk = True
        raise AssertionError("must not touch disk user profile")

    monkeypatch.setattr(assistant_mod, "build_profile_card", _boom)
    before_handlers = {name: tool_registry.get(name).handler for name in tool_registry.list_tools()}

    with eval_mod._isolated_eval_environment(fault_once=False):
        out = asyncio.run(
            tool_registry.invoke("get_user_profile", {"user_id": "eval_user"}, user_id="eval_user")
        )
        assert "error" in json.loads(out)

    report = asyncio.run(eval_mod.run_evaluation(live=False))
    assert report["summary"]["passed_cases"] == 3
    assert called_disk is False
    for name, handler in before_handlers.items():
        assert tool_registry.get(name).handler is handler


def test_citations_require_retrieved_support_from_the_right_document():
    case = eval_mod.EVAL_CASES[0]
    answer = "链式法则，0.85，BP-85 [eval_doc_ml:0]"
    result = {"assistant_done": True, "final_answer": answer}
    record = SimpleNamespace(tool_name="search_document", status="ok")
    for chunk in eval_mod.SYNTHETIC_CHUNKS[:2]:
        record.output_preview = json.dumps(
            {
                "document_id": eval_mod.EVAL_DOCUMENT_ID,
                "chunk_ids": [chunk["chunk_id"]],
                "chunks": [chunk["text"]],
            }
        )
        errors = eval_mod._validate_case_run(case, result, [record])
        assert bool(errors) == (chunk["chunk_id"] != "eval_doc_ml:0")
    record.output_preview = json.dumps(
        {
            "document_id": "other",
            "chunk_ids": ["eval_doc_ml:0"],
            "chunks": [eval_mod.SYNTHETIC_CHUNKS[0]["text"]],
        }
    )
    assert eval_mod._validate_case_run(case, result, [record])


def test_error_recovery_rejects_a_success_before_the_failure():
    case = eval_mod.EVAL_CASES[2]
    success = SimpleNamespace(
        tool_name="search_document",
        status="ok",
        output_preview=json.dumps({"chunks": ["unrelated"]}),
    )
    failure = SimpleNamespace(tool_name="search_document", status="error", output_preview=None)
    result = {"assistant_done": True, "final_answer": "gamma beta BN-02 [eval_doc_ml:2]"}
    assert eval_mod._validate_case_run(case, result, [success, failure, success])


def test_same_batch_fallback_does_not_count_as_an_observed_retry():
    case = eval_mod.EVAL_CASES[2]
    first, second, final = eval_mod._offline_script_for(case.id)
    combined = _msg(
        tool_calls=(first.choices[0].message.tool_calls + second.choices[0].message.tool_calls)
    )
    client = eval_mod.ScriptedChatClient([combined, final])
    result = asyncio.run(eval_mod._run_single_case(case, client=client))
    assert result["citations"]["supported"] == 1
    assert not result["passed"]
    assert "no_retry_after_observed_error" in result["errors"]


def test_single_case_filter_works_offline_without_live_network():
    report = asyncio.run(eval_mod.run_evaluation(case_id="tool_error_recovery"))
    assert [case["id"] for case in report["cases"]] == ["tool_error_recovery"]
    assert report["cases"][0]["observed_retry"] is True
    assert report["budget"]["actual_calls"] == 0
    with pytest.raises(ValueError, match="case"):
        asyncio.run(eval_mod.run_evaluation(case_id="missing"))
