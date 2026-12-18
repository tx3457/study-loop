"""Stage D3 tests: single strict overflow shrink retry, truncation classification, and HTTP error codes."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from fastapi.testclient import TestClient
from openai import BadRequestError, LengthFinishReasonError
from pydantic import BaseModel

import agents.assistant_agent as assistant_agent_module
import main
import routers.autonomous as au
import routers.chat as chat_router
import services.context_control as cc
import services.llm as llm
from services.autonomous_sessions import AutonomousSessionStore
from services.tool_registry import SideEffectAmbiguousError, tool_registry
from services.vectorstore import DEFAULT_DOCUMENT_OWNER


class _Out(BaseModel):
    value: str


def _bad_request(message: str, *, code: str = "context_length_exceeded", status_code: int = 400):
    req = httpx.Request("POST", "https://provider.test/v1/chat/completions")
    body = {"error": {"message": message, "type": "invalid_request_error", "code": code}}
    resp = httpx.Response(status_code=status_code, json=body, request=req)
    return BadRequestError(message=message, response=resp, body=body)


def _ok_resp(content: str = "ok", *, finish_reason: str = "stop", tool_calls: list | None = None):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(content=content, tool_calls=tool_calls, refusal=None),
            )
        ],
        usage=SimpleNamespace(prompt_tokens=200, completion_tokens=20, total_tokens=220),
    )


def _tc(call_id: str, name: str, args: dict):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False)),
    )


class TestContextOverflowD3(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        cc.context_metrics.clear()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.original_sessions = au.autonomous_sessions
        au.autonomous_sessions = AutonomousSessionStore(
            sqlite_path=str(Path(self.temp_dir.name) / "auto.sqlite3")
        )
        self.addCleanup(setattr, au, "autonomous_sessions", self.original_sessions)

    async def test_provider_overflow_triggers_single_strict_shrink_retry_and_never_retries_ordinary_4xx(self):
        policy = cc.ContextPolicy.create(
            capability="chat",
            provider_identity="https://provider.test/v1",
            model="m-32k",
            context_window_tokens=32768,
            output_tokens=4096,
            mode="enforce",
        )
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "问题一"},
            {"role": "assistant", "content": "历史回复" * 400},
            {"role": "user", "content": "当前问题"},
        ]

        # 1. Recognizable context overflow -> 1 strict shrink retry -> succeeds!
        seen_sizes: list[int] = []

        async def overflow_then_ok(**kwargs):
            size = len(json.dumps(kwargs["messages"], ensure_ascii=False).encode("utf-8"))
            seen_sizes.append(size)
            if len(seen_sizes) == 1:
                raise _bad_request("This model's maximum context length is exceeded")
            return _ok_resp("recovered answer")

        client = MagicMock()
        client.chat.completions.create = AsyncMock(side_effect=overflow_then_ok)
        res = await llm.llm_chat(messages, client=client, model="m-32k", context_policy=policy)
        self.assertEqual(res.choices[0].message.content, "recovered answer")
        self.assertEqual(len(seen_sizes), 2)
        self.assertLess(seen_sizes[1], seen_sizes[0])
        self.assertEqual(cc.context_metrics.recent()[-1]["overflow_recoveries"], 1)

        # 2. Both attempts overflow -> ProviderContextOverflow after AT MOST 2 provider calls
        client_exhaust = MagicMock()
        client_exhaust.chat.completions.create = AsyncMock(
            side_effect=_bad_request("maximum context length exceeded")
        )
        with self.assertRaises(cc.ProviderContextOverflow):
            await llm.llm_chat(messages, client=client_exhaust, model="m-32k", context_policy=policy)
        self.assertEqual(client_exhaust.chat.completions.create.await_count, 2)

        # 3. Ordinary 4xx (NOT context overflow) -> ZERO semantic retry!
        client_4xx = MagicMock()
        client_4xx.chat.completions.create = AsyncMock(
            side_effect=_bad_request("Invalid temperature value", code="invalid_parameter")
        )
        with self.assertRaises(BadRequestError):
            await llm.llm_chat(messages, client=client_4xx, model="m-32k", context_policy=policy)
        self.assertEqual(client_4xx.chat.completions.create.await_count, 1)

    async def test_non_streaming_length_truncation_raises_model_output_truncated_in_chat_and_parse(self):
        policy = cc.ContextPolicy.create(
            capability="chat",
            provider_identity="https://provider.test/v1",
            model="m-32k",
            context_window_tokens=32768,
            output_tokens=4096,
            mode="enforce",
        )
        chat_client = MagicMock()
        chat_client.chat.completions.create = AsyncMock(
            return_value=_ok_resp("截断的一半答案", finish_reason="length")
        )
        with self.assertRaises(cc.ModelOutputTruncatedError):
            await llm.llm_chat(
                [{"role": "user", "content": "hi"}],
                client=chat_client,
                model="m-32k",
                context_policy=policy,
            )
        # Never misclassified as input overflow -> 1 provider call only
        self.assertEqual(chat_client.chat.completions.create.await_count, 1)

        # Structured SDK LengthFinishReasonError -> ModelOutputTruncatedError
        parse_policy = cc.ContextPolicy.create(
            capability="structured",
            provider_identity="https://provider.test/v1",
            model="m-32k",
            context_window_tokens=32768,
            output_tokens=2048,
            mode="enforce",
        )
        parse_client = MagicMock()
        parse_client.beta.chat.completions.parse = AsyncMock(
            side_effect=LengthFinishReasonError(completion=SimpleNamespace(choices=[], usage=None))
        )
        with self.assertRaises(cc.ModelOutputTruncatedError):
            await llm.llm_parse(
                [{"role": "user", "content": "hi"}],
                _Out,
                client=parse_client,
                model="m-32k",
                context_policy=parse_policy,
            )
        self.assertEqual(parse_client.beta.chat.completions.parse.await_count, 1)

    def test_http_error_boundaries_413_and_503_codes_never_leak_prompt_or_provider_error(self):
        secret_prompt = "SECRET_PROMPT_LEAK_GUARD_777"
        with patch.object(main, "_load_memory_snapshot", AsyncMock()), patch.object(
            main, "_save_memory_snapshot", AsyncMock()
        ), patch.object(main, "_connect_mcp_live_servers", AsyncMock()), patch.object(
            main, "_cleanup_mcp_live_servers", AsyncMock()
        ):
            with TestClient(main.app, raise_server_exceptions=False) as http_client:
                # 1. Local budget exceeded -> 413 context_budget_exceeded, 0 provider calls
                fake_client = MagicMock()
                fake_client.chat.completions.create = AsyncMock(return_value=_ok_resp())
                small_env = {
                    "CONTEXT_CONTROL_MODE": "enforce",
                    "LLM_API_KEY": "sk-test",
                    "LLM_BASE_URL": "https://provider.test/v1",
                    "LLM_MODEL": "m-8k",
                    "LLM_CONTEXT_WINDOW_TOKENS": "8192",
                }
                with patch.dict("os.environ", small_env), patch.object(
                    llm, "model", "m-8k"
                ), patch.object(chat_router, "_client", fake_client), patch.object(
                    chat_router, "check_injection", AsyncMock(return_value=(False, ""))
                ):
                    r_413 = http_client.post(
                        "/chat/tools",
                        json={
                            "message": f"{secret_prompt} " + ("超长问题" * 1000),
                            "user_id": DEFAULT_DOCUMENT_OWNER,
                        },
                    )
                self.assertEqual(r_413.status_code, 413)
                self.assertEqual(r_413.json()["code"], "context_budget_exceeded")
                self.assertNotIn(secret_prompt, r_413.text)
                fake_client.chat.completions.create.assert_not_awaited()

                # 2. Enforce enabled without capacity -> 503 context_policy_unconfigured, 0 provider calls
                unconfigured_env = {
                    "CONTEXT_CONTROL_MODE": "enforce",
                    "LLM_API_KEY": "sk-test",
                    "LLM_BASE_URL": "https://provider.test/v1",
                    "LLM_MODEL": "m-unknown",
                    "LLM_CONTEXT_WINDOW_TOKENS": "",
                }
                with patch.dict("os.environ", unconfigured_env), patch.object(
                    llm, "model", "m-unknown"
                ), patch.object(chat_router, "_client", fake_client), patch.object(
                    chat_router, "check_injection", AsyncMock(return_value=(False, ""))
                ):
                    r_unconf = http_client.post(
                        "/chat/tools",
                        json={"message": "短问题", "user_id": DEFAULT_DOCUMENT_OWNER},
                    )
                self.assertEqual(r_unconf.status_code, 503)
                self.assertEqual(r_unconf.json()["code"], "context_policy_unconfigured")
                fake_client.chat.completions.create.assert_not_awaited()

                # 3. Output truncated -> 503 model_output_truncated
                trunc_client = MagicMock()
                trunc_client.chat.completions.create = AsyncMock(
                    return_value=_ok_resp("半截", finish_reason="length")
                )
                ok_env = {
                    "CONTEXT_CONTROL_MODE": "enforce",
                    "LLM_API_KEY": "sk-test",
                    "LLM_BASE_URL": "https://provider.test/v1",
                    "LLM_MODEL": "m-32k",
                    "LLM_CONTEXT_WINDOW_TOKENS": "32768",
                }
                with patch.dict("os.environ", ok_env), patch.object(
                    llm, "model", "m-32k"
                ), patch.object(chat_router, "_client", trunc_client), patch.object(
                    chat_router, "check_injection", AsyncMock(return_value=(False, ""))
                ):
                    r_trunc = http_client.post(
                        "/chat/tools",
                        json={"message": "短问题", "user_id": DEFAULT_DOCUMENT_OWNER},
                    )
                self.assertEqual(r_trunc.status_code, 503)
                self.assertEqual(r_trunc.json()["code"], "model_output_truncated")

    async def test_overflow_recovery_never_reexecutes_write_tool_and_forced_finish_enforces_budget(self):
        # A superseded grade is safe to drop. The latest grade and write are not.
        write_tool = tool_registry.get("update_learning_profile")
        write_spy = AsyncMock(return_value='{"status":"ok","mastery":1.0,"weak_points_added":[]}')
        calls = {"round2": 0}
        required_rounds = [
            _ok_resp(
                tool_calls=[
                    _tc("g1", "grade_answer", {"question": "1+1", "answer": "2", "correct_answer": "2"})
                ]
            ),
            _ok_resp(
                tool_calls=[
                    _tc(
                        "w1",
                        "update_learning_profile",
                        {"user_id": "u1", "document_id": "d1", "grade_result": {}},
                    )
                ]
            ),
        ]
        old_grade = _ok_resp(tool_calls=[
            _tc("g0", "grade_answer", {"question": "1+2", "answer": "3", "correct_answer": "3"})
        ])
        round_iter = iter([old_grade, *required_rounds])

        async def dynamic_responses(**kwargs):
            try:
                return next(round_iter)
            except StopIteration:
                calls["round2"] += 1
                if calls["round2"] == 1:
                    raise _bad_request("maximum context length exceeded")
                results = {
                    m["tool_call_id"]: json.loads(m["content"])
                    for m in kwargs["messages"] if m["role"] == "tool"
                }
                self.assertEqual(results["g1"]["score"], 1.0)
                self.assertEqual(results["w1"]["mastery"], 1.0)
                return _ok_resp(
                    tool_calls=[_tc("f1", "finalize", {"final_answer": "完成", "reason": "ok"})]
                )

        auto_client = MagicMock()
        auto_client.chat.completions.create = AsyncMock(side_effect=dynamic_responses)
        env = {
            "CONTEXT_CONTROL_MODE": "enforce",
            "LLM_API_KEY": "sk-test",
            "LLM_BASE_URL": "https://provider.test/v1",
            "LLM_MODEL": "m-32k",
            "LLM_CONTEXT_WINDOW_TOKENS": "32768",
        }
        with patch.dict("os.environ", env), patch.object(llm, "model", "m-32k"), patch.object(
            au, "_client", auto_client
        ), patch.object(au, "check_injection", AsyncMock(return_value=(False, ""))), patch.object(
            write_tool, "handler", new=write_spy
        ):
            out = await au.autonomous_agent(
                au.AutonomousRequest(
                    query="长背景" * 300, user_id="u1", document_id="d1"
                ),
                subject="u1",
            )
            self.assertEqual(out.final_answer, "完成")
            self.assertEqual(calls["round2"], 2)
            self.assertEqual(write_spy.await_count, 1)

            # With only required results, the model request cannot safely shrink.
            round_iter = iter(required_rounds)
            calls["round2"] = 0
            write_spy.reset_mock()
            with self.assertRaises(SideEffectAmbiguousError) as rejected:
                await au.autonomous_agent(
                    au.AutonomousRequest(query="长背景" * 300, user_id="u1", document_id="d1"),
                    subject="u1",
                )
            self.assertIsInstance(rejected.exception.__cause__, cc.ProviderContextOverflow)
            self.assertEqual(calls["round2"], 1)
            self.assertEqual(write_spy.await_count, 1)

        # Assistant agent also enforces budget before calling provider
        assist_client = MagicMock()
        assist_client.chat.completions.create = AsyncMock(return_value=_ok_resp())
        small_env = {
            "CONTEXT_CONTROL_MODE": "enforce",
            "LLM_API_KEY": "sk-test",
            "LLM_BASE_URL": "https://provider.test/v1",
            "LLM_MODEL": "m-8k",
            "LLM_CONTEXT_WINDOW_TOKENS": "8192",
        }
        with patch.dict("os.environ", small_env), patch.object(llm, "model", "m-8k"):
            with self.assertRaises(cc.ContextBudgetExceeded):
                await assistant_agent_module.assistant_agent({
                    "goal": "超长问题" * 2000,
                    "user_id": "u1",
                    "_client": assist_client,
                })
        assist_client.chat.completions.create.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
