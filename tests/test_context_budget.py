"""Stage D1 tests: unified route ContextPolicy, token estimation, and off/shadow/enforce modes."""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from pydantic import BaseModel

import services.context_control as cc
import services.llm as llm
from services.knowledge_llm import load_knowledge_llm_profile
from services.provider_config import (
    load_context_control_mode,
    load_provider_configs,
    resolve_context_policy,
    validate_context_control_configuration,
)


class _DummyStructuredOutput(BaseModel):
    answer: str
    tags: list[str]
    confidence: float


def _fake_response(content: str = "ok", *, prompt_tokens: int = 42, completion_tokens: int = 8):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content=content, tool_calls=None, refusal=None),
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


class TestContextBudgetD1(unittest.IsolatedAsyncioTestCase):
    def test_default_mode_is_off_and_invalid_mode_fails_validation(self):
        self.assertEqual(load_context_control_mode({}), "off")
        with self.assertRaises(ValueError):
            load_context_control_mode({"CONTEXT_CONTROL_MODE": "bogus"})
        with self.assertRaises(ValueError):
            validate_context_control_configuration({"CONTEXT_CONTROL_MODE": "bogus"})

    def test_synthetic_windows_8k_32k_128k_headroom_and_soft_threshold(self):
        for window in (8192, 32768, 131072):
            with self.subTest(window=window):
                env = {
                    "CONTEXT_CONTROL_MODE": "enforce",
                    "LLM_API_KEY": "sk-test-key",
                    "LLM_BASE_URL": "https://provider.test/v1/",
                    "LLM_MODEL": "synth-model",
                    "LLM_CONTEXT_WINDOW_TOKENS": str(window),
                }
                policy = resolve_context_policy("chat", environ=env)
                expected_headroom = max(512, math.ceil(window * 0.05))
                self.assertEqual(policy.context_window_tokens, window)
                self.assertEqual(policy.output_tokens, 4096)
                self.assertEqual(policy.headroom_tokens, expected_headroom)
                expected_hard = window - 4096 - expected_headroom
                self.assertEqual(policy.input_hard_budget, expected_hard)
                self.assertEqual(policy.input_soft_budget, math.floor(expected_hard * 0.85))
                self.assertEqual(policy.provider_identity, "https://provider.test/v1")
                self.assertTrue(policy.route_fingerprint)

    def test_inheritance_requires_identical_base_url_and_model(self):
        # Same model & URL -> structured inherits chat window
        same_env = {
            "CONTEXT_CONTROL_MODE": "enforce",
            "LLM_API_KEY": "sk-test-key",
            "LLM_BASE_URL": "https://provider.test/v1",
            "LLM_MODEL": "model-a",
            "LLM_CONTEXT_WINDOW_TOKENS": "32768",
        }
        s_same = resolve_context_policy("structured", environ=same_env)
        self.assertEqual(s_same.context_window_tokens, 32768)

        # Different structured model -> MUST NOT inherit chat window or guess from model name
        diff_model_env = {
            **same_env,
            "STRUCTURED_MODEL": "gpt-4o-128k",
        }
        s_diff = resolve_context_policy("structured", environ=diff_model_env)
        self.assertIsNone(s_diff.context_window_tokens)
        self.assertFalse(s_diff.is_complete_for_enforce)

        # Different structured URL (even same model name) -> MUST NOT inherit
        diff_url_env = {
            **same_env,
            "STRUCTURED_API_KEY": "sk-other",
            "STRUCTURED_BASE_URL": "https://other.test/v1",
            "STRUCTURED_MODEL": "model-a",
        }
        s_diff_url = resolve_context_policy("structured", environ=diff_url_env)
        self.assertIsNone(s_diff_url.context_window_tokens)
        self.assertFalse(s_diff_url.is_complete_for_enforce)

    def test_route_switch_and_dialect_change_alter_route_fingerprint(self):
        base_env = {
            "CONTEXT_CONTROL_MODE": "enforce",
            "LLM_API_KEY": "sk-test",
            "LLM_BASE_URL": "https://a.test/v1",
            "LLM_MODEL": "m1",
            "LLM_CONTEXT_WINDOW_TOKENS": "32768",
            "LLM_OUTPUT_PARAMETER": "max_tokens",
            "LLM_REASONING_POLICY": "none",
        }
        p1 = resolve_context_policy("chat", environ=base_env)
        p2 = resolve_context_policy("chat", environ={**base_env, "LLM_BASE_URL": "https://b.test/v1"})
        p3 = resolve_context_policy(
            "chat", environ={**base_env, "LLM_OUTPUT_PARAMETER": "max_completion_tokens"}
        )
        p4 = resolve_context_policy(
            "chat", environ={**base_env, "LLM_REASONING_POLICY": "shared_output"}
        )
        self.assertEqual(len({p1.route_fingerprint, p2.route_fingerprint, p3.route_fingerprint, p4.route_fingerprint}), 4)

    def test_estimator_covers_chinese_json_tools_and_response_format(self):
        messages = [
            {"role": "system", "content": "你是严格遵守引用契约的学习助手。"},
            {"role": "user", "content": '{"query": "详细解释反向传播链式法则", "items": [1, 2, 3]}'},
        ]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "huge_tool",
                    "description": "描述" * 500,
                    "parameters": {"type": "object", "properties": {"x": {"type": "string"}}},
                },
            }
        ]
        est_plain = cc.estimate_request_tokens(messages)
        est_tools = cc.estimate_request_tokens(messages, tools=tools)
        est_fmt = cc.estimate_request_tokens(messages, response_format=_DummyStructuredOutput)

        self.assertTrue(est_plain.estimated)
        self.assertGreater(est_plain.system_tokens, 0)
        self.assertGreater(est_plain.user_tokens, 0)
        self.assertGreater(est_plain.protocol_tokens, 0)
        self.assertGreater(est_tools.tools_tokens, 300)
        self.assertGreater(est_tools.total_tokens, est_plain.total_tokens)
        self.assertGreater(est_fmt.response_format_tokens, 0)
        self.assertGreater(est_fmt.total_tokens, est_plain.total_tokens)

    def test_startup_validation_rejects_declared_invalid_config_when_enabled(self):
        # Off mode tolerates missing window sizes
        validate_context_control_configuration({"CONTEXT_CONTROL_MODE": "off"})

        # Invalid output_parameter or reasoning_policy or non-positive window fails startup in shadow/enforce
        for bad_env in (
            {"CONTEXT_CONTROL_MODE": "shadow", "LLM_CONTEXT_WINDOW_TOKENS": "-100"},
            {"CONTEXT_CONTROL_MODE": "enforce", "LLM_OUTPUT_PARAMETER": "max_new_tokens"},
            {"CONTEXT_CONTROL_MODE": "enforce", "LLM_REASONING_POLICY": "magic_unknown"},
            {"CONTEXT_CONTROL_MODE": "shadow", "STRUCTURED_CONTEXT_WINDOW_TOKENS": "abc"},
        ):
            with self.subTest(bad_env=bad_env), self.assertRaises(ValueError):
                validate_context_control_configuration(bad_env)

    async def test_enforce_rejects_oversized_system_tools_format_and_negative_budget_with_zero_provider_calls(self):
        client = MagicMock()
        client.chat.completions.create = AsyncMock(return_value=_fake_response())

        # Negative remaining budget: W=4096, O=4096, H=512 => W-O-H = -512
        neg_policy = cc.ContextPolicy.create(
            capability="chat",
            provider_identity="https://provider.test/v1",
            model="synth-model",
            context_window_tokens=4096,
            output_tokens=4096,
            mode="enforce",
        )
        with self.assertRaises(cc.ContextBudgetExceeded):
            await llm.llm_chat(
                [{"role": "user", "content": "hi"}],
                client=client,
                model="synth-model",
                context_policy=neg_policy,
            )
        client.chat.completions.create.assert_not_awaited()

        # Small 8k window (hard budget = 8192 - 4096 - 512 = 3584)
        small_policy = cc.ContextPolicy.create(
            capability="chat",
            provider_identity="https://provider.test/v1",
            model="synth-model",
            context_window_tokens=8192,
            output_tokens=4096,
            mode="enforce",
        )
        # 1. Oversized system prompt
        with self.assertRaises(cc.ContextBudgetExceeded):
            await llm.llm_chat(
                [
                    {"role": "system", "content": "系统指令" * 2000},
                    {"role": "user", "content": "短问题"},
                ],
                client=client,
                model="synth-model",
                context_policy=small_policy,
            )
        # 2. Oversized tools schema
        huge_tools = [
            {
                "type": "function",
                "function": {
                    "name": f"tool_{i}",
                    "description": "工具定义说明" * 300,
                    "parameters": {"type": "object", "properties": {}},
                },
            }
            for i in range(6)
        ]
        with self.assertRaises(cc.ContextBudgetExceeded):
            await llm.llm_chat(
                [{"role": "user", "content": "短问题"}],
                client=client,
                model="synth-model",
                tools=huge_tools,
                context_policy=small_policy,
            )
        # 3. Oversized response_format
        huge_schema_format = {
            "type": "json_schema",
            "json_schema": {"name": "big", "schema": {"description": "约束" * 3000}},
        }
        with self.assertRaises(cc.ContextBudgetExceeded):
            await llm.llm_chat(
                [{"role": "user", "content": "短问题"}],
                client=client,
                model="synth-model",
                response_format=huge_schema_format,
                context_policy=small_policy,
            )
        client.chat.completions.create.assert_not_awaited()

    async def test_enforce_rejects_unconfigured_or_mismatched_route_and_never_sends_both_output_params(self):
        client = MagicMock()
        client.chat.completions.create = AsyncMock(return_value=_fake_response())

        # Missing window capacity -> ContextPolicyConfigurationError, 0 calls
        incomplete_policy = cc.ContextPolicy.create(
            capability="chat",
            provider_identity="https://provider.test/v1",
            model="synth-model",
            context_window_tokens=None,
            output_tokens=1024,
            mode="enforce",
        )
        with self.assertRaises(cc.ContextPolicyConfigurationError):
            await llm.llm_chat(
                [{"role": "user", "content": "hi"}],
                client=client,
                model="synth-model",
                context_policy=incomplete_policy,
            )

        # Model override mismatch -> ContextPolicyConfigurationError, 0 calls
        policy_m1 = cc.ContextPolicy.create(
            capability="chat",
            provider_identity="https://provider.test/v1",
            model="model-a",
            context_window_tokens=32768,
            output_tokens=1024,
            output_parameter="max_completion_tokens",
            mode="enforce",
        )
        with self.assertRaises(cc.ContextPolicyConfigurationError):
            await llm.llm_chat(
                [{"role": "user", "content": "hi"}],
                client=client,
                model="model-other",
                context_policy=policy_m1,
            )
        client.chat.completions.create.assert_not_awaited()

        # Passing max_tokens when output_parameter is max_completion_tokens -> converts cleanly, never sends both!
        await llm.llm_chat(
            [{"role": "user", "content": "hi"}],
            client=client,
            model="model-a",
            max_tokens=512,
            context_policy=policy_m1,
        )
        sent_kwargs = client.chat.completions.create.await_args.kwargs
        self.assertEqual(sent_kwargs.get("max_completion_tokens"), 512)
        self.assertNotIn("max_tokens", sent_kwargs)

    async def test_off_and_shadow_keep_exact_provider_kwargs_and_messages(self):
        client_off = MagicMock()
        client_off.chat.completions.create = AsyncMock(return_value=_fake_response())
        client_shadow = MagicMock()
        client_shadow.chat.completions.create = AsyncMock(return_value=_fake_response())

        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "长输入" * 2000},
        ]
        off_policy = cc.ContextPolicy.create(
            capability="chat",
            provider_identity="https://provider.test/v1",
            model="m1",
            context_window_tokens=8192,
            output_tokens=4096,
            mode="off",
        )
        shadow_policy = cc.ContextPolicy.create(
            capability="chat",
            provider_identity="https://provider.test/v1",
            model="m1",
            context_window_tokens=8192,
            output_tokens=4096,
            mode="shadow",
        )
        await llm.llm_chat(msgs, client=client_off, model="m1", context_policy=off_policy)
        await llm.llm_chat(msgs, client=client_shadow, model="m1", context_policy=shadow_policy)

        self.assertEqual(
            client_off.chat.completions.create.await_args.kwargs,
            client_shadow.chat.completions.create.await_args.kwargs,
        )
        self.assertNotIn("max_tokens", client_shadow.chat.completions.create.await_args.kwargs)

    def test_knowledge_llm_profile_exposes_provider_identity_and_context_policy(self):
        env = {
            "CONTEXT_CONTROL_MODE": "enforce",
            "KNOWLEDGE_LLM_API_KEY": "sk-kb",
            "KNOWLEDGE_LLM_BASE_URL": "https://kb.test/v1/",
            "KNOWLEDGE_LLM_MODEL": "kb-model",
            "KNOWLEDGE_QA_CONTEXT_WINDOW_TOKENS": "32768",
            "KNOWLEDGE_QA_MAX_OUTPUT_TOKENS": "2048",
        }
        profile = load_knowledge_llm_profile(env, client_builder=lambda cfg, **kw: MagicMock())
        policy = resolve_context_policy("knowledge", environ=env, knowledge_profile=profile)
        self.assertEqual(policy.provider_identity, "https://kb.test/v1")
        self.assertEqual(policy.model, "kb-model")
        self.assertEqual(policy.context_window_tokens, 32768)
        self.assertEqual(policy.output_tokens, 2048)
        self.assertTrue(load_provider_configs(env)["chat"].capability == "chat")


if __name__ == "__main__":
    unittest.main()
