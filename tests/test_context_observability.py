"""Stage D1 tests: context control observability metrics and zero-content-leak logs."""

from __future__ import annotations

import logging
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import services.context_control as cc
import services.llm as llm


def _fake_response(content: str = "ok", *, prompt_tokens: int = 120, completion_tokens: int = 15):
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


class TestContextObservability(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        cc.context_metrics.clear()

    async def test_shadow_metrics_record_would_reject_usage_delta_and_never_leak_content(self):
        secret_prompt = "SECRET_USER_PROMPT_PAYLOAD_987654"
        secret_tool = "SECRET_TOOL_OUTPUT_TOKEN_ABCXYZ"
        client = MagicMock()
        client.chat.completions.create = AsyncMock(
            return_value=_fake_response("reply", prompt_tokens=4500, completion_tokens=20)
        )
        policy = cc.ContextPolicy.create(
            capability="chat",
            provider_identity="https://provider.test/v1",
            model="m-shadow",
            context_window_tokens=8192,
            output_tokens=4096,
            mode="shadow",
        )
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": f"{secret_prompt} " + ("超长中文内容" * 1800)},
            {"role": "tool", "tool_call_id": "t1", "content": f'{{"text":"{secret_tool}"}}'},
        ]

        with self.assertLogs(cc.logger, level=logging.INFO) as captured:
            await llm.llm_chat(messages, client=client, model="m-shadow", context_policy=policy)

        records = cc.context_metrics.recent()
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertEqual(rec["mode"], "shadow")
        self.assertEqual(rec["policy_version"], policy.policy_version)
        self.assertEqual(rec["route_fingerprint"], policy.route_fingerprint)
        self.assertTrue(rec["would_reject"])
        self.assertEqual(rec["provider_attempts"], 1)
        self.assertEqual(rec["actual_prompt_tokens"], 4500)
        self.assertEqual(
            rec["estimation_delta_tokens"],
            4500 - rec["estimated_input_tokens"],
        )
        self.assertIn("system_tokens", rec["breakdown"])
        self.assertIn("tools_tokens", rec["breakdown"])

        # Neither logs nor metrics may ever contain raw prompt or tool content
        serialized_metrics = str(records)
        joined_logs = "\n".join(captured.output)
        self.assertNotIn(secret_prompt, serialized_metrics)
        self.assertNotIn(secret_tool, serialized_metrics)
        self.assertNotIn(secret_prompt, joined_logs)
        self.assertNotIn(secret_tool, joined_logs)

    async def test_shadow_unknown_route_records_binding_mismatch_without_fake_utilization(self):
        client = MagicMock()
        client.chat.completions.create = AsyncMock(return_value=_fake_response())
        policy = cc.ContextPolicy.create(
            capability="chat",
            provider_identity="https://provider.test/v1",
            model="m-configured",
            context_window_tokens=32768,
            output_tokens=4096,
            mode="shadow",
        )
        # Dynamic override model differs from configured policy
        await llm.llm_chat(
            [{"role": "user", "content": "hello"}],
            client=client,
            model="m-dynamic-override",
            context_policy=policy,
        )
        rec = cc.context_metrics.recent()[-1]
        self.assertTrue(rec["binding_mismatch"])
        self.assertIsNone(rec["input_hard_budget"])


if __name__ == "__main__":
    unittest.main()
