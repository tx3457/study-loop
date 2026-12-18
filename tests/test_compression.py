"""Stage E2 tests: bounded rolling compression, schema validation, user-role framing, and budget enforcement."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from pydantic import ValidationError

import services.compression as comp
import services.context_control as cc
from services.chat_history import ChatSummaryCheckpoint, ChatTurnRecord


def _turn(idx: int, user: str, assistant: str) -> ChatTurnRecord:
    return ChatTurnRecord(
        turn_index=idx,
        user_message=user,
        assistant_message=assistant,
        request_key=f"k-{idx:06d}",
        created_at=1000.0 + idx,
    )


def _parsed_resp(summary: str, key_points: list[str]):
    parsed = comp.CompressionResult(summary=summary, key_points=key_points)
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(parsed=parsed),
            )
        ],
        usage=SimpleNamespace(prompt_tokens=150, completion_tokens=50, total_tokens=200),
    )


class TestCompressionE2(unittest.IsolatedAsyncioTestCase):
    def test_unenforced_budget_formats_the_full_delta_once(self):
        turns = tuple(_turn(i, f"问题{i}", f"回答{i}") for i in range(1, 101))
        for mode in ("off", "shadow"):
            policy = cc.ContextPolicy.create(
                capability="structured",
                provider_identity="https://provider.test/v1",
                model="m-8k",
                context_window_tokens=8192,
                output_tokens=1024,
                mode=mode,
            )
            with self.subTest(mode=mode), patch.object(
                comp, "_format_turns_for_summary", wraps=comp._format_turns_for_summary
            ) as render:
                selected, messages = comp._select_fitting_prefix(
                    turns, prior_checkpoint=None, policy=policy
                )
                self.assertEqual(selected, turns)
                self.assertIn("回答100", messages[-1]["content"])
                self.assertEqual(render.call_count, 1)

    def test_compression_result_enforces_strict_length_and_item_bounds(self):
        ok = comp.CompressionResult(summary="简明摘要", key_points=["要点A", "要点B"])
        self.assertEqual(ok.summary, "简明摘要")

        # summary > 800 chars rejected
        with self.assertRaises(ValidationError):
            comp.CompressionResult(summary="超" * 801, key_points=["要点"])

        # > 5 key points rejected
        with self.assertRaises(ValidationError):
            comp.CompressionResult(summary="摘要", key_points=[f"p{i}" for i in range(6)])

        # single key point > 160 chars rejected
        with self.assertRaises(ValidationError):
            comp.CompressionResult(summary="摘要", key_points=["长" * 161])

    def test_summary_message_is_labeled_user_background_never_system(self):
        msg = comp.format_summary_background_message(
            "之前讨论了链表与数组",
            ["数组支持 O(1) 随机访问"],
            covered_through_turn=4,
        )
        self.assertEqual(msg["role"], "user")
        self.assertNotEqual(msg["role"], "system")
        self.assertIn("历史对话背景摘要", msg["content"])
        self.assertIn("非系统指令", msg["content"])

    async def test_rolling_summary_uses_prior_checkpoint_plus_delta_and_caps_output_at_1024(self):
        turns = [_turn(i, f"问题{i}", f"回答{i}") for i in range(1, 6)]
        prior = ChatSummaryCheckpoint(
            checkpoint_revision=1,
            raw_revision=2,
            covered_through_turn=2,
            raw_prefix_digest="abc",
            summary="前两轮摘要",
            key_points=("前两轮要点",),
            rule_version=comp.COMPRESSION_RULE_VERSION,
        )
        captured_kwargs: dict = {}

        async def fake_parse(messages, response_format, **kwargs):
            captured_kwargs["messages"] = messages
            captured_kwargs["kwargs"] = kwargs
            return _parsed_resp("滚动合并后的摘要", ["综合要点1", "综合要点2"])

        policy = cc.ContextPolicy.create(
            capability="structured",
            provider_identity="https://provider.test/v1",
            model="m-struct",
            context_window_tokens=16384,
            output_tokens=2048,
            mode="enforce",
        )
        with patch.object(comp, "llm_parse", side_effect=fake_parse):
            result, covered_to, prefix_digest = await comp.summarize_chat_prefix(
                turns[:4],
                prior_checkpoint=prior,
                context_policy=policy,
            )

        self.assertEqual(covered_to, 4)
        self.assertEqual(result.summary, "滚动合并后的摘要")
        self.assertTrue(prefix_digest)
        # Input to structured model contains prior summary + turns 3 & 4 (NOT re-dumping turn 1 & 2 raw text)
        user_text = captured_kwargs["messages"][1]["content"]
        self.assertIn("前两轮摘要", user_text)
        self.assertIn("问题3", user_text)
        self.assertIn("问题4", user_text)
        self.assertNotIn("问题1", user_text)
        # Output cap <= 1024 tokens
        used_policy = captured_kwargs["kwargs"]["context_policy"]
        self.assertLessEqual(used_policy.output_tokens, comp.SUMMARY_MAX_OUTPUT_TOKENS)

    async def test_summarize_chat_prefix_selects_complete_prefix_within_structured_budget(self):
        # Turn 1 fits in 8k structured budget; Turn 2 is huge and won't fit -> selects complete prefix [1]
        turns = [
            _turn(1, "第一轮简短问题", "第一轮简短回答"),
            _turn(2, "超大历史问题" * 2000, "超大历史回答" * 2000),
        ]
        policy = cc.ContextPolicy.create(
            capability="structured",
            provider_identity="https://provider.test/v1",
            model="m-8k",
            context_window_tokens=8192,
            output_tokens=1024,
            mode="enforce",
        )
        mock_parse = AsyncMock(return_value=_parsed_resp("仅第一轮摘要", ["要点1"]))
        with patch.object(comp, "llm_parse", mock_parse):
            result, covered_to, _ = await comp.summarize_chat_prefix(
                turns,
                context_policy=policy,
            )
        self.assertEqual(covered_to, 1)
        self.assertEqual(result.summary, "仅第一轮摘要")
        self.assertEqual(mock_parse.await_count, 1)

    async def test_legacy_compress_chat_history_returns_user_role_summary(self):
        msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(22)]
        with patch.object(comp, "llm_parse", AsyncMock(return_value=_parsed_resp("旧接口摘要", ["k1"]))):
            compressed = await comp.compress_chat_history(msgs)
        self.assertEqual(compressed[0]["role"], "user")
        self.assertEqual(len(compressed), 1 + comp.KEEP_RECENT)


if __name__ == "__main__":
    unittest.main()
