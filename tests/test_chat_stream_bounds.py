"""Stage D3 tests: /chat/stream pre-request budget check, mid-stream truncation, and cancellation."""

from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

import main
import services.llm as llm


def _chunk(text: str | None = None, *, finish_reason: str | None = None):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(content=text),
                finish_reason=finish_reason,
            )
        ]
    )


class TestChatStreamBounds(unittest.IsolatedAsyncioTestCase):
    def test_stream_pre_request_budget_exceeded_returns_413_before_opening_stream(self):
        fake_client = MagicMock()
        fake_client.chat.completions.create = AsyncMock()
        small_env = {
            "CONTEXT_CONTROL_MODE": "enforce",
            "LLM_API_KEY": "sk-test",
            "LLM_BASE_URL": "https://provider.test/v1",
            "LLM_MODEL": "m-8k",
            "LLM_CONTEXT_WINDOW_TOKENS": "8192",
        }
        with patch.dict("os.environ", small_env), patch.object(
            llm, "model", "m-8k"
        ), patch.object(llm, "_client", fake_client), patch.object(
            main, "_load_memory_snapshot", AsyncMock()
        ), patch.object(main, "_save_memory_snapshot", AsyncMock()), patch.object(
            main, "_connect_mcp_live_servers", AsyncMock()
        ), patch.object(main, "_cleanup_mcp_live_servers", AsyncMock()):
            with TestClient(main.app, raise_server_exceptions=False) as http_client:
                resp = http_client.post(
                    "/chat/stream",
                    json={"message": "超长流式输入" * 2000},
                )
        self.assertEqual(resp.status_code, 413)
        self.assertEqual(resp.json()["code"], "context_budget_exceeded")
        fake_client.chat.completions.create.assert_not_awaited()

    def test_stream_normal_completion_and_mid_stream_length_truncation_emits_terminal_error(self):
        async def normal_gen():
            yield _chunk("你好")
            yield _chunk("世界", finish_reason="stop")

        async def truncated_gen():
            yield _chunk("部分正文")
            yield _chunk(None, finish_reason="length")

        ok_env = {
            "CONTEXT_CONTROL_MODE": "enforce",
            "LLM_API_KEY": "sk-test",
            "LLM_BASE_URL": "https://provider.test/v1",
            "LLM_MODEL": "m-32k",
            "LLM_CONTEXT_WINDOW_TOKENS": "32768",
        }
        with patch.dict("os.environ", ok_env), patch.object(
            llm, "model", "m-32k"
        ), patch.object(main, "_load_memory_snapshot", AsyncMock()), patch.object(
            main, "_save_memory_snapshot", AsyncMock()
        ), patch.object(main, "_connect_mcp_live_servers", AsyncMock()), patch.object(
            main, "_cleanup_mcp_live_servers", AsyncMock()
        ):
            with TestClient(main.app, raise_server_exceptions=False) as http_client:
                # 1. Normal completion
                c_ok = MagicMock()
                c_ok.chat.completions.create = AsyncMock(return_value=normal_gen())
                with patch.object(llm, "_client", c_ok):
                    r_ok = http_client.post("/chat/stream", json={"message": "你好"})
                self.assertEqual(r_ok.status_code, 200)
                self.assertIn("data: 你好", r_ok.text)
                self.assertIn("data: 世界", r_ok.text)
                self.assertNotIn("model_output_truncated", r_ok.text)

                # 2. Mid-stream truncation emits partial text then terminal SSE error code
                c_trunc = MagicMock()
                c_trunc.chat.completions.create = AsyncMock(return_value=truncated_gen())
                with patch.object(llm, "_client", c_trunc):
                    r_trunc = http_client.post("/chat/stream", json={"message": "长回答"})
                self.assertEqual(r_trunc.status_code, 200)
                self.assertIn("data: 部分正文", r_trunc.text)
                self.assertIn('"type": "error"', r_trunc.text)
                self.assertIn("model_output_truncated", r_trunc.text)

    async def test_stream_cancellation_propagates_cleanly(self):
        async def cancelled_gen():
            yield _chunk("片段一")
            raise asyncio.CancelledError

        c_cancel = MagicMock()
        c_cancel.chat.completions.create = AsyncMock(return_value=cancelled_gen())
        with patch.object(llm, "_client", c_cancel):
            stream = await llm.chat_stream("测试取消")
            items = []
            with self.assertRaises(asyncio.CancelledError):
                async for item in stream:
                    items.append(item)
        self.assertEqual(items, ["data: 片段一\n\n"])


if __name__ == "__main__":
    unittest.main()
