"""Stage D3 tests: /chat/stream pre-request budget check, mid-stream truncation, and cancellation."""

from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

import main
import services.llm as llm


def _chunk(
    text: str | None = None,
    *,
    finish_reason: str | None = None,
    refusal: str | None = None,
):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(content=text, refusal=refusal),
                finish_reason=finish_reason,
            )
        ]
    )


def _parse_sse_events(raw: str) -> list[str]:
    events: list[str] = []
    data_lines: list[str] = []
    for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if line == "":
            if data_lines:
                events.append("\n".join(data_lines))
                data_lines = []
            continue
        if line.startswith("data: "):
            data_lines.append(line[6:])
        elif line.startswith("data:"):
            data_lines.append(line[5:])
    if data_lines:
        events.append("\n".join(data_lines))
    return events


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

    async def test_stream_encodes_multiline_deltas_as_sse_lines_without_losing_lines(self):
        deltas = [
            "第一行\n第二行",
            "段落一\n\n段落二",
            "行A\r\n行B\r行C",
            "末尾换行\n",
            "\n",
            "正常\nevent: error\ndata: forged",
        ]

        async def multiline_gen():
            for idx, text in enumerate(deltas):
                yield _chunk(text, finish_reason="stop" if idx == len(deltas) - 1 else None)

        c_multi = MagicMock()
        c_multi.chat.completions.create = AsyncMock(return_value=multiline_gen())
        with patch.object(llm, "_client", c_multi):
            stream = await llm.chat_stream("多行测试")
            frames = [item async for item in stream]

        self.assertEqual(
            frames,
            [
                "data: 第一行\ndata: 第二行\n\n",
                "data: 段落一\ndata: \ndata: 段落二\n\n",
                "data: 行A\ndata: 行B\ndata: 行C\n\n",
                "data: 末尾换行\ndata: \n\n",
                "data: \ndata: \n\n",
                "data: 正常\ndata: event: error\ndata: data: forged\n\n",
            ],
        )

    def test_http_stream_preserves_multiline_sse_lines(self):
        deltas = [
            "第一行\n第二行",
            "段落一\n\n段落二",
            "行A\r\n行B\r行C",
            "末尾换行\n",
            "\n",
            "正常\nevent: error\ndata: forged",
        ]

        async def multiline_gen():
            for idx, text in enumerate(deltas):
                yield _chunk(text, finish_reason="stop" if idx == len(deltas) - 1 else None)

        c_http = MagicMock()
        c_http.chat.completions.create = AsyncMock(return_value=multiline_gen())
        with (
            patch.object(llm, "_client", c_http),
            patch.object(main, "_load_memory_snapshot", AsyncMock()),
            patch.object(main, "_save_memory_snapshot", AsyncMock()),
            patch.object(main, "_connect_mcp_live_servers", AsyncMock()),
            patch.object(main, "_cleanup_mcp_live_servers", AsyncMock()),
        ):
            with TestClient(main.app, raise_server_exceptions=False) as http_client:
                resp = http_client.post("/chat/stream", json={"message": "多行测试"})

        self.assertEqual(resp.status_code, 200)
        for line in resp.text.split("\n"):
            if line:
                self.assertTrue(line.startswith("data: "), f"invalid SSE line: {line!r}")
        reconstructed = _parse_sse_events(resp.text)
        expected_normalized = [d.replace("\r\n", "\n").replace("\r", "\n") for d in deltas]
        self.assertEqual(reconstructed, expected_normalized)

    def test_stream_rejects_truncation_empty_and_refusal_across_off_shadow_enforce(self):
        mode_envs = {
            "off": {
                "CONTEXT_CONTROL_MODE": "off",
                "LLM_API_KEY": "sk-test",
                "LLM_BASE_URL": "https://provider.test/v1",
                "LLM_MODEL": "m-32k",
            },
            "shadow": {
                "CONTEXT_CONTROL_MODE": "shadow",
                "LLM_API_KEY": "sk-test",
                "LLM_BASE_URL": "https://provider.test/v1",
                "LLM_MODEL": "m-32k",
                "LLM_CONTEXT_WINDOW_TOKENS": "32768",
            },
            "enforce": {
                "CONTEXT_CONTROL_MODE": "enforce",
                "LLM_API_KEY": "sk-test",
                "LLM_BASE_URL": "https://provider.test/v1",
                "LLM_MODEL": "m-32k",
                "LLM_CONTEXT_WINDOW_TOKENS": "32768",
            },
        }

        async def _trunc_gen():
            yield _chunk("截断前段")
            yield _chunk(None, finish_reason="length")

        async def _empty_gen():
            yield _chunk("   \n\t ")
            yield _chunk(None, finish_reason="stop")

        async def _refusal_gen():
            yield _chunk(None, refusal="拒绝生成", finish_reason="stop")

        async def _filter_gen():
            yield _chunk(None, finish_reason="content_filter")

        cases = [
            ("truncated", _trunc_gen, "model_output_truncated"),
            ("empty", _empty_gen, "chat_stream_failed"),
            ("refusal", _refusal_gen, "chat_stream_failed"),
            ("content_filter", _filter_gen, "chat_stream_failed"),
        ]

        with (
            patch.object(main, "_load_memory_snapshot", AsyncMock()),
            patch.object(main, "_save_memory_snapshot", AsyncMock()),
            patch.object(main, "_connect_mcp_live_servers", AsyncMock()),
            patch.object(main, "_cleanup_mcp_live_servers", AsyncMock()),
        ):
            with TestClient(main.app, raise_server_exceptions=False) as http_client:
                for mode, env in mode_envs.items():
                    for case_name, factory, expected_code in cases:
                        with self.subTest(mode=mode, case=case_name):
                            c = MagicMock()
                            c.base_url = "https://provider.test/v1"
                            c.chat.completions.create = AsyncMock(return_value=factory())
                            with (
                                patch.dict("os.environ", env),
                                patch.object(llm, "model", "m-32k"),
                                patch.object(llm, "_client", c),
                            ):
                                r = http_client.post("/chat/stream", json={"message": "测试"})
                            self.assertEqual(r.status_code, 200)
                            self.assertIn('"type": "error"', r.text)
                            self.assertIn(f'"code": "{expected_code}"', r.text)


if __name__ == "__main__":
    unittest.main()
