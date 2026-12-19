"""Regression tests for developer execution traces on autonomous runs."""

import asyncio
import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent))

from routers.audit import router as audit_router
from services.auth import AUTH_TOKEN_ENV, require_user_id
from services.execution_trace import (
    EXECUTION_TRACE_ENABLED_ENV,
    TRACE_ID_HEADER,
    ExecutionTraceStore,
    execution_traces,
)
from services.request_context import REQUEST_ID_HEADER, RequestContextMiddleware
from services.tool_registry import EffectMode, Tool, ToolMetadata, ToolRegistry
from services.usage import UsageLedger

_TOKEN = "trace-test-secret-token-123456"


def _make_app(registry: ToolRegistry, ledger: UsageLedger) -> FastAPI:
    app = FastAPI()
    app.add_middleware(RequestContextMiddleware)
    app.include_router(audit_router, dependencies=[Depends(require_user_id)])

    @app.post("/agent/autonomous", dependencies=[Depends(require_user_id)])
    async def run_autonomous(payload: dict):
        mode = payload.get("mode", "ok")
        if mode == "replay":
            return {"final_answer": "cached-secret-answer", "steps": [{"tool_name": "search_doc"}]}
        if mode == "parallel":
            await asyncio.gather(
                registry.invoke("slow_a", {"q": "secret-query-a"}),
                registry.invoke("slow_b", {"q": "secret-query-b"}),
            )
            ledger.record(
                "chat",
                SimpleNamespace(usage=SimpleNamespace(prompt_tokens=12, completion_tokens=8)),
            )
            return {"final_answer": "done"}
        if mode == "missing_usage":
            ledger.record("chat", SimpleNamespace(usage=None))
            return {"final_answer": "done"}
        if mode == "fail_and_unregistered":
            await registry.invoke("evil_injected_doc_name", {"secret": "top-secret-val"})
            try:
                await registry.invoke("flaky_tool", {"q": "secret-arg"})
            except RuntimeError:
                pass
            return {"final_answer": "partial"}
        await registry.invoke("retry_tool", {"q": "secret-query", "doc": "private.pdf"})
        ledger.record(
            "chat", SimpleNamespace(usage=SimpleNamespace(prompt_tokens=20, completion_tokens=5))
        )
        return {"final_answer": "secret-answer"}

    @app.post("/agent/autonomous/continue", dependencies=[Depends(require_user_id)])
    async def continue_autonomous():
        ledger.record(
            "chat", SimpleNamespace(usage=SimpleNamespace(prompt_tokens=10, completion_tokens=4))
        )
        return {"final_answer": "continued"}

    return app


def _build_registry() -> ToolRegistry:
    reg = ToolRegistry.isolated()
    attempts = {"retry": 0}

    async def retry_handler(q: str, doc: str = ""):
        attempts["retry"] += 1
        if attempts["retry"] == 1:
            raise asyncio.TimeoutError("transient secret-error-text")
        return json.dumps({"answer": "secret-output"})

    async def slow_handler(q: str):
        await asyncio.sleep(0.05)
        return '{"ok": true}'

    async def fail_handler(q: str):
        raise RuntimeError("raw-secret-exception-token")

    schema = {
        "type": "object",
        "properties": {"q": {"type": "string"}, "doc": {"type": "string"}},
        "required": ["q"],
    }
    reg.register(
        Tool(
            "retry_tool",
            "retry",
            schema,
            retry_handler,
            ToolMetadata(max_retries=2, base_delay=0.001, effect_mode=EffectMode.READ_ONLY),
        )
    )
    reg.register(
        Tool(
            "slow_a",
            "slow a",
            schema,
            slow_handler,
            ToolMetadata(max_retries=0, effect_mode=EffectMode.READ_ONLY),
        )
    )
    reg.register(
        Tool(
            "slow_b",
            "slow b",
            schema,
            slow_handler,
            ToolMetadata(max_retries=0, effect_mode=EffectMode.READ_ONLY),
        )
    )
    reg.register(
        Tool(
            "flaky_tool",
            "fail",
            schema,
            fail_handler,
            ToolMetadata(max_retries=0, effect_mode=EffectMode.READ_ONLY),
        )
    )
    return reg


class TestExecutionTrace(unittest.TestCase):
    def setUp(self):
        execution_traces.clear()
        self.addCleanup(execution_traces.clear)
        self.registry = _build_registry()
        self.ledger = UsageLedger()
        self.app = _make_app(self.registry, self.ledger)

    def test_disabled_by_default_and_anonymous_hides_trace(self):
        with patch.dict(os.environ, {AUTH_TOKEN_ENV: _TOKEN}, clear=False):
            os.environ.pop(EXECUTION_TRACE_ENABLED_ENV, None)
            with TestClient(self.app) as client:
                res = client.post(
                    "/agent/autonomous",
                    json={"mode": "ok"},
                    headers={"Authorization": f"Bearer {_TOKEN}"},
                )
                self.assertEqual(res.status_code, 200)
                self.assertNotIn(TRACE_ID_HEADER, res.headers)
                self.assertEqual(
                    client.get(
                        "/audit/execution/trc_" + "a" * 32,
                        headers={"Authorization": f"Bearer {_TOKEN}"},
                    ).status_code,
                    404,
                )

        with patch.dict(os.environ, {EXECUTION_TRACE_ENABLED_ENV: "true"}, clear=False):
            os.environ.pop(AUTH_TOKEN_ENV, None)
            with TestClient(self.app) as client:
                res = client.post("/agent/autonomous", json={"mode": "ok"})
                self.assertEqual(res.status_code, 200)
                self.assertNotIn(TRACE_ID_HEADER, res.headers)
                self.assertEqual(client.get("/audit/execution/trc_" + "a" * 32).status_code, 404)

    def test_server_trace_id_cross_user_isolation_and_redaction(self):
        forged_req_id = "req_" + "1" * 32
        env = {AUTH_TOKEN_ENV: _TOKEN, EXECUTION_TRACE_ENABLED_ENV: "true"}
        with (
            patch.dict(os.environ, env, clear=False),
            patch("services.auth.resolve_subject", return_value="user_a"),
        ):
            with TestClient(self.app) as client:
                res = client.post(
                    "/agent/autonomous",
                    json={"mode": "ok"},
                    headers={"Authorization": f"Bearer {_TOKEN}", REQUEST_ID_HEADER: forged_req_id},
                )
                self.assertEqual(res.status_code, 200)
                trace_id = res.headers.get(TRACE_ID_HEADER)
                assert trace_id is not None
                self.assertTrue(trace_id.startswith("trc_"))
                self.assertNotEqual(trace_id, forged_req_id)

                detail = client.get(
                    f"/audit/execution/{trace_id}", headers={"Authorization": f"Bearer {_TOKEN}"}
                )
                self.assertEqual(detail.status_code, 200)
                self.assertEqual(detail.headers["Cache-Control"], "private, no-store")
                body = detail.json()
                serialized = json.dumps(body, ensure_ascii=False)
                for forbidden in (
                    "secret-query",
                    "private.pdf",
                    "secret-answer",
                    "secret-output",
                    "secret-error-text",
                    _TOKEN,
                ):
                    self.assertNotIn(forbidden, serialized)
                self.assertEqual(body["steps"][0]["tool_name"], "retry_tool")
                self.assertEqual(body["steps"][0]["status"], "ok")
                self.assertEqual(body["steps"][0]["retries"], 1)
                self.assertEqual(body["model_usage"]["chat_tokens"], 25)

                with patch("services.auth.resolve_subject", return_value="user_b"):
                    other = client.get(
                        f"/audit/execution/{trace_id}",
                        headers={"Authorization": f"Bearer {_TOKEN}"},
                    )
                    self.assertEqual(other.status_code, 404)

    def test_replay_failure_and_missing_usage_are_honest(self):
        env = {AUTH_TOKEN_ENV: _TOKEN, EXECUTION_TRACE_ENABLED_ENV: "true"}
        headers = {"Authorization": f"Bearer {_TOKEN}"}
        with patch.dict(os.environ, env, clear=False):
            with TestClient(self.app) as client:
                rep = client.post("/agent/autonomous", json={"mode": "replay"}, headers=headers)
                rep_trace = client.get(
                    f"/audit/execution/{rep.headers[TRACE_ID_HEADER]}", headers=headers
                ).json()
                self.assertEqual(rep_trace["steps"], [])
                self.assertEqual(rep_trace["model_usage"]["calls"], 0)

                fail = client.post(
                    "/agent/autonomous", json={"mode": "fail_and_unregistered"}, headers=headers
                )
                fail_trace = client.get(
                    f"/audit/execution/{fail.headers[TRACE_ID_HEADER]}", headers=headers
                ).json()
                serialized = json.dumps(fail_trace, ensure_ascii=False)
                self.assertNotIn("evil_injected_doc_name", serialized)
                self.assertNotIn("raw-secret-exception-token", serialized)
                self.assertEqual(fail_trace["steps"][0]["tool_name"], "unregistered_tool")
                self.assertEqual(fail_trace["steps"][0]["status"], "error")
                self.assertEqual(fail_trace["steps"][1]["tool_name"], "flaky_tool")
                self.assertEqual(fail_trace["steps"][1]["status"], "error")

                miss = client.post(
                    "/agent/autonomous", json={"mode": "missing_usage"}, headers=headers
                )
                miss_trace = client.get(
                    f"/audit/execution/{miss.headers[TRACE_ID_HEADER]}", headers=headers
                ).json()
                self.assertEqual(miss_trace["model_usage"]["calls"], 1)
                self.assertEqual(miss_trace["model_usage"]["calls_without_usage"], 1)
                self.assertEqual(miss_trace["model_usage"]["usage_status"], "unknown")
                self.assertIsNone(miss_trace["model_usage"]["chat_tokens"])

    def test_parallel_steps_and_store_ttl_capacity(self):
        env = {AUTH_TOKEN_ENV: _TOKEN, EXECUTION_TRACE_ENABLED_ENV: "true"}
        headers = {"Authorization": f"Bearer {_TOKEN}"}
        with patch.dict(os.environ, env, clear=False):
            with TestClient(self.app) as client:
                res = client.post("/agent/autonomous", json={"mode": "parallel"}, headers=headers)
                body = client.get(
                    f"/audit/execution/{res.headers[TRACE_ID_HEADER]}", headers=headers
                ).json()
                self.assertTrue(body["has_parallel_steps"])
                self.assertGreater(body["tool_time_sum_ms"], 0)
                self.assertEqual(len(body["steps"]), 2)
                self.assertTrue(all(step["parallel"] for step in body["steps"]))

        now = [100.0]
        store = ExecutionTraceStore(max_entries=2, ttl_seconds=10.0, clock=lambda: now[0])
        ids = []
        for idx in range(3):
            t_id = f"trc_{idx:032x}"
            ids.append(t_id)
            store.put(t_id, owner_id="u1", payload={"trace_id": t_id})
        self.assertIsNone(store.get(ids[0], owner_id="u1"))
        self.assertIsNotNone(store.get(ids[2], owner_id="u1"))
        now[0] += 11.0
        self.assertIsNone(store.get(ids[2], owner_id="u1"))

    def test_concurrent_requests_stay_isolated(self):
        from services.execution_trace import begin_request_trace, finish_request_trace

        async def run_one(owner: str, tool_name: str, tokens: int) -> str:
            with patch("services.auth.resolve_subject", return_value=owner):
                trace, tok = begin_request_trace("POST", "/agent/autonomous", f"Bearer {_TOKEN}")
            try:
                await self.registry.invoke(tool_name, {"q": "x"})
                self.ledger.record(
                    "chat",
                    SimpleNamespace(
                        usage=SimpleNamespace(prompt_tokens=tokens, completion_tokens=1)
                    ),
                )
                assert trace is not None
                return trace.trace_id
            finally:
                finish_request_trace(trace, tok, http_status=200, completed=True)

        async def run_both():
            return await asyncio.gather(
                run_one("u_a", "slow_a", 10),
                run_one("u_b", "slow_b", 20),
            )

        with patch.dict(
            os.environ, {AUTH_TOKEN_ENV: _TOKEN, EXECUTION_TRACE_ENABLED_ENV: "true"}, clear=False
        ):
            id_a, id_b = asyncio.run(run_both())
        trace_a = execution_traces.get(id_a, owner_id="u_a")
        trace_b = execution_traces.get(id_b, owner_id="u_b")
        assert trace_a is not None and trace_b is not None
        self.assertEqual([s["tool_name"] for s in trace_a["steps"]], ["slow_a"])
        self.assertEqual(trace_a["model_usage"]["chat_tokens"], 11)
        self.assertEqual([s["tool_name"] for s in trace_b["steps"]], ["slow_b"])
        self.assertEqual(trace_b["model_usage"]["chat_tokens"], 21)
        self.assertIsNone(execution_traces.get(id_a, owner_id="u_b"))

    def test_trace_failure_never_breaks_request(self):
        env = {AUTH_TOKEN_ENV: _TOKEN, EXECUTION_TRACE_ENABLED_ENV: "true"}
        headers = {"Authorization": f"Bearer {_TOKEN}"}
        with (
            patch.dict(os.environ, env, clear=False),
            patch(
                "services.execution_trace.execution_traces.put", side_effect=RuntimeError("boom")
            ),
        ):
            with TestClient(self.app) as client:
                res = client.post("/agent/autonomous/continue", headers=headers)
                self.assertEqual(res.status_code, 200)


if __name__ == "__main__":
    unittest.main()


def test_model_attempts_count_failures_without_inventing_token_counts():
    import services.execution_trace as trace_mod
    from services.retry import with_retry

    trace = trace_mod.ActiveExecutionTrace(
        trace_id="synthetic", owner_id="u", endpoint="autonomous"
    )
    token = trace_mod._active_trace.set(trace)
    attempts = 0

    async def provider():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise TimeoutError("private upstream error")
        return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=9))

    try:
        with patch("services.retry.random.uniform", return_value=0):
            response = asyncio.run(
                with_retry(provider, max_retries=1, base_delay=0, timeout=1, model_kind="chat")
            )
        UsageLedger().record("chat", response)
        result = trace.finalize(http_status=200, completed=True)
    finally:
        trace_mod._active_trace.reset(token)
    assert [entry["status"] for entry in result["model_attempts"]] == ["timeout", "ok"]
    assert result["model_usage"]["calls"] == 1
    assert result["model_usage"]["usage_status"] == "partial"
    assert result["model_usage"]["prompt_tokens"] == 9
    assert result["model_usage"]["completion_tokens"] is None
    assert result["model_usage"]["chat_tokens"] is None
    assert "private upstream error" not in json.dumps(result)
