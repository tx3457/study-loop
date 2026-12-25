"""Tutor retrieval-only Autonomous contract tests.

These tests exercise the real tool-round policy with a simulated model.  Only
provider calls and the final business-tool dispatch boundary are mocked; tool
allowlisting, document scope checks, pause persistence, and resume restoration
remain production code.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import routers.autonomous as autonomous
import services.tool_loop as tool_loop
from routers.autonomous import AutonomousRequest, ContinueRequest
from services.autonomous_sessions import AutonomousSessionStore
from services.autonomous_snapshot import (
    AutonomousSession,
    session_from_payload,
    session_to_payload,
)


def _tool_call(call_id: str, name: str, arguments: dict) -> SimpleNamespace:
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(
            name=name,
            arguments=json.dumps(arguments, ensure_ascii=False),
        ),
    )


def _assistant_tool(call_id: str, name: str, arguments: dict) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    tool_calls=[_tool_call(call_id, name, arguments)],
                )
            )
        ]
    )


def _mock_client(responses: list[SimpleNamespace]) -> MagicMock:
    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=responses)
    return client


class TestTutorRetrievalOnly(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_store = autonomous.autonomous_sessions
        self.store = AutonomousSessionStore(
            sqlite_path=str(Path(self.temp_dir.name) / "autonomous.sqlite3")
        )
        autonomous.autonomous_sessions = self.store

    def tearDown(self) -> None:
        autonomous.autonomous_sessions = self.original_store
        self.temp_dir.cleanup()

    async def test_retrieval_only_survives_pause_and_blocks_web_and_memory_tools(self) -> None:
        selected_document = "selected.md"
        allowed_business_tools = {
            "search_document",
            "read_document_context",
            "find_in_document",
        }
        observed_rounds: list[dict] = []
        real_run_tool_round = autonomous.run_tool_round

        async def observe_tool_round(*args, **kwargs):
            observed_rounds.append(
                {
                    "schemas": {
                        schema["function"]["name"] for schema in kwargs["tools"]
                    },
                    "allowlist": set(kwargs.get("business_tool_allowlist") or ()),
                    "allowed_gated_arguments": set(
                        kwargs.get("allowed_gated_arguments") or ()
                    ),
                }
            )
            return await real_run_tool_round(*args, **kwargs)

        dispatch = AsyncMock(
            return_value=json.dumps(
                {
                    "document_id": selected_document,
                    "chunks": ["只来自选定材料的证据"],
                    "chunk_ids": [f"{selected_document}_chunk_0"],
                },
                ensure_ascii=False,
            )
        )
        initial_responses = [
            _assistant_tool(
                "search-1",
                "search_document",
                {
                    "user_id": "student",
                    "document_id": selected_document,
                    "query": "RAG",
                },
            ),
            _assistant_tool("ask-1", "ask_user", {"question": "要继续查找吗？"}),
        ]

        with (
            patch.object(autonomous, "_client", _mock_client(initial_responses)),
            patch.object(
                autonomous, "check_injection", AsyncMock(return_value=(False, ""))
            ),
            patch.object(autonomous, "get_control_revision", AsyncMock(return_value=0)),
            patch.object(autonomous, "run_tool_round", side_effect=observe_tool_round),
            patch.object(tool_loop, "dispatch_tool", dispatch),
            patch.object(
                autonomous, "web_search_backend_ready", MagicMock(return_value=True)
            ) as web_ready,
        ):
            paused = await autonomous.autonomous_agent(
                AutonomousRequest(
                    query="只查这份材料里的 RAG 证据",
                    user_id="student",
                    document_id=selected_document,
                    retrieval_only=True,
                ),
                subject="student",
            )

        self.assertTrue(paused.awaiting_user_input)
        web_ready.assert_not_called()
        inspection = await self.store.inspect(paused.conversation_id)
        self.assertIsNotNone(inspection)
        self.assertTrue(inspection.payload["retrieval_only"])
        self.assertEqual(dispatch.await_count, 1)

        resumed_responses = [
            _assistant_tool("profile-read", "get_user_profile", {"user_id": "student"}),
            _assistant_tool(
                "profile-write",
                "update_learning_profile",
                {
                    "user_id": "student",
                    "document_id": selected_document,
                    "grade_result": {"score": 1.0},
                },
            ),
            _assistant_tool("web", "search_web", {"query": "RAG"}),
            _assistant_tool(
                "other-document",
                "search_document",
                {
                    "user_id": "student",
                    "document_id": "other.md",
                    "query": "RAG",
                },
            ),
            _assistant_tool(
                "search-2",
                "search_document",
                {
                    "user_id": "student",
                    "document_id": selected_document,
                    "query": "RAG 定义",
                },
            ),
            _assistant_tool(
                "finish",
                "finalize",
                {
                    "final_answer": "已完成限定材料检索",
                    "reason": "限定范围已查找",
                    "abstained": True,
                },
            ),
        ]
        with (
            patch.object(autonomous, "_client", _mock_client(resumed_responses)),
            patch.object(autonomous, "get_control_revision", AsyncMock(return_value=0)),
            patch.object(
                autonomous, "ensure_document_available", AsyncMock(return_value=None)
            ),
            patch.object(autonomous, "run_tool_round", side_effect=observe_tool_round),
            patch.object(tool_loop, "dispatch_tool", dispatch),
            patch.object(
                autonomous, "web_search_backend_ready", MagicMock(return_value=True)
            ) as resumed_web_ready,
        ):
            resumed = await autonomous.continue_autonomous(
                ContinueRequest(
                    conversation_id=paused.conversation_id,
                    user_reply="继续",
                ),
                subject="student",
            )

        self.assertTrue(resumed.abstained)
        self.assertNotIn("已完成限定材料检索", resumed.final_answer)
        resumed_web_ready.assert_not_called()
        self.assertEqual(dispatch.await_count, 2)
        self.assertEqual(
            [call.args[0] for call in dispatch.await_args_list],
            ["search_document", "search_document"],
        )
        self.assertTrue(all(
            call.args[1].get("document_id") == selected_document
            for call in dispatch.await_args_list
        ))

        forbidden = {
            "get_user_profile",
            "update_learning_profile",
            "search_web",
            "fetch_web",
            "generate_quiz",
            "grade_answer",
        }
        self.assertTrue(observed_rounds)
        for round_contract in observed_rounds:
            self.assertEqual(round_contract["allowlist"], allowed_business_tools)
            self.assertTrue(
                allowed_business_tools.issuperset(
                    round_contract["schemas"] - {"finalize", "ask_user"}
                )
            )
            self.assertTrue(forbidden.isdisjoint(round_contract["schemas"]))
            self.assertEqual(round_contract["allowed_gated_arguments"], set())

        blocked = {
            step.tool_name: step.blocked_reason
            for step in resumed.steps
            if step.blocked_reason is not None
        }
        self.assertIsNotNone(blocked["get_user_profile"])
        self.assertIsNotNone(blocked["update_learning_profile"])
        self.assertEqual(blocked["search_document"], "document_scope_mismatch")
        self.assertNotIn("search_web", resumed.tools_called)

    def test_legacy_snapshot_without_retrieval_flag_remains_compatible(self) -> None:
        session = AutonomousSession(
            conversation_id="legacy-conversation",
            messages=[
                {"role": "system", "content": "test"},
                {"role": "user", "content": "search"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "ask-legacy",
                            "type": "function",
                            "function": {
                                "name": "ask_user",
                                "arguments": '{"question":"continue?"}',
                            },
                        }
                    ],
                },
            ],
            plan=[],
            steps=[
                autonomous.StepRecord(
                    round_index=0,
                    tool_name="ask_user",
                    tool_args={"question": "continue?"},
                )
            ],
            tools_called=[],
            rounds_used=1,
            user_id="student",
            document_id="selected.md",
            evidence_registry={},
            grounding_required=False,
            pending_ask_call_id="ask-legacy",
        )

        payload = session_to_payload(session)
        self.assertNotIn("retrieval_only", payload)
        restored = session_from_payload("legacy-conversation", payload)
        self.assertFalse(restored.retrieval_only)
