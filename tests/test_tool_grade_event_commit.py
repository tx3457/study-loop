"""Stage B3 tests: server-minted single-question grade event provenance, idempotency, and crash recovery."""

from __future__ import annotations

import asyncio
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException
from langgraph.store.memory import InMemoryStore

import routers.autonomous as au
import services.memory as memory
import services.tools as tools
from models.grader import GradingReport, QuestionGrade
from models.quiz import Question
from services.autonomous_sessions import AutonomousSessionStore
from services.autonomous_snapshot import session_from_payload
from services.memory import MemorySessionConflictError
from services.memory_persist import load_snapshot, save_snapshot
from services.tool_registry import ToolPolicyViolation, tool_registry
from services.tool_scope import (
    RequestToolScope,
    ToolResultProvenance,
    TrustedToolGradeContext,
    canonical_grade_digest,
    trusted_tool_grade_context,
)


def _tool_call(call_id: str, name: str, arguments: dict):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(
            name=name,
            arguments=json.dumps(arguments, ensure_ascii=False),
        ),
    )


def _assistant_msg(content: str | None = None, tool_calls: list | None = None):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=tool_calls)
            )
        ]
    )


def _mock_client(responses: list):
    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=responses)
    return client


def _make_ctx(
    *,
    event_id: str,
    subject: str,
    document_id: str,
    grade_payload: dict,
    observed_at: str = "2026-12-10T09:00:00",
    logical_session_id: str = "ls_test_session",
    grade_call_id: str = "g1",
) -> TrustedToolGradeContext:
    return TrustedToolGradeContext(
        event_id=event_id,
        subject=subject,
        document_id=document_id,
        logical_session_id=logical_session_id,
        grade_call_id=grade_call_id,
        grade_digest=canonical_grade_digest(grade_payload),
        observed_at=observed_at,
    )


class TestToolGradeEventCommit(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.snap_path = str(Path(self.temp_dir.name) / "memory.json")

        self.store_patch = patch.object(memory, "store", InMemoryStore())
        self.store_patch.start()
        self.addCleanup(self.store_patch.stop)

        self.db_patch = patch.object(memory, "DATABASE_URL", None)
        self.db_patch.start()
        self.addCleanup(self.db_patch.stop)

        self.snap_patch = patch.object(
            tools,
            "persist_memory_snapshot",
            AsyncMock(side_effect=lambda: save_snapshot(self.snap_path)),
        )
        self.snap_patch.start()
        self.addCleanup(self.snap_patch.stop)

        self.mem_snap_patch = patch.object(
            memory,
            "persist_memory_snapshot",
            AsyncMock(side_effect=lambda *, strict=False: save_snapshot(self.snap_path)),
        )
        self.mem_snap_patch.start()
        self.addCleanup(self.mem_snap_patch.stop)

        self.original_session_store = au.autonomous_sessions
        au.autonomous_sessions = AutonomousSessionStore(
            sqlite_path=str(Path(self.temp_dir.name) / "sessions.sqlite3")
        )
        self.addCleanup(setattr, au, "autonomous_sessions", self.original_session_store)

    async def test_direct_update_context_validation_and_trusted_success(self):
        grade = {
            "question": "链式法则",
            "user_answer": "错",
            "correct_answer": "f'(g(x))g'(x)",
            "score": 0.0,
            "knowledge_gap": "链式法则",
        }
        # Missing context
        with self.assertRaises(ToolPolicyViolation) as missing:
            await tools._update_learning_profile("u1", "doc-1", grade)
        self.assertEqual(missing.exception.reason, "missing_grade_event_context")

        # Forged prefix
        bad_prefix = _make_ctx(
            event_id="forged_123", subject="u1", document_id="doc-1", grade_payload=grade
        )
        with trusted_tool_grade_context(bad_prefix), self.assertRaises(ToolPolicyViolation) as e1:
            await tools._update_learning_profile("u1", "doc-1", grade)
        self.assertEqual(e1.exception.reason, "grade_event_context_mismatch")

        # Cross-document mismatch
        wrong_doc = _make_ctx(
            event_id="tge_doc_mismatch", subject="u1", document_id="doc-2", grade_payload=grade
        )
        with trusted_tool_grade_context(wrong_doc), self.assertRaises(ToolPolicyViolation) as e2:
            await tools._update_learning_profile("u1", "doc-1", grade)
        self.assertEqual(e2.exception.reason, "grade_event_context_mismatch")

        # Payload digest mismatch
        good_ctx = _make_ctx(
            event_id="tge_digest_check", subject="u1", document_id="doc-1", grade_payload=grade
        )
        tampered = {**grade, "score": 1.0}
        with trusted_tool_grade_context(good_ctx), self.assertRaises(ToolPolicyViolation) as e3:
            await tools._update_learning_profile("u1", "doc-1", tampered)
        self.assertEqual(e3.exception.reason, "grade_event_payload_mismatch")

        # Valid trusted context succeeds
        with trusted_tool_grade_context(good_ctx):
            raw = await tools._update_learning_profile("u1", "doc-1", grade)
        out = json.loads(raw)
        self.assertEqual(out["event_id"], "tge_digest_check")
        self.assertEqual(out["mastery"], 0.0)
        self.assertEqual(out["weak_points_added"], ["链式法则"])

    async def test_update_blocked_on_missing_same_batch_unbound_and_stale_grade(self):
        update_tool = tool_registry.get("update_learning_profile")
        spy = AsyncMock(wraps=update_tool.handler)

        # 1. Missing prior grade_answer
        client1 = _mock_client([
            _assistant_msg(tool_calls=[
                _tool_call(
                    "u1",
                    "update_learning_profile",
                    {"user_id": "u1", "document_id": "doc-1", "grade_result": {"score": 1.0}},
                )
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("f1", "finalize", {"final_answer": "blocked", "reason": "ok"})
            ]),
        ])
        with patch.object(au, "_client", client1), patch.object(
            au, "check_injection", AsyncMock(return_value=(False, ""))
        ), patch.object(update_tool, "handler", new=spy):
            out1 = await au.autonomous_agent(
                au.AutonomousRequest(query="更新", user_id="u1", document_id="doc-1"),
                subject="u1",
            )
        spy.assert_not_awaited()
        self.assertEqual(out1.steps[0].blocked_reason, "missing_grade_event_source")

        # 2. Same-batch unfinished grade_answer + update_learning_profile
        client2 = _mock_client([
            _assistant_msg(tool_calls=[
                _tool_call(
                    "g1",
                    "grade_answer",
                    {"question": "1+1", "answer": "2", "correct_answer": "2"},
                ),
                _tool_call(
                    "u2",
                    "update_learning_profile",
                    {"user_id": "u1", "document_id": "doc-1", "grade_result": {"score": 1.0}},
                ),
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("f2", "finalize", {"final_answer": "done", "reason": "ok"})
            ]),
        ])
        with patch.object(au, "_client", client2), patch.object(
            au, "check_injection", AsyncMock(return_value=(False, ""))
        ), patch.object(update_tool, "handler", new=spy):
            out2 = await au.autonomous_agent(
                au.AutonomousRequest(query="同批", user_id="u1", document_id="doc-1"),
                subject="u1",
            )
        spy.assert_not_awaited()
        update_step = next(s for s in out2.steps if s.tool_name == "update_learning_profile")
        self.assertEqual(update_step.blocked_reason, "missing_grade_event_source")

        # 3. Unbound grade_answer before document lock cannot be written later
        client3 = _mock_client([
            _assistant_msg(tool_calls=[
                _tool_call(
                    "g_unbound",
                    "grade_answer",
                    {"question": "1+1", "answer": "2", "correct_answer": "2"},
                )
            ]),
            _assistant_msg(tool_calls=[
                _tool_call(
                    "u_unbound",
                    "update_learning_profile",
                    {"user_id": "u1", "document_id": "doc-1", "grade_result": {}},
                )
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("f3", "finalize", {"final_answer": "done", "reason": "ok"})
            ]),
        ])
        with patch.object(au, "_client", client3), patch.object(
            au, "check_injection", AsyncMock(return_value=(False, ""))
        ), patch.object(
            au, "ensure_document_available", AsyncMock()
        ), patch.object(update_tool, "handler", new=spy):
            out3 = await au.autonomous_agent(
                au.AutonomousRequest(query="未绑定", user_id="u1"),
                subject="u1",
            )
        spy.assert_not_awaited()
        update_step3 = next(s for s in out3.steps if s.tool_name == "update_learning_profile")
        self.assertEqual(update_step3.blocked_reason, "unbound_grade_result")

        # 4. Stale logical_session_id in tool_scope provenance is rejected
        from services.tool_loop import run_tool_round

        grade_json = json.dumps({"question": "1+1", "score": 1.0, "is_correct": True})
        stale_scope = RequestToolScope.for_request(
            subject="u1",
            document_id="doc-1",
            logical_session_id="ls_current",
        )
        stale_scope.tool_result_provenance["g_old"] = ToolResultProvenance(
            call_id="g_old",
            tool_name="grade_answer",
            subject="u1",
            memory_mode="document",
            document_id="doc-1",
            scope_version=0,
            grade_event_id="tge_from_old_session",
            grade_digest=canonical_grade_digest(json.loads(grade_json)),
            observed_at="2026-12-10T09:00:00",
            logical_session_id="ls_stale_other",
        )
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "g_old",
                        "type": "function",
                        "function": {"name": "grade_answer", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "g_old", "content": grade_json},
        ]
        stale_client = _mock_client([
            _assistant_msg(tool_calls=[
                _tool_call(
                    "u_stale",
                    "update_learning_profile",
                    {"user_id": "u1", "document_id": "doc-1", "grade_result": {}},
                )
            ])
        ])
        with patch.object(update_tool, "handler", new=spy):
            rnd = await run_tool_round(
                messages,
                tools=tools.get_tool_definitions(),
                client=stale_client,
                user_id="u1",
                tool_scope=stale_scope,
            )
        spy.assert_not_awaited()
        self.assertEqual(rnd.outcomes[0].kind, "blocked")
        self.assertEqual(rnd.outcomes[0].blocked_reason, "stale_grade_event_identity")

    async def test_two_independent_identical_grades_create_distinct_events_without_inflating_formal_counts(self):
        async def run_one_turn():
            client = _mock_client([
                _assistant_msg(tool_calls=[
                    _tool_call(
                        "g1",
                        "grade_answer",
                        {
                            "question": "链式法则",
                            "answer": "错误答案",
                            "correct_answer": "f'(g(x))g'(x)",
                            "evidence": "复合函数求导",
                        },
                    )
                ]),
                _assistant_msg(tool_calls=[
                    _tool_call(
                        "u1",
                        "update_learning_profile",
                        {"user_id": "u-ind", "document_id": "calc.md", "grade_result": {}},
                    )
                ]),
                _assistant_msg(tool_calls=[
                    _tool_call("f1", "finalize", {"final_answer": "完成", "reason": "ok"})
                ]),
            ])
            with patch.object(au, "_client", client), patch.object(
                au, "check_injection", AsyncMock(return_value=(False, ""))
            ):
                return await au.autonomous_agent(
                    au.AutonomousRequest(query="单题批改", user_id="u-ind", document_id="calc.md"),
                    subject="u-ind",
                )

        with patch.object(memory, "_now_iso", return_value="2026-12-10T09:00:00"):
            await run_one_turn()
        with patch.object(memory, "_now_iso", return_value="2026-12-10T10:00:00"):
            await run_one_turn()

        events = memory._search_all_items(("users", "u-ind", "tool_grade_events"))
        self.assertEqual(len(events), 2)
        self.assertTrue(all(ev.key.startswith("tge_") for ev in events))
        self.assertTrue(all(ev.value["status"] == "complete" for ev in events))
        self.assertEqual(len({ev.key for ev in events}), 2)

        wp_state = await memory.read_bank_state("u-ind", "weak_points")
        self.assertEqual(wp_state["points"][0]["occurrences"], 2)

        # Must NEVER inflate formal quiz counts, session_sources, error_log, or review_schedule
        self.assertEqual(await memory.get_user_session_count("u-ind"), 0)
        self.assertEqual(memory._search_all_items(("users", "u-ind", "session_sources")), [])
        self.assertEqual(await memory.list_errors("u-ind", "calc.md"), [])
        self.assertIsNone(await memory.read_bank_state("u-ind", "review_schedule"))

    async def test_same_run_duplicate_write_is_still_blocked(self):
        client = _mock_client([
            _assistant_msg(tool_calls=[
                _tool_call(
                    "g1",
                    "grade_answer",
                    {"question": "1+1", "answer": "2", "correct_answer": "2"},
                )
            ]),
            _assistant_msg(tool_calls=[
                _tool_call(
                    "u1",
                    "update_learning_profile",
                    {"user_id": "u-dup", "document_id": "doc-1", "grade_result": {}},
                )
            ]),
            _assistant_msg(tool_calls=[
                _tool_call(
                    "u2",
                    "update_learning_profile",
                    {"user_id": "u-dup", "document_id": "doc-1", "grade_result": {}},
                )
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("f1", "finalize", {"final_answer": "完成", "reason": "ok"})
            ]),
        ])
        with patch.object(au, "_client", client), patch.object(
            au, "check_injection", AsyncMock(return_value=(False, ""))
        ):
            out = await au.autonomous_agent(
                au.AutonomousRequest(query="重复写", user_id="u-dup", document_id="doc-1"),
                subject="u-dup",
            )
        update_steps = [s for s in out.steps if s.tool_name == "update_learning_profile"]
        self.assertEqual(len(update_steps), 2)
        self.assertIsNone(update_steps[0].blocked_reason)
        self.assertEqual(update_steps[1].blocked_reason, "duplicate_within_run")
        events = memory._search_all_items(("users", "u-dup", "tool_grade_events"))
        self.assertEqual(len(events), 1)

    async def test_same_event_id_idempotent_replay_and_conflicting_payload_rejected(self):
        grade_a = {"question": "Q", "user_answer": "错", "correct_answer": "对", "score": 0.0, "knowledge_gap": "导数"}
        digest_a = canonical_grade_digest(grade_a)
        first = await memory.commit_tool_grade_event(
            user_id="u-idem",
            document_id="doc-1",
            score=0.0,
            gaps=["导数"],
            event_id="tge_idem_1",
            grade_digest=digest_a,
            observed_at="2026-12-10T09:00:00",
            logical_session_id="ls_1",
            grade_call_id="g1",
            persist_fn=tools.persist_memory_snapshot,
        )
        replay = await memory.commit_tool_grade_event(
            user_id="u-idem",
            document_id="doc-1",
            score=0.0,
            gaps=["导数"],
            event_id="tge_idem_1",
            grade_digest=digest_a,
            observed_at="2026-12-10T09:00:00",
            logical_session_id="ls_1",
            grade_call_id="g1",
            persist_fn=tools.persist_memory_snapshot,
        )
        self.assertEqual(replay, first)
        wp = await memory.read_bank_state("u-idem", "weak_points")
        self.assertEqual(wp["points"][0]["occurrences"], 1)

        # Conflicting payload with same event_id must fail with zero mutation
        before_mastery = copy.deepcopy(await memory.read_bank_state("u-idem", "mastery"))
        before_wp = copy.deepcopy(wp)
        with self.assertRaises(MemorySessionConflictError):
            await memory.commit_tool_grade_event(
                user_id="u-idem",
                document_id="doc-1",
                score=1.0,
                gaps=[],
                event_id="tge_idem_1",
                grade_digest=canonical_grade_digest({**grade_a, "score": 1.0}),
                observed_at="2026-12-10T09:00:00",
                logical_session_id="ls_1",
                grade_call_id="g1",
                persist_fn=tools.persist_memory_snapshot,
            )
        self.assertEqual(await memory.read_bank_state("u-idem", "mastery"), before_mastery)
        self.assertEqual(await memory.read_bank_state("u-idem", "weak_points"), before_wp)

    async def test_crash_recovery_across_all_five_interrupt_boundaries_matches_clean_commit(self):
        grade = {
            "question": "泰勒展开",
            "user_answer": "错",
            "correct_answer": "f(0)+f'(0)x",
            "score": 0.25,
            "knowledge_gap": "泰勒展开",
        }
        digest = canonical_grade_digest(grade)
        event_id = "tge_crash_boundary_1"
        observed_at = "2026-12-10T08:00:00"

        async def run_clean(user_id: str):
            with patch.object(memory, "_now_iso", return_value=observed_at):
                resp = await memory.commit_tool_grade_event(
                    user_id=user_id,
                    document_id="calc.md",
                    score=0.25,
                    gaps=["泰勒展开"],
                    event_id=event_id,
                    grade_digest=digest,
                    observed_at=observed_at,
                    logical_session_id="ls_crash",
                    grade_call_id="g1",
                    persist_fn=tools.persist_memory_snapshot,
                )
            return resp, await self._snapshot_user_state(user_id)

        clean_resp, clean_state = await run_clean("u-clean")

        boundaries = [
            "after_pending",
            "after_mastery",
            "after_weak_points",
            "before_disk_flush",
            "after_disk_flush_before_response",
        ]
        async def run_boundary(boundary: str):
            uid = f"u-{boundary}"
            real_update_mastery = memory._update_mastery_sync
            real_append_wp = memory._append_weak_points_sync
            real_persist = tools.persist_memory_snapshot
            injected = {"fired": False}

            def fail_before_mastery(*args, **kwargs):
                if not injected["fired"]:
                    injected["fired"] = True
                    raise RuntimeError("crash after pending creation")
                return real_update_mastery(*args, **kwargs)

            def fail_before_wp(*args, **kwargs):
                if not injected["fired"]:
                    injected["fired"] = True
                    raise RuntimeError("crash after mastery")
                return real_append_wp(*args, **kwargs)

            class _FailingCompleteStoreProxy:
                def __init__(self, inner):
                    self._inner = inner

                def __getattr__(self, name):
                    return getattr(self._inner, name)

                def put(self, ns, key, value, *args, **kwargs):
                    if (
                        not injected["fired"]
                        and ns == ("users", uid, "tool_grade_events")
                        and isinstance(value, dict)
                        and value.get("status") == "complete"
                    ):
                        injected["fired"] = True
                        raise RuntimeError("crash after weak_points before complete")
                    return self._inner.put(ns, key, value, *args, **kwargs)

            async def fail_disk_flush():
                if not injected["fired"]:
                    injected["fired"] = True
                    return False
                return await real_persist()

            async def fail_after_disk_flush():
                ok = await real_persist()
                if not injected["fired"]:
                    injected["fired"] = True
                    raise RuntimeError("crash after disk flush before response")
                return ok

            patches = []
            persist_fn = real_persist
            if boundary == "after_pending":
                patches.append(patch.object(memory, "_update_mastery_sync", side_effect=fail_before_mastery))
            elif boundary == "after_mastery":
                patches.append(patch.object(memory, "_append_weak_points_sync", side_effect=fail_before_wp))
            elif boundary == "after_weak_points":
                patches.append(patch.object(memory, "store", _FailingCompleteStoreProxy(memory.store)))
            elif boundary == "before_disk_flush":
                persist_fn = fail_disk_flush
            elif boundary == "after_disk_flush_before_response":
                persist_fn = fail_after_disk_flush

            for p in patches:
                p.start()
            try:
                with patch.object(memory, "_now_iso", return_value=observed_at):
                    with self.assertRaises(RuntimeError):
                        await memory.commit_tool_grade_event(
                            user_id=uid,
                            document_id="calc.md",
                            score=0.25,
                            gaps=["泰勒展开"],
                            event_id=event_id,
                            grade_digest=digest,
                            observed_at=observed_at,
                            logical_session_id="ls_crash",
                            grade_call_id="g1",
                            persist_fn=persist_fn,
                        )
            finally:
                for p in patches:
                    p.stop()

            # Repair/replay at a LATER wall clock (T+5h) must keep original observed_at!
            with patch.object(memory, "_now_iso", return_value="2026-12-10T13:00:00"):
                repaired_resp = await memory.commit_tool_grade_event(
                    user_id=uid,
                    document_id="calc.md",
                    score=0.25,
                    gaps=["泰勒展开"],
                    event_id=event_id,
                    grade_digest=digest,
                    observed_at=observed_at,
                    logical_session_id="ls_crash",
                    grade_call_id="g1",
                    persist_fn=real_persist,
                )

            expected_resp = {**clean_resp, "user_id": uid}
            self.assertEqual(repaired_resp, expected_resp)
            repaired_state = await self._snapshot_user_state(uid)
            self.assertEqual(repaired_state["mastery_val"], clean_state["mastery_val"])
            self.assertEqual(repaired_state["weak_points"], clean_state["weak_points"])
            self.assertEqual(repaired_state["event_status"], "complete")
            self.assertEqual(repaired_state["event_observed_at"], observed_at)

        for boundary in boundaries:
            with self.subTest(boundary=boundary):
                await run_boundary(boundary)

    async def _snapshot_user_state(self, user_id: str) -> dict:
        mastery_state = await memory.read_bank_state(user_id, "mastery")
        wp_state = await memory.read_bank_state(user_id, "weak_points")
        events = memory._search_all_items(("users", user_id, "tool_grade_events"))
        return {
            "mastery_val": mastery_state.get("calc.md") if mastery_state else None,
            "weak_points": wp_state.get("points") if wp_state else None,
            "event_status": events[0].value["status"] if events else None,
            "event_observed_at": events[0].value["observed_at"] if events else None,
        }

    async def test_simulated_clock_out_of_order_replay_preserves_original_observed_at(self):
        g_late = {"question": "早题", "score": 0.0, "knowledge_gap": "洛必达法则"}
        g_new = {"question": "晚题", "score": 1.0, "knowledge_gap": "洛必达法则"}
        # Later event (T2) commits first
        with patch.object(memory, "_now_iso", return_value="2026-12-10T11:00:00"):
            await memory.commit_tool_grade_event(
                user_id="u-ooo",
                document_id="calc.md",
                score=1.0,
                gaps=["洛必达法则"],
                event_id="tge_b_later",
                grade_digest=canonical_grade_digest(g_new),
                observed_at="2026-12-10T11:00:00",
                logical_session_id="ls_b",
                grade_call_id="gb",
                persist_fn=tools.persist_memory_snapshot,
            )
        # Earlier event (T1) arrives late when wall clock is T3 (15:00)
        with patch.object(memory, "_now_iso", return_value="2026-12-10T15:00:00"):
            await memory.commit_tool_grade_event(
                user_id="u-ooo",
                document_id="calc.md",
                score=0.0,
                gaps=["洛必达法则"],
                event_id="tge_a_earlier",
                grade_digest=canonical_grade_digest(g_late),
                observed_at="2026-12-10T09:00:00",
                logical_session_id="ls_a",
                grade_call_id="ga",
                persist_fn=tools.persist_memory_snapshot,
            )

        # Chronological EMA order: T1 (0.0) then T2 (1.0) => 0.0 * 0.6 + 1.0 * 0.4 = 0.4
        self.assertEqual(await memory.get_mastery("u-ooo", "calc.md"), 0.4)
        wp_state = await memory.read_bank_state("u-ooo", "weak_points")
        point = wp_state["points"][0]
        self.assertEqual(point["occurrences"], 2)
        self.assertEqual(point["first_seen"], "2026-12-10T09:00:00")
        self.assertEqual(point["last_seen"], "2026-12-10T11:00:00")

    async def test_pending_event_repaired_on_next_controlled_operation_and_blocks_new_write_on_failure(self):
        # Seed a pending event (as if crashed after pending write & reloaded from snapshot)
        pending_payload = {
            "event_id": "tge_pending_from_disk",
            "user_id": "u-rep",
            "document_id": "doc-1",
            "logical_session_id": "ls_0",
            "grade_call_id": "g0",
            "score": 0.0,
            "gaps": ["隐函数求导"],
            "grade_digest": "a" * 64,
            "payload_digest": memory._tool_grade_event_digest(
                "u-rep", "doc-1", 0.0, ["隐函数求导"], "a" * 64
            ),
            "observed_at": "2026-12-10T08:00:00",
            "status": "pending",
            "response": None,
        }
        memory.store.put(("users", "u-rep", "tool_grade_events"), "tge_pending_from_disk", pending_payload)
        self.assertTrue(save_snapshot(self.snap_path))

        # Simulate restart by reloading from snapshot
        memory.store = InMemoryStore()
        self.assertTrue(load_snapshot(self.snap_path))

        # 1. If repairing the pending event fails, the new write MUST be blocked
        with patch.object(
            memory, "_apply_tool_grade_event_record_sync", side_effect=RuntimeError("repair boom")
        ):
            with self.assertRaisesRegex(RuntimeError, "repair boom"):
                await memory.commit_tool_grade_event(
                    user_id="u-rep",
                    document_id="doc-1",
                    score=1.0,
                    gaps=[],
                    event_id="tge_blocked_new",
                    grade_digest="b" * 64,
                    observed_at="2026-12-10T10:00:00",
                    logical_session_id="ls_1",
                    grade_call_id="g1",
                    persist_fn=tools.persist_memory_snapshot,
                )
        self.assertIsNone(memory.store.get(("users", "u-rep", "tool_grade_events"), "tge_blocked_new"))

        # 2. When next controlled formal quiz commit succeeds, pending event is repaired first
        report = GradingReport(
            session_id="sess_repair_trigger",
            document_id="doc-1",
            total=1,
            correct=1,
            score=1.0,
            grades=[
                QuestionGrade(
                    index=0,
                    question="q",
                    question_type="short_answer",
                    user_answer="ok",
                    correct_answer="ok",
                    is_correct=True,
                    score=1.0,
                )
            ],
        )
        questions = [
            Question(
                index=0,
                type="short_answer",
                question="q",
                answer="ok",
                explanation="exp",
                source="chunk_0",
            )
        ]
        with patch.object(memory, "_now_iso", return_value="2026-12-10T10:00:00"):
            await memory.commit_learning_memory(
                "u-rep",
                report,
                "doc-1",
                questions=questions,
            )

        repaired = memory.store.get(("users", "u-rep", "tool_grade_events"), "tge_pending_from_disk")
        self.assertEqual(repaired.value["status"], "complete")
        # Pending 0.0 (T0=08:00) then formal quiz 1.0 (T1=10:00) -> 0.0 * 0.6 + 1.0 * 0.4 = 0.4
        self.assertEqual(await memory.get_mastery("u-rep", "doc-1"), 0.4)
        self.assertEqual(await memory.get_weak_points("u-rep", "doc-1"), ["隐函数求导"])

    async def test_cross_run_hitl_resume_preserves_grade_event_id_and_rejects_legacy_snapshot(self):
        # Step 1: Start autonomous run, grade_answer -> ask_user pause
        start_client = _mock_client([
            _assistant_msg(tool_calls=[
                _tool_call(
                    "g_hitl",
                    "grade_answer",
                    {
                        "question": "贝叶斯定理",
                        "answer": "漏了先验",
                        "correct_answer": "P(A|B)=P(B|A)P(A)/P(B)",
                        "evidence": "后验概率公式",
                    },
                )
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("ask_1", "ask_user", {"question": "确认写入学习画像吗？"})
            ]),
        ])
        with patch.object(au, "_client", start_client), patch.object(
            au, "check_injection", AsyncMock(return_value=(False, ""))
        ), patch.object(memory, "_now_iso", return_value="2026-12-10T09:30:00"):
            paused = await au.autonomous_agent(
                au.AutonomousRequest(query="批改后询问", user_id="u-hitl", document_id="prob.md"),
                subject="u-hitl",
            )
        self.assertTrue(paused.awaiting_user_input)
        inspection = await au.autonomous_sessions.inspect(paused.conversation_id)
        self.assertIsNotNone(inspection)
        saved_payload = copy.deepcopy(inspection.payload)
        prov_entry = saved_payload["tool_result_provenance"]["g_hitl"]
        minted_event_id = prov_entry["grade_event_id"]
        self.assertTrue(minted_event_id.startswith("tge_"))
        self.assertEqual(prov_entry["observed_at"], "2026-12-10T09:30:00")
        self.assertEqual(prov_entry["logical_session_id"], saved_payload["logical_session_id"])

        # Legacy / tampered snapshots lacking grade_event_id or digest must be rejected
        legacy_payload = copy.deepcopy(saved_payload)
        for key in ("grade_event_id", "grade_digest", "observed_at", "logical_session_id"):
            legacy_payload["tool_result_provenance"]["g_hitl"].pop(key, None)
        with self.assertRaises(ValueError):
            session_from_payload("conv_legacy", legacy_payload)

        tampered_payload = copy.deepcopy(saved_payload)
        for msg in tampered_payload["messages"]:
            if msg.get("role") == "tool" and msg.get("tool_call_id") == "g_hitl":
                altered = json.loads(msg["content"])
                altered["score"] = 1.0
                msg["content"] = json.dumps(altered, ensure_ascii=False)
        with self.assertRaises(ValueError):
            session_from_payload("conv_tampered", tampered_payload)

        # Also verify continue_autonomous returns 410 for legacy snapshot stored in DB
        await au.autonomous_sessions.save("conv_legacy_db", legacy_payload)
        with patch.object(au, "check_injection", AsyncMock(return_value=(False, ""))):
            with self.assertRaises(HTTPException) as legacy_exc:
                await au.continue_autonomous(
                    au.ContinueRequest(conversation_id="conv_legacy_db", user_reply="同意"),
                    subject="u-hitl",
                )
        self.assertEqual(legacy_exc.exception.status_code, 410)

        # Step 2: Resume valid snapshot in a NEW run_id -> update_learning_profile uses SAME minted_event_id
        resume_client = _mock_client([
            _assistant_msg(tool_calls=[
                _tool_call(
                    "u_after_hitl",
                    "update_learning_profile",
                    {"user_id": "u-hitl", "document_id": "prob.md", "grade_result": {}},
                )
            ]),
            _assistant_msg(tool_calls=[
                _tool_call("f_hitl", "finalize", {"final_answer": "已更新", "reason": "ok"})
            ]),
        ])
        with patch.object(au, "_client", resume_client), patch.object(
            au, "check_injection", AsyncMock(return_value=(False, ""))
        ), patch.object(
            au, "ensure_document_available", AsyncMock()
        ), patch.object(memory, "_now_iso", return_value="2026-12-10T12:00:00"):
            resumed = await au.continue_autonomous(
                au.ContinueRequest(conversation_id=paused.conversation_id, user_reply="同意"),
                subject="u-hitl",
            )
        self.assertEqual(resumed.final_answer, "已更新")
        stored_event = memory.store.get(("users", "u-hitl", "tool_grade_events"), minted_event_id)
        self.assertIsNotNone(stored_event)
        self.assertEqual(stored_event.value["status"], "complete")
        self.assertEqual(stored_event.value["observed_at"], "2026-12-10T09:30:00")
        wp = await memory.read_bank_state("u-hitl", "weak_points")
        self.assertEqual(wp["points"][0]["first_seen"], "2026-12-10T09:30:00")
        self.assertEqual(wp["points"][0]["source_session_ids"], [minted_event_id])

    async def test_dual_actor_contention_applies_same_event_once(self):
        import concurrent.futures
        import threading

        grade = {"question": "并发题", "score": 0.0, "knowledge_gap": "并查集"}
        digest = canonical_grade_digest(grade)
        start_barrier = threading.Barrier(2, timeout=2.0)

        def actor_thread():
            start_barrier.wait()
            return memory._commit_tool_grade_event_sync(
                user_id="u-race",
                document_id="algo.md",
                score=0.0,
                gaps=["并查集"],
                event_id="tge_race_1",
                grade_digest=digest,
                observed_at="2026-12-10T09:00:00",
                logical_session_id="ls_race",
                grade_call_id="g1",
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(actor_thread)
            f2 = pool.submit(actor_thread)
            r1, r2 = f1.result(timeout=5.0), f2.result(timeout=5.0)
        self.assertEqual(r1, r2)

        # Also exercise concurrent async PG-lock entrypoints via asyncio.gather
        pg_lock = threading.Lock()

        def simulated_pg_advisory_lock(_user_id, _dsn, fn):
            with pg_lock:
                return fn()

        with patch.object(memory, "DATABASE_URL", "postgresql://offline-lock-sim"), patch.object(
            memory,
            "_run_with_postgres_session_archive_lock",
            side_effect=simulated_pg_advisory_lock,
        ):
            a1, a2 = await asyncio.gather(
                memory.commit_tool_grade_event(
                    user_id="u-race",
                    document_id="algo.md",
                    score=0.0,
                    gaps=["并查集"],
                    event_id="tge_race_1",
                    grade_digest=digest,
                    observed_at="2026-12-10T09:00:00",
                    logical_session_id="ls_race",
                    grade_call_id="g1",
                    persist_fn=AsyncMock(return_value=False),
                ),
                memory.commit_tool_grade_event(
                    user_id="u-race",
                    document_id="algo.md",
                    score=0.0,
                    gaps=["并查集"],
                    event_id="tge_race_1",
                    grade_digest=digest,
                    observed_at="2026-12-10T09:00:00",
                    logical_session_id="ls_race",
                    grade_call_id="g1",
                    persist_fn=AsyncMock(return_value=False),
                ),
            )
        self.assertEqual(a1, r1)
        self.assertEqual(a2, r1)
        wp = await memory.read_bank_state("u-race", "weak_points")
        self.assertEqual(wp["points"][0]["occurrences"], 1)


if __name__ == "__main__":
    unittest.main()
