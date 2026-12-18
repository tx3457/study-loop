"""R1 write-reliability regression tests (Remediation issues 2, 12, and 5).

Covers:
  - Issue 2: learner preferences & memory controls pending/complete receipts,
    persistent snapshot failure handling, cross-bank clear crash recovery,
    stale clear retry protection for newly declared preferences, original
    response replay across revisions/restarts, concurrency, and PG snapshot no-op.
  - Issue 12: single-question tool_grade_event versioned provenance digest
    collision checks (logical_session_id, grade_call_id, observed_at) and
    legacy v1 compatibility.
  - Issue 5: app shutdown barrier rejecting new commits, draining in-flight
    and background commits before final snapshot, refusing mid-commit snapshot
    overwrites, and timeout recovery preserving the last reliable snapshot.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from langgraph.store.memory import InMemoryStore

import main
import services.learner_preferences as lp
import services.memory as memory
import services.memory_persist as memory_persist
import services.session as session_svc
import services.srs as srs
from models.grader import GradingReport, QuestionGrade
from models.quiz import Question
from models.session import QuizSession


def _sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _report(session_id: str, *, wrong: bool = False, point: str = "链式法则") -> GradingReport:
    return GradingReport(
        session_id=session_id,
        total=1,
        correct=0 if wrong else 1,
        score=0.0 if wrong else 1.0,
        grades=[
            QuestionGrade(
                index=0,
                question="求复合函数导数",
                user_answer="0" if wrong else "1",
                correct_answer="1",
                is_correct=not wrong,
                knowledge_gap=point if wrong else None,
            )
        ],
    )


def _question(source: str = "chunk-1") -> Question:
    return Question(
        question="求复合函数导数",
        answer="1",
        explanation="使用链式法则",
        options=["0", "1"],
        source=source,
        type="choice",
    )


class TestR1WriteReliability(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.snap_path = Path(self.temp_dir.name) / "memory_snapshot.json"

        self.store_patch = patch.object(memory, "store", InMemoryStore())
        self.store_patch.start()
        self.addCleanup(self.store_patch.stop)

        self.snap_patch = patch.object(
            memory_persist, "snapshot_path", return_value=str(self.snap_path)
        )
        self.snap_patch.start()
        self.addCleanup(self.snap_patch.stop)

        self.env_patch = patch.dict(
            os.environ,
            {"DATABASE_URL": "", "MEMORY_SNAPSHOT_PATH": str(self.snap_path)},
        )
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)

        memory._reset_memory_commit_lifecycle_for_tests()
        self.addCleanup(memory._reset_memory_commit_lifecycle_for_tests)

    # ── Issue 2: Preferences & Controls durability, clear recovery, replay ──

    async def test_preference_and_controls_persistent_snapshot_failure_never_returns_false_success(
        self,
    ):
        fixed_now = datetime(2026, 12, 18, 1, 0, 0, tzinfo=timezone.utc)
        cases = [
            (
                "pref-user",
                lp.DECLARED_PREFERENCES_BANK,
                lp.update_declared_preferences,
                {
                    "scope": "global",
                    "document_id": None,
                    "set_preferences": {"language": "en"},
                },
            ),
            (
                "ctrl-user",
                lp.MEMORY_CONTROLS_BANK,
                lp.update_memory_controls,
                {"pause_document_id": "A.pdf"},
            ),
        ]

        for user_id, bank, func, kwargs in cases:
            with self.subTest(user_id=user_id, bank=bank):
                failing_save = AsyncMock(return_value=False)
                with (
                    patch.object(lp, "_utc_now", return_value=fixed_now),
                    patch.object(memory, "persist_memory_snapshot", failing_save),
                ):
                    for attempt in (1, 2):
                        with self.assertRaises(RuntimeError):
                            await func(
                                user_id,
                                expected_revision=0,
                                idempotency_key="retry-key-01",
                                **kwargs,
                            )
                        self.assertEqual(failing_save.await_count, attempt)
                        raw_state = await memory.read_bank_state(user_id, bank)
                        self.assertEqual(raw_state["revision"], 1)
                        receipt = raw_state["_receipts"]["retry-key-01"]
                        self.assertEqual(receipt["status"], "pending")
                        self.assertEqual(receipt["target_revision"], 1)

                # Once snapshot persistence recovers, the same key succeeds and
                # advances revision only once while writing a complete snapshot.
                with patch.object(lp, "_utc_now", return_value=fixed_now):
                    recovered = await func(
                        user_id,
                        expected_revision=0,
                        idempotency_key="retry-key-01",
                        **kwargs,
                    )
                self.assertEqual(recovered["revision"], 1)
                state_after = await memory.read_bank_state(user_id, bank)
                self.assertEqual(state_after["revision"], 1)
                self.assertEqual(state_after["_receipts"]["retry-key-01"]["status"], "complete")

                # Replaying an already-completed receipt returns the original
                # result without invoking another flush.
                replay_save = AsyncMock(return_value=False)
                with patch.object(memory, "persist_memory_snapshot", replay_save):
                    replayed = await func(
                        user_id,
                        expected_revision=0,
                        idempotency_key="retry-key-01",
                        **kwargs,
                    )
                self.assertEqual(replayed, recovered)
                replay_save.assert_not_awaited()

                # Snapshot on disk matches the completed bank state.
                snapshot_payload = json.loads(self.snap_path.read_text(encoding="utf-8"))
                matched = [
                    rec["value"]
                    for rec in snapshot_payload["items"]
                    if rec["ns"] == ["users", user_id, bank] and rec["key"] == "current"
                ]
                self.assertEqual(len(matched), 1)
                self.assertEqual(matched[0]["revision"], 1)
                self.assertEqual(matched[0]["_receipts"]["retry-key-01"]["status"], "complete")

    async def test_preference_replay_keeps_original_effective_view_across_updates_and_restart(self):
        user_id = "pref-replay-user"
        t1 = datetime(2026, 12, 18, 2, 0, 0, tzinfo=timezone.utc)
        t2 = datetime(2026, 12, 18, 2, 5, 0, tzinfo=timezone.utc)

        with patch.object(lp, "_utc_now", return_value=t1):
            r1 = await lp.update_declared_preferences(
                user_id,
                scope="global",
                document_id=None,
                expected_revision=0,
                set_preferences={"language": "en"},
                idempotency_key="pref-k1",
            )
        with patch.object(lp, "_utc_now", return_value=t2):
            r2 = await lp.update_declared_preferences(
                user_id,
                scope="global",
                document_id=None,
                expected_revision=1,
                set_preferences={"language": "zh"},
                idempotency_key="pref-k2",
            )

        self.assertEqual(r1["revision"], 1)
        self.assertEqual(r1["effective"]["language"]["value"], "en")
        self.assertEqual(r2["revision"], 2)
        self.assertEqual(r2["effective"]["language"]["value"], "zh")

        # Replaying k1 after k2 must return r1's original effective ("en"),
        # never mixing revision=1 with recomputed revision=2 effective ("zh").
        replay_in_proc = await lp.update_declared_preferences(
            user_id,
            scope="global",
            document_id=None,
            expected_revision=0,
            set_preferences={"language": "en"},
            idempotency_key="pref-k1",
        )
        self.assertEqual(replay_in_proc, r1)
        self.assertEqual(replay_in_proc["effective"]["language"]["value"], "en")

        # Simulate clean restart from snapshot and replay k1 again.
        memory.store = InMemoryStore()
        self.assertGreater(memory_persist.load_snapshot(str(self.snap_path)), 0)
        replay_after_restart = await lp.update_declared_preferences(
            user_id,
            scope="global",
            document_id=None,
            expected_revision=0,
            set_preferences={"language": "en"},
            idempotency_key="pref-k1",
        )
        self.assertEqual(replay_after_restart, r1)
        current_resolved = await lp.resolve_effective_preferences(user_id)
        self.assertEqual(current_resolved["revision"], 2)
        self.assertEqual(current_resolved["effective"]["language"]["value"], "zh")

    async def test_interrupted_clear_recovers_and_stale_retry_never_wipes_newer_preferences(self):
        # 1. Interrupted cross-bank clear recovers cleanly on retry (Probe 2).
        u1 = "clear-recover-user"
        await lp.update_declared_preferences(
            u1,
            scope="global",
            document_id=None,
            expected_revision=0,
            set_preferences={"language": "en"},
        )
        orig_mutate = memory.mutate_bank_state

        async def fail_declared_bank(user: str, bank: str, fn):
            if bank == lp.DECLARED_PREFERENCES_BANK:
                raise RuntimeError("crash before clearing declared_preferences")
            return await orig_mutate(user, bank, fn)

        clear_params = {
            "expected_revision": 0,
            "clear_explicit_preferences_scope": "all",
            "idempotency_key": "clearkey01",
        }
        with patch.object(memory, "mutate_bank_state", fail_declared_bank):
            with self.assertRaises(RuntimeError):
                await lp.update_memory_controls(u1, **clear_params)

        ctrl_mid = await memory.read_bank_state(u1, lp.MEMORY_CONTROLS_BANK)
        self.assertEqual(ctrl_mid["revision"], 1)
        self.assertEqual(ctrl_mid["_receipts"]["clearkey01"]["status"], "pending")
        self.assertIn("language", (await lp.resolve_effective_preferences(u1))["explicit_global"])

        retried = await lp.update_memory_controls(u1, **clear_params)
        self.assertEqual(retried["revision"], 1)
        resolved_u1 = await lp.resolve_effective_preferences(u1)
        self.assertEqual(resolved_u1["explicit_global"], {})
        self.assertEqual(resolved_u1["revision"], 2)

        # Restart confirms both banks are consistent on disk.
        memory.store = InMemoryStore()
        memory_persist.load_snapshot(str(self.snap_path))
        self.assertEqual((await lp.resolve_effective_preferences(u1))["explicit_global"], {})
        self.assertEqual((await lp.get_memory_controls(u1))["revision"], 1)

        # 2. Interrupted clear followed by a newer preference declaration:
        #    old clear retry MUST NOT wipe the newly declared preference!
        u2 = "clear-stale-user"
        await lp.update_declared_preferences(
            u2,
            scope="global",
            document_id=None,
            expected_revision=0,
            set_preferences={"language": "en", "difficulty": "hard"},
        )
        clear_params_u2 = {
            "expected_revision": 0,
            "clear_explicit_preferences_scope": "all",
            "idempotency_key": "clearkey02",
        }
        with patch.object(memory, "mutate_bank_state", fail_declared_bank):
            with self.assertRaises(RuntimeError):
                await lp.update_memory_controls(u2, **clear_params_u2)

        # User declares a newer preference (revision 2) before old clear retries.
        await lp.update_declared_preferences(
            u2,
            scope="global",
            document_id=None,
            expected_revision=1,
            set_preferences={"language": "bilingual"},
            idempotency_key="newpref-u2",
        )

        # Old clear retry completes without deleting the newer language="bilingual".
        retried_u2 = await lp.update_memory_controls(u2, **clear_params_u2)
        self.assertEqual(retried_u2["revision"], 1)
        resolved_u2 = await lp.resolve_effective_preferences(u2)
        self.assertEqual(resolved_u2["explicit_global"]["language"]["value"], "bilingual")
        self.assertNotIn("difficulty", resolved_u2["explicit_global"])

        # 3. Completed clear whose response was lost, followed by a newer preference,
        #    then stale replay: newer preference must remain untouched.
        u3 = "clear-lost-response-user"
        await lp.update_declared_preferences(
            u3,
            scope="global",
            document_id=None,
            expected_revision=0,
            set_preferences={"language": "en"},
        )
        first_clear = await lp.update_memory_controls(
            u3,
            expected_revision=0,
            clear_explicit_preferences_scope="all",
            idempotency_key="clearkey03",
        )
        self.assertEqual(first_clear["revision"], 1)
        await lp.update_declared_preferences(
            u3,
            scope="global",
            document_id=None,
            expected_revision=2,
            set_preferences={"language": "zh"},
        )
        replayed_clear = await lp.update_memory_controls(
            u3,
            expected_revision=0,
            clear_explicit_preferences_scope="all",
            idempotency_key="clearkey03",
        )
        self.assertEqual(replayed_clear, first_clear)
        self.assertEqual(
            (await lp.resolve_effective_preferences(u3))["explicit_global"]["language"]["value"],
            "zh",
        )

    async def test_concurrent_preference_updates_and_postgres_noop_and_http_retry(self):
        # Concurrent identical idempotency key serializes cleanly to one revision bump.
        u_same = "concurrent-same-key"
        r_a, r_b = await asyncio.gather(
            lp.update_declared_preferences(
                u_same,
                scope="global",
                document_id=None,
                expected_revision=0,
                set_preferences={"language": "en"},
                idempotency_key="same-concurrent-key",
            ),
            lp.update_declared_preferences(
                u_same,
                scope="global",
                document_id=None,
                expected_revision=0,
                set_preferences={"language": "en"},
                idempotency_key="same-concurrent-key",
            ),
        )
        self.assertEqual(r_a, r_b)
        self.assertEqual(r_a["revision"], 1)

        # Concurrent distinct keys with same expected_revision: one wins, one gets 409 conflict.
        u_race = "concurrent-race-key"
        outcomes = await asyncio.gather(
            lp.update_declared_preferences(
                u_race,
                scope="global",
                document_id=None,
                expected_revision=0,
                set_preferences={"language": "en"},
                idempotency_key="race-k1",
            ),
            lp.update_declared_preferences(
                u_race,
                scope="global",
                document_id=None,
                expected_revision=0,
                set_preferences={"language": "zh"},
                idempotency_key="race-k2",
            ),
            return_exceptions=True,
        )
        successes = [item for item in outcomes if isinstance(item, dict)]
        conflicts = [item for item in outcomes if isinstance(item, lp.LearnerMemoryConflictError)]
        self.assertEqual(len(successes), 1)
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0].code, "revision_conflict")

        # PostgreSQL mode: local snapshot no-op (returning False) remains valid.
        u_pg = "pg-noop-user"

        def fake_pg_lock(_user_id: str, _url: str, op):
            op()

        async def fake_run_store_io(op, *, operation_name: str):
            return op()

        with (
            patch.object(memory, "DATABASE_URL", "postgresql://stub"),
            patch.dict(os.environ, {"DATABASE_URL": "postgresql://stub"}),
            patch.object(memory, "_run_with_postgres_session_archive_lock", fake_pg_lock),
            patch.object(memory, "_run_store_io", fake_run_store_io),
        ):
            pg_pref = await lp.update_declared_preferences(
                u_pg,
                scope="global",
                document_id=None,
                expected_revision=0,
                set_preferences={"language": "en"},
                idempotency_key="pg-pref-01",
            )
            pg_ctrl = await lp.update_memory_controls(
                u_pg,
                expected_revision=0,
                pause_document_id="doc1",
                idempotency_key="pg-ctrl-01",
            )
        self.assertEqual(pg_pref["revision"], 1)
        self.assertEqual(pg_ctrl["revision"], 1)
        pg_pref_state = await memory.read_bank_state(u_pg, lp.DECLARED_PREFERENCES_BANK)
        pg_ctrl_state = await memory.read_bank_state(u_pg, lp.MEMORY_CONTROLS_BANK)
        self.assertEqual(pg_pref_state["_receipts"]["pg-pref-01"]["status"], "complete")
        self.assertEqual(pg_ctrl_state["_receipts"]["pg-ctrl-01"]["status"], "complete")

    def test_http_preference_and_controls_retry_after_snapshot_failure(self):
        with (
            patch.object(main, "_load_memory_snapshot", AsyncMock()),
            patch.object(main, "_save_memory_snapshot", AsyncMock()),
            patch.object(main, "_connect_mcp_live_servers", AsyncMock()),
            patch.object(main, "_cleanup_mcp_live_servers", AsyncMock()),
            patch("routers.user.ensure_document_available", AsyncMock()),
        ):
            with TestClient(main.app, raise_server_exceptions=False) as client:
                pref_payload = {
                    "scope": "global",
                    "expected_revision": 0,
                    "set_preferences": {"language": "en"},
                }
                pref_headers = {"Idempotency-Key": "http-retry-pref-01"}
                with patch.object(memory, "persist_memory_snapshot", AsyncMock(return_value=False)):
                    fail_1 = client.put(
                        "/user/default_user/memory/preferences",
                        json=pref_payload,
                        headers=pref_headers,
                    )
                    fail_2 = client.put(
                        "/user/default_user/memory/preferences",
                        json=pref_payload,
                        headers=pref_headers,
                    )
                self.assertEqual(fail_1.status_code, 500)
                self.assertEqual(fail_2.status_code, 500)

                ok_pref = client.put(
                    "/user/default_user/memory/preferences",
                    json=pref_payload,
                    headers=pref_headers,
                )
                self.assertEqual(ok_pref.status_code, 200)
                self.assertEqual(ok_pref.json()["revision"], 1)

                ctrl_payload = {
                    "expected_revision": 0,
                    "pause_document_id": "doc1",
                }
                ctrl_headers = {"Idempotency-Key": "http-retry-ctrl-01"}
                with patch.object(memory, "persist_memory_snapshot", AsyncMock(return_value=False)):
                    c_fail_1 = client.put(
                        "/user/default_user/memory/controls",
                        json=ctrl_payload,
                        headers=ctrl_headers,
                    )
                    c_fail_2 = client.put(
                        "/user/default_user/memory/controls",
                        json=ctrl_payload,
                        headers=ctrl_headers,
                    )
                self.assertEqual(c_fail_1.status_code, 500)
                self.assertEqual(c_fail_2.status_code, 500)

                ok_ctrl = client.put(
                    "/user/default_user/memory/controls",
                    json=ctrl_payload,
                    headers=ctrl_headers,
                )
                self.assertEqual(ok_ctrl.status_code, 200)
                self.assertEqual(ok_ctrl.json()["revision"], 1)

    # ── Issue 12: Single-question tool_grade_event provenance binding ──

    async def test_tool_grade_event_rejects_same_event_id_with_different_source_provenance(self):
        base = {
            "user_id": "tge-user",
            "document_id": "A.pdf",
            "score": 0.5,
            "gaps": ["链式法则"],
            "event_id": "tge_provenance_001",
            "grade_digest": "a" * 64,
            "observed_at": "2026-12-11T03:00:00",
            "logical_session_id": "session1",
            "grade_call_id": "c1",
        }
        first = await memory.commit_tool_grade_event(**base)
        self.assertEqual(first["mastery"], 0.5)

        stored = memory.store.get(
            memory._bank_ns("tge-user", memory.TOOL_GRADE_EVENTS_BANK),
            "tge_provenance_001",
        )
        self.assertIsNotNone(stored)
        self.assertEqual(stored.value.get("payload_digest_version"), 2)

        # Identical replay returns original result without mutating mastery.
        replay = await memory.commit_tool_grade_event(**base)
        self.assertEqual(replay, first)
        self.assertEqual(await memory.get_mastery("tge-user", "A.pdf"), 0.5)

        # Mutating any immutable provenance field must raise MemorySessionConflictError.
        mutations = [
            ("logical_session_id", {"logical_session_id": "session2"}),
            ("grade_call_id", {"grade_call_id": "c2"}),
            ("observed_at", {"observed_at": "2026-12-12T03:00:00"}),
            (
                "all_provenance",
                {
                    "logical_session_id": "session2",
                    "grade_call_id": "c2",
                    "observed_at": "2026-12-12T03:00:00",
                },
            ),
        ]
        for label, overrides in mutations:
            with self.subTest(changed=label):
                with self.assertRaises(memory.MemorySessionConflictError):
                    await memory.commit_tool_grade_event(**{**base, **overrides})
        self.assertEqual(await memory.get_mastery("tge-user", "A.pdf"), 0.5)

    async def test_tool_grade_event_preserves_legacy_v1_replay_and_rejects_mismatched_or_unknown(
        self,
    ):
        user_id = "tge-legacy-user"
        event_id = "tge_legacy_001"
        v1_digest = memory._tool_grade_event_digest_v1(
            user_id, "A.pdf", 0.5, ["链式法则"], "b" * 64
        )
        legacy_response = {
            "user_id": user_id,
            "document_id": "A.pdf",
            "score": 0.5,
            "mastery": 0.5,
            "weak_points_added": ["链式法则"],
            "mode": "memory_bank_update",
            "event_id": event_id,
        }
        memory.store.put(
            memory._bank_ns(user_id, memory.TOOL_GRADE_EVENTS_BANK),
            event_id,
            {
                "event_id": event_id,
                "user_id": user_id,
                "document_id": "A.pdf",
                "logical_session_id": "legacy_session",
                "grade_call_id": "legacy_call",
                "score": 0.5,
                "gaps": ["链式法则"],
                "grade_digest": "b" * 64,
                "payload_digest": v1_digest,
                "observed_at": "2026-12-10T03:00:00",
                "status": "complete",
                "response": legacy_response,
            },
        )

        # Matching legacy replay remains compatible.
        replayed = await memory.commit_tool_grade_event(
            user_id=user_id,
            document_id="A.pdf",
            score=0.5,
            gaps=["链式法则"],
            event_id=event_id,
            grade_digest="b" * 64,
            observed_at="2026-12-10T03:00:00",
            logical_session_id="legacy_session",
            grade_call_id="legacy_call",
        )
        self.assertEqual(replayed, legacy_response)

        # Legacy record still rejects changed retained provenance.
        with self.assertRaises(memory.MemorySessionConflictError):
            await memory.commit_tool_grade_event(
                user_id=user_id,
                document_id="A.pdf",
                score=0.5,
                gaps=["链式法则"],
                event_id=event_id,
                grade_digest="b" * 64,
                observed_at="2026-12-10T03:00:00",
                logical_session_id="different_session",
                grade_call_id="legacy_call",
            )

        # Unknown / malformed digest version (including bool) fails closed.
        for bad_id, bad_version in (("tge_future_001", 99), ("tge_bool_001", True)):
            with self.subTest(bad_version=bad_version):
                memory.store.put(
                    memory._bank_ns(user_id, memory.TOOL_GRADE_EVENTS_BANK),
                    bad_id,
                    {
                        "event_id": bad_id,
                        "user_id": user_id,
                        "document_id": "A.pdf",
                        "logical_session_id": "s1",
                        "grade_call_id": "c1",
                        "score": 0.5,
                        "gaps": [],
                        "grade_digest": "c" * 64,
                        "payload_digest_version": bad_version,
                        "payload_digest": "deadbeef",
                        "observed_at": "2026-12-10T03:00:00",
                        "status": "complete",
                        "response": legacy_response,
                    },
                )
                with self.assertRaises(memory.MemorySessionConflictError):
                    await memory.commit_tool_grade_event(
                        user_id=user_id,
                        document_id="A.pdf",
                        score=0.5,
                        gaps=[],
                        event_id=bad_id,
                        grade_digest="c" * 64,
                        observed_at="2026-12-10T03:00:00",
                        logical_session_id="s1",
                        grade_call_id="c1",
                    )

    # ── Issue 5: App shutdown barrier & last reliable snapshot protection ──

    async def test_mid_commit_refuses_partial_snapshot_and_shutdown_waits_before_final_snapshot(
        self,
    ):
        user_id = "shutdown-drain-user"
        with patch.object(memory, "_now_iso", return_value="2026-12-18T01:00:00"):
            await memory.commit_learning_memory(
                user_id, _report("baseline", wrong=False), "A.pdf", questions=[_question()]
            )
        baseline_sha = _sha256_file(self.snap_path)

        entered = asyncio.Event()
        allow = asyncio.Event()
        orig_semantic = memory.update_semantic_memory

        async def slow_semantic(*args, **kwargs):
            entered.set()
            await allow.wait()
            return await orig_semantic(*args, **kwargs)

        # Exercise a non-SQLite-outbox entrypoint (write_objective_profile).
        legacy_session = QuizSession(
            session_id="case-drain",
            document_id="A.pdf",
            user_id=user_id,
            questions=[_question()],
            user_answers=["0"],
            status="completed",
        )

        with (
            patch.object(memory, "_now_iso", return_value="2026-12-18T02:00:00"),
            patch.object(memory, "update_semantic_memory", slow_semantic),
            patch.object(memory, "_MEMORY_COMMIT_CANCEL_DRAIN_TIMEOUT_SECONDS", 0.01),
            patch.object(memory, "_MEMORY_COMMIT_SHUTDOWN_DRAIN_TIMEOUT_SECONDS", 2.0),
        ):
            caller = asyncio.create_task(
                session_svc.write_objective_profile(legacy_session, "case-drain")
            )
            await asyncio.wait_for(entered.wait(), 1.0)
            caller.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await caller

            self.assertEqual(len(memory._BACKGROUND_MEMORY_COMMITS), 1)

            # A direct snapshot attempt while the background commit is mid-write
            # must fail closed and leave the baseline reliable snapshot untouched.
            self.assertFalse(await memory_persist.persist_snapshot())
            self.assertEqual(_sha256_file(self.snap_path), baseline_sha)

            # Begin shutdown barrier: new commits are immediately rejected while
            # shutdown waits for the already-started background commit.
            shutdown_task = asyncio.create_task(main._save_memory_snapshot())
            await asyncio.sleep(0.02)
            self.assertFalse(shutdown_task.done())
            with self.assertRaises(memory.MemoryCommitShuttingDownError):
                await memory.commit_learning_memory(
                    user_id, _report("rejected-during-shutdown"), "A.pdf"
                )

            allow.set()
            await asyncio.wait_for(shutdown_task, 2.0)

        # Final snapshot on disk must now contain the complete second commit.
        self.assertNotEqual(_sha256_file(self.snap_path), baseline_sha)
        memory.store = InMemoryStore()
        memory._reset_memory_commit_lifecycle_for_tests()
        memory_persist.load_snapshot(str(self.snap_path))
        self.assertEqual(await memory.get_mastery(user_id, "A.pdf"), 0.6)
        self.assertTrue(await memory.get_weak_points(user_id, "A.pdf"))
        review_state = await memory.read_bank_state(user_id, srs._REVIEW_BANK)
        self.assertTrue(review_state and review_state.get("items"))

    async def test_lifespan_shutdown_timeout_preserves_reliable_snapshot_and_recovers_on_restart(
        self,
    ):
        user_id = "shutdown-timeout-user"
        with patch.object(memory, "_now_iso", return_value="2026-12-18T01:00:00"):
            await memory.commit_learning_memory(
                user_id, _report("baseline", wrong=False), "A.pdf", questions=[_question()]
            )
        baseline_sha = _sha256_file(self.snap_path)

        entered = asyncio.Event()
        allow = asyncio.Event()
        orig_semantic = memory.update_semantic_memory

        async def slow_semantic(*args, **kwargs):
            entered.set()
            await allow.wait()
            return await orig_semantic(*args, **kwargs)

        vectorstore_shutdown = AsyncMock()
        provider_close = AsyncMock()

        async def run_timed_out_lifespan():
            async with main.lifespan(main.app):
                caller = asyncio.create_task(
                    memory.commit_learning_memory(
                        user_id,
                        _report("timed-out-case", wrong=True, point="链式法则"),
                        "A.pdf",
                        questions=[_question()],
                    )
                )
                await asyncio.wait_for(entered.wait(), 1.0)
                caller.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await caller

        try:
            with (
                patch.object(memory, "_now_iso", return_value="2026-12-18T02:00:00"),
                patch.object(memory, "update_semantic_memory", slow_semantic),
                patch.object(memory, "_MEMORY_COMMIT_CANCEL_DRAIN_TIMEOUT_SECONDS", 0.01),
                patch.object(memory, "_MEMORY_COMMIT_SHUTDOWN_DRAIN_TIMEOUT_SECONDS", 0.03),
                patch.object(main, "_connect_mcp_live_servers", AsyncMock()),
                patch.object(main, "_cleanup_mcp_live_servers", AsyncMock()),
                patch.object(main, "_start_vectorstore_io", AsyncMock()),
                patch.object(main, "_shutdown_vectorstore_io", vectorstore_shutdown),
                patch.object(main, "close_managed_provider_clients", provider_close),
            ):
                with self.assertRaises(memory.MemoryShutdownTimeoutError) as raised:
                    await run_timed_out_lifespan()
            self.assertGreaterEqual(raised.exception.pending_count, 1)
            self.assertTrue(raised.exception.snapshot_preserved)
            # Downstream lifespan cleanup still executed even on timeout error.
            vectorstore_shutdown.assert_awaited_once()
            provider_close.assert_awaited_once()

            # Last reliable snapshot file is bit-for-bit preserved!
            self.assertEqual(_sha256_file(self.snap_path), baseline_sha)

            # Recoverable pending sidecar exists with the incomplete commit payload.
            pending_file = Path(memory_persist.pending_commits_path(str(self.snap_path)))
            self.assertTrue(pending_file.exists())
            pending_payload = json.loads(pending_file.read_text(encoding="utf-8"))
            self.assertEqual(pending_payload["version"], 1)
            self.assertTrue(pending_payload["snapshot_preserved"])
            self.assertEqual(
                [item["session_id"] for item in pending_payload["pending_commits"]],
                ["timed-out-case"],
            )
        finally:
            # Drain the timed-out background task in-process without letting the
            # dying old process overwrite the preserved baseline snapshot file.
            with patch.object(memory, "persist_memory_snapshot", AsyncMock(return_value=True)):
                allow.set()
                if memory._BACKGROUND_MEMORY_COMMITS:
                    await asyncio.gather(
                        *list(memory._BACKGROUND_MEMORY_COMMITS), return_exceptions=True
                    )

        # Confirm the baseline snapshot file was still never overwritten before restart.
        self.assertEqual(_sha256_file(self.snap_path), baseline_sha)

        # Simulate clean restart into a brand-new InMemoryStore via main.lifespan.
        memory.store = InMemoryStore()
        with (
            patch.object(memory, "_now_iso", return_value="2026-12-18T02:00:00"),
            patch.object(main, "_connect_mcp_live_servers", AsyncMock()),
            patch.object(main, "_cleanup_mcp_live_servers", AsyncMock()),
            patch.object(main, "_start_vectorstore_io", AsyncMock()),
            patch.object(main, "_shutdown_vectorstore_io", AsyncMock()),
            patch.object(main, "close_managed_provider_clients", AsyncMock()),
        ):
            async with main.lifespan(main.app):
                self.assertEqual(await memory.get_mastery(user_id, "A.pdf"), 0.6)
                self.assertEqual(await memory.get_weak_points(user_id, "A.pdf"), ["链式法则"])
                self.assertEqual(await memory.get_user_session_count(user_id, "A.pdf"), 2)
                review_state = await memory.read_bank_state(user_id, srs._REVIEW_BANK)
                self.assertTrue(review_state and review_state.get("items"))
                self.assertFalse(
                    Path(memory_persist.pending_commits_path(str(self.snap_path))).exists()
                )
        self.assertNotEqual(_sha256_file(self.snap_path), baseline_sha)

    async def test_tool_grade_timeout_recovery_and_postgres_shutdown_noop(self):
        # 1. Non-outbox commit_tool_grade_event stuck in persistence on shutdown timeout
        #    preserves baseline snapshot, records pending sidecar, and recovers on startup.
        user_id = "tge-shutdown-user"
        with patch.object(memory, "_now_iso", return_value="2026-12-18T01:00:00"):
            await memory.commit_learning_memory(
                user_id, _report("baseline", wrong=False), "A.pdf", questions=[_question()]
            )
        baseline_sha = _sha256_file(self.snap_path)

        entered = asyncio.Event()
        allow = asyncio.Event()

        async def slow_persist() -> bool:
            entered.set()
            await allow.wait()
            # Simulate process termination after shutdown timeout without overwriting disk.
            return True

        in_flight = asyncio.create_task(
            memory.commit_tool_grade_event(
                user_id=user_id,
                document_id="A.pdf",
                score=0.0,
                gaps=["极限定义"],
                event_id="tge_shutdown_001",
                grade_digest="d" * 64,
                observed_at="2026-12-18T03:00:00",
                logical_session_id="ls_shutdown",
                grade_call_id="call_shutdown",
                persist_fn=slow_persist,
            )
        )
        try:
            await asyncio.wait_for(entered.wait(), 1.0)
            with self.assertRaises(memory.MemoryShutdownTimeoutError):
                await memory.shutdown_memory_commits(timeout_seconds=0.03)
            self.assertEqual(_sha256_file(self.snap_path), baseline_sha)
            pending_file = Path(memory_persist.pending_commits_path(str(self.snap_path)))
            self.assertTrue(pending_file.exists())
        finally:
            allow.set()
            await in_flight

        # Restart and recover pending tool_grade_event.
        memory.store = InMemoryStore()
        memory.start_memory_commits()
        memory_persist.load_snapshot(str(self.snap_path))
        recovered = await memory.recover_pending_memory_commits()
        self.assertEqual(recovered, 1)
        self.assertEqual(await memory.get_mastery(user_id, "A.pdf"), 0.6)
        self.assertIn("极限定义", await memory.get_weak_points(user_id, "A.pdf"))
        self.assertFalse(Path(memory_persist.pending_commits_path(str(self.snap_path))).exists())

        # 2. PostgreSQL mode shutdown: local snapshot no-op (False) stays valid,
        #    and timeout raises without creating any local pending sidecar file.
        with (
            patch.object(memory, "DATABASE_URL", "postgresql://stub"),
            patch.dict(os.environ, {"DATABASE_URL": "postgresql://stub"}),
        ):
            memory.start_memory_commits()
            result = await memory.shutdown_memory_commits(timeout_seconds=0.1)
            self.assertFalse(result)
            self.assertFalse(
                Path(memory_persist.pending_commits_path(str(self.snap_path))).exists()
            )

            memory.start_memory_commits()
            pg_entered = asyncio.Event()
            pg_allow = asyncio.Event()

            async def hold_pg_commit():
                async with memory.track_memory_commit(
                    pending_spec={
                        "kind": "tool_grade_event",
                        "commit_id": "tge_pg_timeout",
                        "user_id": "pg-user",
                        "document_id": "A.pdf",
                        "event_id": "tge_pg_timeout",
                    }
                ):
                    pg_entered.set()
                    await pg_allow.wait()

            pg_task = asyncio.create_task(hold_pg_commit())
            try:
                await asyncio.wait_for(pg_entered.wait(), 1.0)
                with self.assertRaises(memory.MemoryShutdownTimeoutError):
                    await memory.shutdown_memory_commits(timeout_seconds=0.02)
                self.assertFalse(
                    Path(memory_persist.pending_commits_path(str(self.snap_path))).exists()
                )
            finally:
                pg_allow.set()
                await pg_task


if __name__ == "__main__":
    unittest.main()
