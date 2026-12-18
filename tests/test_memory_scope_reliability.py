"""Regression tests for R2, R3, and R9 weak-point aggregation reliability.

Covers:
  - R9/R2: Single-responsibility weak-point aggregation (`services/memory_weak_points.py`),
    `get_scoped_weak_point_entries` preserving document_id/occurrences/last_seen,
    confirmed per-document alias merging, reversible raw preservation, and SRS effective
    schedule parity in `build_memory_overview`.
  - R2: Cross-document same-named weak-point isolation, 200-char shared-prefix and
    ultra-long weak-point exact action identity (`action_ref` / `point_id`), global ignore
    restoration preserving `document_id=None`, and explicit unavailable states on storage
    read failures without faking empty states.
  - R3: `expected_preference_revision` CAS guard on preference clear, stale-tab 409 without
    bumping any revision, missing HTTP `Idempotency-Key` / `expected_preference_revision`
    rejection before any mutation, internal caller compatibility, interrupted clear retry
    and disk snapshot failure recovery preserving newer preferences, legacy & new receipt
    compatibility, and preserving untouched `learning_goal` `expires_at` on partial updates.
"""

from __future__ import annotations

import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from langgraph.store.memory import InMemoryStore

import main
import services.concept_identity as ci
import services.learner_preferences as lp
import services.learning_strategy as strategy
import services.memory as memory
import services.memory_persist as memory_persist
import services.memory_weak_points as mwp
import services.session as session_svc
import services.srs as srs
from models.grader import GradingReport, QuestionGrade
from models.quiz import Question
from models.session import QuestionProvenanceEntry, QuestionProvenanceSidecar


def _report(session_id: str, *, wrong: bool = True, point: str = "链式法则") -> GradingReport:
    return GradingReport(
        session_id=session_id,
        total=1,
        correct=0 if wrong else 1,
        score=0.0 if wrong else 1.0,
        grades=[
            QuestionGrade(
                index=0,
                question=f"question-{session_id}",
                user_answer="0" if wrong else "1",
                correct_answer="1",
                is_correct=not wrong,
                knowledge_gap=point if wrong else None,
            )
        ],
    )


def _question(source: str = "chunk-1", text: str = "question") -> Question:
    return Question(
        question=text,
        answer="1",
        explanation="exp",
        options=["0", "1"],
        source=source,
        type="choice",
    )


class TestMemoryScopeAndControlsReliability(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.snap_path = str(Path(self.temp_dir.name) / "memory_snapshot.json")
        self.store_patch = patch.object(memory, "store", InMemoryStore())
        self.store_patch.start()
        self.addCleanup(self.store_patch.stop)
        self.db_patch = patch.object(memory, "DATABASE_URL", None)
        self.db_patch.start()
        self.addCleanup(self.db_patch.stop)
        self.snap_patch = patch.object(
            memory_persist, "snapshot_path", return_value=self.snap_path
        )
        self.snap_patch.start()
        self.addCleanup(self.snap_patch.stop)

    def _app_patches(self):
        return (
            patch.object(main, "_load_memory_snapshot", AsyncMock()),
            patch.object(main, "_save_memory_snapshot", AsyncMock()),
            patch.object(main, "_connect_mcp_live_servers", AsyncMock()),
            patch.object(main, "_cleanup_mcp_live_servers", AsyncMock()),
            patch("routers.user.ensure_document_available", AsyncMock()),
        )

    # ── R9 + R2: Weak-point aggregation, document ownership & SRS/alias parity ──

    async def test_scoped_entries_preserve_doc_occurrences_last_seen_and_alias_overview_matches_srs(
        self,
    ) -> None:
        uid = "r2-alias-user"
        doc_a = "algo.pdf"
        doc_b = "systems.pdf"
        await ci.register_confirmed_alias(
            uid, document_id=doc_a, canonical_name="动态规划", alias_text="DP"
        )

        with patch.object(memory, "_now_iso", return_value="2026-12-01T09:00:00"):
            await memory.commit_learning_memory(
                uid, _report("s1", wrong=True, point="DP"), doc_a, questions=[_question(text="q1")]
            )
        with patch.object(memory, "_now_iso", return_value="2026-12-02T10:00:00"):
            await memory.commit_learning_memory(
                uid, _report("s2", wrong=True, point="DP"), doc_a, questions=[_question(text="q2")]
            )
        with patch.object(memory, "_now_iso", return_value="2026-12-02T11:00:00"):
            await memory.commit_learning_memory(
                uid, _report("s3", wrong=True, point="DP"), doc_b, questions=[_question(text="q3")]
            )

        scoped_all = await memory.get_scoped_weak_point_entries(uid, document_id=None)
        self.assertIsNotNone(scoped_all)
        by_doc = {(e["document_id"], e["point"]): e for e in scoped_all}
        self.assertIn((doc_a, "动态规划"), by_doc)
        self.assertIn((doc_b, "DP"), by_doc)
        self.assertEqual(by_doc[(doc_a, "动态规划")]["occurrences"], 2)
        self.assertEqual(by_doc[(doc_a, "动态规划")]["last_seen"], "2026-12-02T10:00:00")
        self.assertEqual(by_doc[(doc_b, "DP")]["occurrences"], 1)
        self.assertEqual(by_doc[(doc_b, "DP")]["last_seen"], "2026-12-02T11:00:00")

        # Memory overview shows 动态规划 2 times with next_due matching SRS effective schedule
        overview_a = await lp.build_memory_overview(uid, document_id=doc_a)
        self.assertEqual(len(overview_a["weak_points"]), 1)
        row_a = overview_a["weak_points"][0]
        due_a = await srs.get_due_review_items(uid, doc_a, today=date(2026, 12, 10))
        self.assertEqual(len(due_a), 1)
        self.assertEqual(row_a["point"], "动态规划")
        self.assertEqual(row_a["document_id"], doc_a)
        self.assertEqual(row_a["error_count"], 2)
        self.assertEqual(row_a["last_seen"], "2026-12-02T10:00:00")
        self.assertEqual(row_a["next_due"], due_a[0]["due"])

        # Confirm mixed alias + canonical SM-2 replay parity in overview
        # Day 3: repractice DP (s1:0) passes while s2:0 remains unresolved -> SM-2 replays [wrong, wrong, pass]
        wq_prov = QuestionProvenanceSidecar.build(
            subject=uid,
            document_id=doc_a,
            origin="wrong_question",
            entries=[
                QuestionProvenanceEntry(
                    question_index=0, kind="wrong_question", source_error_id="s1:0"
                )
            ],
        )
        with patch.object(memory, "_now_iso", return_value="2026-12-03T09:00:00"):
            await memory.commit_learning_memory(
                uid,
                _report("s4-pass", wrong=False),
                doc_a,
                questions=[_question(source="wrong-question:s1:0", text="q1")],
                session_origin="wrong_question",
                question_provenance=wq_prov,
            )
        # Day 4: concept_target 动态规划 passes -> merged SM-2 pushes due to 2026-12-10 (interval=6)
        ct_prov = QuestionProvenanceSidecar.build(
            subject=uid,
            document_id=doc_a,
            origin="standard",
            entries=[
                QuestionProvenanceEntry(
                    question_index=0, kind="concept_target", target_point="动态规划"
                )
            ],
        )
        with patch.object(memory, "_now_iso", return_value="2026-12-04T09:00:00"):
            await memory.commit_learning_memory(
                uid,
                _report("s5-pass", wrong=False),
                doc_a,
                questions=[_question(text="q-ct")],
                session_origin="standard",
                question_provenance=ct_prov,
            )
        due_replayed = await srs.get_due_review_items(uid, doc_a, today=date(2026, 12, 15))
        overview_replayed = await lp.build_memory_overview(uid, document_id=doc_a)
        self.assertEqual(overview_replayed["weak_points"][0]["next_due"], due_replayed[0]["due"])
        self.assertEqual(overview_replayed["weak_points"][0]["next_due"], "2026-12-10")

        # Raw events remain untouched; removing alias restores independent points
        raw_errors = await memory.list_errors(uid, doc_a)
        self.assertEqual([e["knowledge_gap"] for e in raw_errors], ["DP"])
        await ci.remove_confirmed_alias(uid, document_id=doc_a, alias_text="DP")
        self.assertEqual(await memory.get_weak_points(uid, doc_a), ["DP"])

        # Compatibility check: memory._canonicalize_active_weak_points delegates cleanly
        canon = memory._canonicalize_active_weak_points(
            [{"point": "DP", "document_id": doc_b, "status": "active"}],
            None,
        )
        self.assertEqual(canon, [(doc_b, "DP")])
        self.assertEqual(
            mwp.canonicalize_active_weak_points(
                [{"point": "DP", "document_id": doc_b, "status": "active"}],
                None,
            ),
            canon,
        )

    async def test_cross_document_same_name_long_prefix_and_global_ignore_restore(self) -> None:
        uid = "default_user"
        doc_a = "math_a.pdf"
        doc_b = "math_b.pdf"
        shared_prefix = "复合函数高阶偏导数与隐函数求导链式法则推导中的关键边界条件验证" * 7  # > 200 chars
        self.assertGreater(len(shared_prefix), 200)
        long_a = f"{shared_prefix}_CASE_ALPHA"
        long_b = f"{shared_prefix}_CASE_BETA"
        ultra_long = "超" * 2100 + "_UNIQUE_TAIL"

        with patch.object(memory, "_now_iso", return_value="2026-12-01T09:00:00"):
            await memory.commit_learning_memory(
                uid, _report("a-same", wrong=True, point="链式法则"), doc_a, questions=[_question()]
            )
            await memory.commit_learning_memory(
                uid, _report("b-same", wrong=True, point="链式法则"), doc_b, questions=[_question()]
            )
            await memory.commit_learning_memory(
                uid, _report("a-long-1", wrong=True, point=long_a), doc_a, questions=[_question()]
            )
            await memory.commit_learning_memory(
                uid, _report("a-long-2", wrong=True, point=long_b), doc_a, questions=[_question()]
            )
            await memory.commit_learning_memory(
                uid, _report("a-ultra", wrong=True, point=ultra_long), doc_a, questions=[_question()]
            )

        # Global overview keeps A and B distinct with original document_id and unique action_ref/point_id
        global_ov = await lp.build_memory_overview(uid, document_id=None)
        same_name_rows = [r for r in global_ov["weak_points"] if r["point"] == "链式法则"]
        self.assertEqual({r["document_id"] for r in same_name_rows}, {doc_a, doc_b})
        row_a = next(r for r in same_name_rows if r["document_id"] == doc_a)
        row_b = next(r for r in same_name_rows if r["document_id"] == doc_b)
        self.assertNotEqual(row_a["point_id"], row_b["point_id"])
        self.assertEqual(row_a["action_ref"]["document_id"], doc_a)
        self.assertEqual(row_b["action_ref"]["document_id"], doc_b)

        # Long shared-prefix rows have bounded display text (<=200) but distinct exact action_ref & point_id
        ov_a = await lp.build_memory_overview(uid, document_id=doc_a)
        long_rows = [r for r in ov_a["weak_points"] if r["point"] == shared_prefix[:200]]
        self.assertEqual(len(long_rows), 2)
        for row in long_rows:
            self.assertLessEqual(len(row["point"]), 200)
            self.assertLessEqual(len(row["display_point"]), 200)
            self.assertTrue(row["point_truncated"])
        self.assertNotEqual(long_rows[0]["point_id"], long_rows[1]["point_id"])
        long_alpha_row = next(r for r in long_rows if r["action_ref"].get("point") == long_a)
        long_beta_row = next(r for r in long_rows if r["action_ref"].get("point") == long_b)

        ultra_row = next(r for r in ov_a["weak_points"] if r["point"] == ultra_long[:200])
        self.assertNotIn("point", ultra_row["action_ref"])
        self.assertTrue(ultra_row["action_ref"]["point_id"].startswith("wp_"))

        p1, p2, p3, p4, p5 = self._app_patches()
        with p1, p2, p3, p4, p5, TestClient(main.app, raise_server_exceptions=False) as client:
            # 1. Ignoring A's "链式法则" via action_ref does NOT affect B's quiz, due reviews, or next plan
            r_ig_a = client.put(
                f"/user/{uid}/memory/controls",
                json={"expected_revision": 0, "ignore_weak_points": [row_a["action_ref"]]},
                headers={"Idempotency-Key": "r2-ignore-a-same"},
            )
            self.assertEqual(r_ig_a.status_code, 200, r_ig_a.text)
            _, quiz_a = await session_svc.adaptive_generation_params(uid, doc_a, "medium")
            _, quiz_b = await session_svc.adaptive_generation_params(uid, doc_b, "medium")
            self.assertNotIn("链式法则", quiz_a)
            self.assertIn("链式法则", quiz_b)
            self.assertNotIn("链式法则", await srs.get_due_reviews(uid, doc_a, today=date(2026, 12, 5)))
            self.assertIn("链式法则", await srs.get_due_reviews(uid, doc_b, today=date(2026, 12, 5)))
            plan_a = await strategy.build_next_step_plan(uid, document_id=doc_a)
            plan_b = await strategy.build_next_step_plan(uid, document_id=doc_b)
            self.assertNotIn("链式法则", [i["target"] for i in plan_a["items"]])
            self.assertIn("链式法则", [i["target"] for i in plan_b["items"]])

            # 2. Ignoring ONLY long_alpha leaves long_beta active; ignoring ultra_long by point_id works
            r_ig_long = client.put(
                f"/user/{uid}/memory/controls",
                json={
                    "expected_revision": 1,
                    "ignore_weak_points": [long_alpha_row["action_ref"], ultra_row["action_ref"]],
                },
                headers={"Idempotency-Key": "r2-ignore-long-a"},
            )
            self.assertEqual(r_ig_long.status_code, 200, r_ig_long.text)
            _, quiz_a2 = await session_svc.adaptive_generation_params(uid, doc_a, "medium")
            self.assertNotIn(long_a, quiz_a2)
            self.assertNotIn(ultra_long, quiz_a2)
            self.assertIn(long_b, quiz_a2)

            # Truncated display text paired with real point_id is rejected (400)
            r_bad = client.put(
                f"/user/{uid}/memory/controls",
                json={
                    "expected_revision": 2,
                    "ignore_weak_points": [
                        {
                            "document_id": doc_a,
                            "point": long_beta_row["point"],
                            "point_id": long_beta_row["point_id"],
                        }
                    ],
                },
                headers={"Idempotency-Key": "r2-bad-truncated-id"},
            )
            self.assertEqual(r_bad.status_code, 400)

            # 3. Restore doc_a's doc-scoped ignore, then globally ignore "链式法则"
            r_glob = client.put(
                f"/user/{uid}/memory/controls",
                json={
                    "expected_revision": 2,
                    "restore_weak_points": [row_a["action_ref"]],
                    "ignore_weak_points": [{"document_id": None, "point": "链式法则"}],
                },
                headers={"Idempotency-Key": "r2-global-ignore"},
            )
            self.assertEqual(r_glob.status_code, 200, r_glob.text)

            # Document-scoped overview on doc_a shows source doc_a AND global ignore action_ref with document_id=None
            ov_a_after_glob = client.get(
                f"/user/{uid}/memory", params={"document_id": doc_a}
            ).json()
            chain_row = next(r for r in ov_a_after_glob["weak_points"] if r["point"] == "链式法则")
            self.assertEqual(chain_row["document_id"], doc_a)
            self.assertEqual(chain_row["source_document_id"], doc_a)
            self.assertEqual(chain_row["status"], "ignored")
            self.assertEqual(chain_row["ignore_scope"], "global")
            self.assertIsNone(chain_row["ignore_document_id"])
            self.assertIsNone(chain_row["action_ref"]["document_id"])

            # Restoring using chain_row["action_ref"] sends document_id=None and restores BOTH A and B
            r_restore_glob = client.put(
                f"/user/{uid}/memory/controls",
                json={"expected_revision": 3, "restore_weak_points": [chain_row["action_ref"]]},
                headers={"Idempotency-Key": "r2-restore-global"},
            )
            self.assertEqual(r_restore_glob.status_code, 200, r_restore_glob.text)
            self.assertIn("链式法则", (await session_svc.adaptive_generation_params(uid, doc_a, "medium"))[1])
            self.assertIn("链式法则", (await session_svc.adaptive_generation_params(uid, doc_b, "medium"))[1])

            # Restoring ultra_long by point_id-only action_ref works too
            ov_a_ultra = client.get(f"/user/{uid}/memory", params={"document_id": doc_a}).json()
            ultra_ignored_row = next(
                r for r in ov_a_ultra["weak_points"] if r["point"] == ultra_long[:200]
            )
            self.assertEqual(ultra_ignored_row["status"], "ignored")
            r_restore_ultra = client.put(
                f"/user/{uid}/memory/controls",
                json={"expected_revision": 4, "restore_weak_points": [ultra_ignored_row["action_ref"]]},
                headers={"Idempotency-Key": "r2-restore-ultra"},
            )
            self.assertEqual(r_restore_ultra.status_code, 200, r_restore_ultra.text)
            self.assertIn(ultra_long, (await session_svc.adaptive_generation_params(uid, doc_a, "medium"))[1])

    async def test_storage_read_faults_expose_explicit_unavailable_status_and_recover(self) -> None:
        uid = "default_user"
        doc = "doc1.pdf"
        with patch.object(memory, "_now_iso", return_value="2026-12-01T09:00:00"):
            await memory.commit_learning_memory(
                uid, _report("f1", wrong=True, point="特征值"), doc, questions=[_question()]
            )
        await lp.update_declared_preferences(
            uid,
            scope="global",
            document_id=None,
            expected_revision=0,
            set_preferences={"language": "en"},
            idempotency_key="fault-pref-seed",
        )

        # 1. declared_preferences failure -> explicit preferences_unavailable, not fake empty
        with patch.object(
            lp, "get_declared_preferences_state", AsyncMock(side_effect=RuntimeError("pref down"))
        ):
            pref_view = await lp.resolve_effective_preferences(uid, document_id=doc)
            self.assertTrue(pref_view["preferences_unavailable"])
            self.assertTrue(pref_view["degraded"])
            self.assertIn("declared_preferences", pref_view["unavailable_sources"])
            ov_pref_fail = await lp.build_memory_overview(uid, document_id=doc)
            self.assertTrue(ov_pref_fail["preferences_unavailable"])
            self.assertEqual(ov_pref_fail["source_status"]["preferences"], "unavailable")
            self.assertTrue(ov_pref_fail["degraded"])

        # 2. weak_points, errors, sessions, review_schedule failures -> explicit unavailable & None counts
        with patch.object(
            memory, "get_scoped_weak_point_entries", AsyncMock(side_effect=RuntimeError("wp down"))
        ):
            ov_wp = await lp.build_memory_overview(uid, document_id=doc)
            self.assertEqual(ov_wp["source_status"]["weak_points"], "unavailable")
            self.assertIsNone(ov_wp["sources_summary"]["active_weak_count"])
            self.assertTrue(ov_wp["degraded"])

        with patch.object(memory, "list_errors", AsyncMock(side_effect=RuntimeError("err down"))):
            ov_err = await lp.build_memory_overview(uid, document_id=doc)
            self.assertEqual(ov_err["source_status"]["errors"], "unavailable")
            self.assertIsNone(ov_err["sources_summary"]["unresolved_error_count"])

        with patch.object(
            memory, "get_user_session_count", AsyncMock(side_effect=RuntimeError("sess down"))
        ):
            ov_sess = await lp.build_memory_overview(uid, document_id=doc)
            self.assertEqual(ov_sess["source_status"]["sessions"], "unavailable")
            self.assertIsNone(ov_sess["sources_summary"]["session_count"])

        orig_read_bank = memory.read_bank_state

        async def fail_review_bank(u: str, bank: str):
            if bank == srs._REVIEW_BANK:
                raise RuntimeError("review down")
            return await orig_read_bank(u, bank)

        with patch.object(memory, "read_bank_state", side_effect=fail_review_bank):
            ov_rev = await lp.build_memory_overview(uid, document_id=doc)
            self.assertEqual(ov_rev["source_status"]["review_schedule"], "unavailable")
            self.assertTrue(ov_rev["degraded"])

        # 3. memory_controls failure -> overview fails closed AND HTTP /reviews/due returns 503
        p1, p2, p3, p4, p5 = self._app_patches()
        with p1, p2, p3, p4, p5, TestClient(main.app, raise_server_exceptions=False) as client:
            with patch.object(
                lp, "get_memory_controls", AsyncMock(side_effect=RuntimeError("ctrl down"))
            ):
                ov_ctrl = client.get(f"/user/{uid}/memory", params={"document_id": doc}).json()
                self.assertTrue(ov_ctrl["controls_unavailable"])
                self.assertEqual(ov_ctrl["source_status"]["controls"], "unavailable")
                self.assertEqual(ov_ctrl["weak_points"], [])
                self.assertIsNone(ov_ctrl["sources_summary"]["active_weak_count"])

                due_resp = client.get(f"/user/{uid}/reviews/due", params={"document_id": doc})
                self.assertEqual(due_resp.status_code, 503)

            # Recovery: once faults clear, full real data loads with degraded=False
            recovered = client.get(f"/user/{uid}/memory", params={"document_id": doc}).json()
            self.assertFalse(recovered["degraded"])
            self.assertFalse(recovered["controls_unavailable"])
            self.assertFalse(recovered["preferences_unavailable"])
            self.assertEqual(recovered["sources_summary"]["session_count"], 1)
            self.assertEqual(recovered["sources_summary"]["active_weak_count"], 1)
            self.assertEqual(recovered["weak_points"][0]["point"], "特征值")

    # ── R3: Stale-tab clear 409, idempotency key guards, retries, receipts & expires_at ──

    async def test_stale_tab_clear_returns_409_without_advancing_revisions_and_missing_guards_rejected(
        self,
    ) -> None:
        uid = "default_user"
        p1, p2, p3, p4, p5 = self._app_patches()
        with p1, p2, p3, p4, p5, TestClient(main.app, raise_server_exceptions=False) as client:
            # Tab A sees pref rev=1, ctrl rev=0
            r_p1 = client.put(
                f"/user/{uid}/memory/preferences",
                json={
                    "scope": "global",
                    "expected_revision": 0,
                    "set_preferences": {"language": "en"},
                },
                headers={"Idempotency-Key": "r3-pref-rev1"},
            )
            self.assertEqual(r_p1.status_code, 200)
            self.assertEqual(r_p1.json()["revision"], 1)

            # Tab B updates pref to rev=2 (ctrl rev still 0)
            r_p2 = client.put(
                f"/user/{uid}/memory/preferences",
                json={
                    "scope": "global",
                    "expected_revision": 1,
                    "set_preferences": {"difficulty": "hard"},
                },
                headers={"Idempotency-Key": "r3-pref-rev2"},
            )
            self.assertEqual(r_p2.status_code, 200)
            self.assertEqual(r_p2.json()["revision"], 2)

            # Missing Idempotency-Key on HTTP clear -> 400 BEFORE any modification (even with pause_document_id!)
            r_no_key = client.put(
                f"/user/{uid}/memory/controls",
                json={
                    "expected_revision": 0,
                    "expected_preference_revision": 2,
                    "pause_document_id": "doc1.pdf",
                    "clear_explicit_preferences_scope": "global",
                },
            )
            self.assertEqual(r_no_key.status_code, 400)
            self.assertEqual((await lp.get_memory_controls(uid))["revision"], 0)
            self.assertEqual((await lp.get_memory_controls(uid))["paused_documents"], {})
            self.assertEqual((await lp.resolve_effective_preferences(uid))["revision"], 2)

            # Missing expected_preference_revision on HTTP clear -> 400 BEFORE any modification
            r_no_pref_rev = client.put(
                f"/user/{uid}/memory/controls",
                json={
                    "expected_revision": 0,
                    "clear_explicit_preferences_scope": "global",
                },
                headers={"Idempotency-Key": "r3-missing-pref-rev"},
            )
            self.assertEqual(r_no_pref_rev.status_code, 400)
            self.assertEqual((await lp.get_memory_controls(uid))["revision"], 0)
            self.assertEqual((await lp.resolve_effective_preferences(uid))["revision"], 2)

            # Stale Tab A attempts clear with expected_revision=0, expected_preference_revision=1 -> 409!
            r_stale_clear = client.put(
                f"/user/{uid}/memory/controls",
                json={
                    "expected_revision": 0,
                    "expected_preference_revision": 1,
                    "clear_explicit_preferences_scope": "global",
                },
                headers={"Idempotency-Key": "r3-stale-tab-clear"},
            )
            self.assertEqual(r_stale_clear.status_code, 409, r_stale_clear.text)
            self.assertEqual(r_stale_clear.json()["code"], "revision_conflict")

            # Neither revision advanced and Tab B's preference survived!
            self.assertEqual((await lp.get_memory_controls(uid))["revision"], 0)
            resolved = await lp.resolve_effective_preferences(uid)
            self.assertEqual(resolved["revision"], 2)
            self.assertEqual(resolved["explicit_global"]["language"]["value"], "en")
            self.assertEqual(resolved["explicit_global"]["difficulty"]["value"], "hard")

            # Same-tab clear with matching revisions (ctrl=0, pref=2) succeeds
            r_ok_clear = client.put(
                f"/user/{uid}/memory/controls",
                json={
                    "expected_revision": 0,
                    "expected_preference_revision": 2,
                    "clear_explicit_preferences_scope": "global",
                },
                headers={"Idempotency-Key": "r3-fresh-clear"},
            )
            self.assertEqual(r_ok_clear.status_code, 200, r_ok_clear.text)
            self.assertEqual(r_ok_clear.json()["revision"], 1)
            self.assertEqual((await lp.resolve_effective_preferences(uid))["explicit_global"], {})

    async def test_interrupted_clear_disk_recovery_and_legacy_new_receipts_protect_newer_prefs(
        self,
    ) -> None:
        uid = "default_user"
        # 1. Disk snapshot failure on first clear, newer pref written before retry -> same key completes
        #    with original target_declared_revision=1, revision only +1, new pref survives!
        await lp.update_declared_preferences(
            uid,
            scope="global",
            document_id=None,
            expected_revision=0,
            set_preferences={"language": "en", "difficulty": "easy"},
            idempotency_key="r3-disk-p1",
        )
        orig_mutate = memory.mutate_bank_state

        async def fail_clear_declared(user: str, bank: str, fn):
            if bank == lp.DECLARED_PREFERENCES_BANK:
                raise RuntimeError("disk crash mid-clear")
            return await orig_mutate(user, bank, fn)

        p1, p2, p3, p4, p5 = self._app_patches()
        with p1, p2, p3, p4, p5, TestClient(main.app, raise_server_exceptions=False) as client:
            clear_body = {
                "expected_revision": 0,
                "expected_preference_revision": 1,
                "clear_explicit_preferences_scope": "global",
            }
            clear_headers = {"Idempotency-Key": "r3-mid-clear-key"}

            with patch.object(memory, "mutate_bank_state", fail_clear_declared):
                r_fail = client.put(
                    f"/user/{uid}/memory/controls", json=clear_body, headers=clear_headers
                )
            self.assertEqual(r_fail.status_code, 500)

            # Another tab writes a newer preference (rev 2) before clear retries!
            r_new = client.put(
                f"/user/{uid}/memory/preferences",
                json={
                    "scope": "global",
                    "expected_revision": 1,
                    "set_preferences": {"language": "bilingual"},
                },
                headers={"Idempotency-Key": "r3-newer-pref-before-retry"},
            )
            self.assertEqual(r_new.status_code, 200)
            self.assertEqual(r_new.json()["revision"], 2)

            # Disk snapshot also fails once during retry, then recovers
            with patch.object(memory, "persist_memory_snapshot", AsyncMock(return_value=False)):
                r_snap_fail = client.put(
                    f"/user/{uid}/memory/controls", json=clear_body, headers=clear_headers
                )
            self.assertEqual(r_snap_fail.status_code, 500)

            # Now disk recovers -> retry with exact same key & original revisions succeeds!
            r_recovered = client.put(
                f"/user/{uid}/memory/controls", json=clear_body, headers=clear_headers
            )
            self.assertEqual(r_recovered.status_code, 200, r_recovered.text)
            self.assertEqual(r_recovered.json()["revision"], 1)

            # Control revision bumped ONLY ONCE (0 -> 1); rev 1 "difficulty" cleared; rev 2 "language" survived!
            ctrl_state = await lp.get_memory_controls(uid)
            self.assertEqual(ctrl_state["revision"], 1)
            self.assertEqual(ctrl_state["_receipts"]["r3-mid-clear-key"]["status"], "complete")
            resolved = await lp.resolve_effective_preferences(uid)
            self.assertEqual(resolved["explicit_global"]["language"]["value"], "bilingual")
            self.assertNotIn("difficulty", resolved["explicit_global"])

            # Reusing same key with a different expected_preference_revision -> 409 idempotency_conflict
            r_diff_pref_rev = client.put(
                f"/user/{uid}/memory/controls",
                json={**clear_body, "expected_preference_revision": 2},
                headers=clear_headers,
            )
            self.assertEqual(r_diff_pref_rev.status_code, 409)
            self.assertEqual(r_diff_pref_rev.json()["code"], "idempotency_conflict")

            # Restart from snapshot confirms durability
            memory.store = InMemoryStore()
            self.assertGreater(memory_persist.load_snapshot(self.snap_path), 0)
            after_restart = await lp.resolve_effective_preferences(uid)
            self.assertEqual(after_restart["explicit_global"]["language"]["value"], "bilingual")
            self.assertNotIn("difficulty", after_restart["explicit_global"])

        # 2. Legacy pre-R3 receipts (pending & complete, without expected_preference_revision field)
        u_leg = "legacy-receipt-user"
        await lp.update_declared_preferences(
            u_leg,
            scope="global",
            document_id=None,
            expected_revision=0,
            set_preferences={"language": "en", "difficulty": "easy"},
        )
        await lp.update_declared_preferences(
            u_leg,
            scope="global",
            document_id=None,
            expected_revision=1,
            set_preferences={"language": "zh"},
        )
        legacy_digest = lp._payload_digest(
            {
                "op": "update_memory_controls",
                "pause_document_id": None,
                "resume_document_id": None,
                "ignore_weak_points": [],
                "restore_weak_points": [],
                "clear_explicit_preferences_scope": "global",
                "clear_document_id": None,
            }
        )
        await memory.write_bank_state(
            u_leg,
            lp.MEMORY_CONTROLS_BANK,
            {
                "revision": 2,
                "paused_documents": {},
                "ignored_weak_points": {},
                "updated_at": "2026-12-18T00:00:00+00:00",
                "_receipts": {
                    "legacy-complete-key": {
                        "status": "complete",
                        "digest": legacy_digest,
                        "target_revision": 1,
                        "response": {
                            "revision": 1,
                            "control_revision": 1,
                            "paused_documents": [],
                            "ignored_weak_points": [],
                            "learning_data_retained": True,
                            "updated_at": "2026-12-18T00:00:00+00:00",
                        },
                        "clear_task": {
                            "scope": "global",
                            "document_id": None,
                            "target_declared_revision": 1,
                            "completed": True,
                            "clear_token": "legacy-complete-key",
                        },
                        "updated_at": "2026-12-18T00:00:00+00:00",
                    },
                    "legacy-pending-key": {
                        "status": "pending",
                        "digest": legacy_digest,
                        "target_revision": 2,
                        "response": {
                            "revision": 2,
                            "control_revision": 2,
                            "paused_documents": [],
                            "ignored_weak_points": [],
                            "learning_data_retained": True,
                            "updated_at": "2026-12-18T00:01:00+00:00",
                        },
                        "clear_task": {
                            "scope": "global",
                            "document_id": None,
                            "target_declared_revision": 1,
                            "completed": False,
                            "clear_token": "legacy-pending-key",
                        },
                        "updated_at": "2026-12-18T00:01:00+00:00",
                    },
                },
            },
        )
        # Replaying legacy complete receipt works (both internal without pref_rev and with matching pref_rev=1)
        rep_done = await lp.update_memory_controls(
            u_leg,
            expected_revision=0,
            clear_explicit_preferences_scope="global",
            idempotency_key="legacy-complete-key",
        )
        self.assertEqual(rep_done["revision"], 1)
        # Retrying legacy pending receipt completes using original target_declared_revision=1 (preserves rev 2 language="zh")
        rep_pend = await lp.update_memory_controls(
            u_leg,
            expected_revision=1,
            expected_preference_revision=1,
            clear_explicit_preferences_scope="global",
            idempotency_key="legacy-pending-key",
        )
        self.assertEqual(rep_pend["revision"], 2)
        leg_resolved = await lp.resolve_effective_preferences(u_leg)
        self.assertEqual(leg_resolved["explicit_global"]["language"]["value"], "zh")
        self.assertNotIn("difficulty", leg_resolved["explicit_global"])

        # 3. Direct internal caller without expected_preference_revision remains compatible
        u_compat = "internal-compat-user"
        await lp.update_declared_preferences(
            u_compat,
            scope="global",
            document_id=None,
            expected_revision=0,
            set_preferences={"language": "en"},
        )
        compat_res = await lp.update_memory_controls(
            u_compat,
            expected_revision=0,
            clear_explicit_preferences_scope="global",
            idempotency_key="compat-clear-key",
        )
        self.assertEqual(compat_res["revision"], 1)
        self.assertEqual((await lp.resolve_effective_preferences(u_compat))["explicit_global"], {})

        # Direct internal caller WITHOUT idempotency_key on clear is rejected
        with self.assertRaises(lp.LearnerMemoryValidationError):
            await lp.update_memory_controls(
                u_compat,
                expected_revision=1,
                clear_explicit_preferences_scope="global",
            )

    async def test_updating_only_difficulty_preserves_learning_goal_expires_at(self) -> None:
        uid = "r3-goal-expiry-user"
        goal_expiry = "2099-12-31T23:59:59+00:00"
        r1 = await lp.update_declared_preferences(
            uid,
            scope="global",
            document_id=None,
            expected_revision=0,
            set_preferences={"learning_goal": "冲刺算法期末考试"},
            expires_at=goal_expiry,
            idempotency_key="goal-exp-1",
        )
        self.assertEqual(r1["revision"], 1)
        self.assertEqual(r1["effective"]["learning_goal"]["expires_at"], goal_expiry)

        # Updating ONLY difficulty must not touch learning_goal's expires_at or revision
        r2 = await lp.update_declared_preferences(
            uid,
            scope="global",
            document_id=None,
            expected_revision=1,
            set_preferences={"difficulty": "hard"},
            expires_at=None,
            idempotency_key="goal-exp-2",
        )
        self.assertEqual(r2["revision"], 2)
        resolved = await lp.resolve_effective_preferences(uid)
        self.assertEqual(resolved["explicit_global"]["difficulty"]["value"], "hard")
        self.assertEqual(resolved["explicit_global"]["learning_goal"]["value"], "冲刺算法期末考试")
        self.assertEqual(resolved["explicit_global"]["learning_goal"]["expires_at"], goal_expiry)
        self.assertEqual(resolved["explicit_global"]["learning_goal"]["revision"], 1)


if __name__ == "__main__":
    unittest.main()
