"""Regression tests for R2 remediation (Issues 4 and 3):
- Issue 4: Legacy migration before summary/context reads, independent migration marker,
  pre-existing empty summary recovery, and half-migration idempotent recovery.
- Issue 3: Recoverable summary invalidation before source write, replay repair,
  cold-cache concurrent rebuild vs append protection, PG advisory-lock CAS,
  and hot-path zero full-history scan preservation.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langgraph.store.memory import InMemoryStore

import services.memory as memory
import services.memory_context as mc
import services.memory_persist as memory_persist
import services.memory_summaries as ms
from models.grader import GradingReport, QuestionGrade
from models.quiz import Question


def _report(session_id: str, *, wrong: bool = False, point: str = "链式法则") -> GradingReport:
    return GradingReport(
        session_id=session_id,
        total=1,
        correct=0 if wrong else 1,
        score=0.0 if wrong else 1.0,
        summary="ok",
        grades=[
            QuestionGrade(
                index=0,
                question="differentiate",
                user_answer="0" if wrong else "1",
                correct_answer="1",
                is_correct=not wrong,
                score=0.0 if wrong else 1.0,
                explanation="ok",
                knowledge_gap=point if wrong else None,
            )
        ],
    )


def _question(qtype: str = "choice") -> Question:
    return Question(
        question="differentiate",
        answer="1",
        explanation="chain rule",
        options=["0", "1"] if qtype == "choice" else None,
        source="chunk-1",
        type=qtype,
    )


class _CountingStoreProxy:
    """Minimal store proxy to verify zero full-history scans on hot reads."""

    def __init__(self, inner: InMemoryStore) -> None:
        self._inner = inner
        self.reset_counters()

    def reset_counters(self) -> None:
        self.full_history_scans = 0
        self.scanned_rows = 0

    def get(self, namespace, key, *args, **kwargs):
        return self._inner.get(namespace, key, *args, **kwargs)

    def put(self, namespace, key, value, *args, **kwargs):
        return self._inner.put(namespace, key, value, *args, **kwargs)

    def delete(self, namespace, key, *args, **kwargs):
        return self._inner.delete(namespace, key, *args, **kwargs)

    def search(self, namespace, *args, **kwargs):
        bank = namespace[2] if len(namespace) >= 3 else str(namespace)
        if bank in {"session_sources", "session_briefs"}:
            self.full_history_scans += 1
        rows = self._inner.search(namespace, *args, **kwargs)
        self.scanned_rows += len(rows)
        return rows

    def list_namespaces(self, *args, **kwargs):
        return self._inner.list_namespaces(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


class TestRemediationR2(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.snap_path = str(Path(self.temp_dir.name) / "memory_snapshot.json")
        self.inner = InMemoryStore()
        self.proxy = _CountingStoreProxy(self.inner)
        self.orig_store = memory.store
        memory.store = self.proxy
        self.addCleanup(setattr, memory, "store", self.orig_store)
        self.snap_patch = patch.object(
            memory_persist, "snapshot_path", return_value=self.snap_path
        )
        self.snap_patch.start()
        self.addCleanup(self.snap_patch.stop)

    def _seed_legacy_user(self, user_id: str) -> None:
        self.inner.put(
            ("users", user_id, "profile"),
            "profile",
            {"topic_mastery": {"A": 0.7}, "weak_points": ["legacy-point"]},
        )
        self.inner.put(
            ("users", user_id, "sessions"),
            "legacy1",
            {
                "session_id": "legacy1",
                "correct_rate": 0.7,
                "document_id": "A",
                "date": "2026-12-17",
                "timestamp": "2026-12-17T10:00:00",
            },
        )

    async def test_legacy_migration_order_independence(self):
        """Issue 4: profile-first and returning-context-first yield identical results."""
        for uid in ("profile_first", "return_first"):
            self._seed_legacy_user(uid)

        prof_a = await memory.get_user_profile("profile_first")
        ret_a = await mc.build_returning_context("profile_first", "A")

        ret_b = await mc.build_returning_context("return_first", "A")
        prof_b = await memory.get_user_profile("return_first")

        self.assertIsNotNone(prof_a)
        self.assertIsNotNone(prof_b)
        self.assertEqual(prof_a["total_sessions"], 1)
        self.assertEqual(prof_b["total_sessions"], 1)
        self.assertEqual(prof_a["average_correct_rate"], 0.7)
        self.assertEqual(prof_b["average_correct_rate"], 0.7)
        self.assertEqual(prof_a["topic_mastery"], {"A": 0.7})
        self.assertEqual(prof_b["topic_mastery"], {"A": 0.7})
        self.assertEqual(prof_a["weak_points"], ["legacy-point"])
        self.assertEqual(prof_b["weak_points"], ["legacy-point"])

        self.assertTrue(ret_a["is_returning"])
        self.assertTrue(ret_b["is_returning"])
        self.assertEqual(ret_a["session_count"], 1)
        self.assertEqual(ret_b["session_count"], 1)
        self.assertEqual(ret_a["document_session_count"], 1)
        self.assertEqual(ret_b["document_session_count"], 1)
        self.assertEqual(ret_a["mastery"], 0.7)
        self.assertEqual(ret_b["mastery"], 0.7)
        self.assertEqual(ret_a["top_weak_points"], ["legacy-point"])
        self.assertEqual(ret_b["top_weak_points"], ["legacy-point"])

    async def test_legacy_migration_recovers_preexisting_empty_summary_and_half_migration(self):
        """Issue 4: pre-existing empty summaries and crashed half-migrations recover completely."""
        # Case A: pre-existing empty summaries created before migration
        uid_empty = "legacy_empty_cache"
        self._seed_legacy_user(uid_empty)
        self.inner.put(
            memory._bank_ns(uid_empty, ms.GLOBAL_SUMMARY_BANK),
            "current",
            {
                "rule_version": ms.SUMMARY_RULE_VERSION,
                "version": 1,
                "dirty": False,
                "total_sessions": 0,
                "scored_count": 0,
                "weighted_score_sum": 0.0,
                "average_correct_rate": None,
                "legacy_archive_gap_unknown": False,
                "watermark_key": ["", "", ""],
                "recent_window": [],
                "recent_session_ids": [],
            },
        )
        self.inner.put(
            memory._bank_ns(uid_empty, ms.DOC_SUMMARY_BANK),
            "A",
            {
                "document_id": "A",
                "rule_version": ms.SUMMARY_RULE_VERSION,
                "version": 1,
                "dirty": False,
                "session_count": 0,
                "scored_count": 0,
                "weighted_score_sum": 0.0,
                "average_correct_rate": None,
                "type_perf": {},
                "watermark_key": ["", "", ""],
                "recent_window": [],
                "recent_session_ids": [],
            },
        )

        ret = await mc.build_returning_context(uid_empty, "A")
        prof = await memory.get_user_profile(uid_empty)
        self.assertTrue(ret["is_returning"])
        self.assertEqual(ret["session_count"], 1)
        self.assertEqual(ret["document_session_count"], 1)
        self.assertEqual(ret["mastery"], 0.7)
        self.assertEqual(prof["total_sessions"], 1)
        self.assertEqual(prof["average_correct_rate"], 0.7)
        self.assertEqual(prof["weak_points"], ["legacy-point"])

        # Case B: half-migrated user (mastery + 1 of 2 sessions migrated, no completion marker)
        uid_half = "legacy_half"
        self._seed_legacy_user(uid_half)
        self.inner.put(
            ("users", uid_half, "sessions"),
            "legacy2",
            {
                "session_id": "legacy2",
                "correct_rate": 0.9,
                "document_id": "A",
                "date": "2026-12-18",
                "timestamp": "2026-12-18T10:00:00",
            },
        )
        # Simulate crash after writing mastery and legacy1 only
        self.inner.put(
            memory._bank_ns(uid_half, "mastery"),
            "current",
            {"A": 0.7, "last_updated": "2026-12-17T10:00:00"},
        )
        self.inner.put(
            memory._bank_ns(uid_half, "session_briefs"),
            "legacy1",
            {
                "session_id": "legacy1",
                "correct_rate": 0.7,
                "document_id": "A",
                "date": "2026-12-17",
                "timestamp": "2026-12-17T10:00:00",
            },
        )

        prof_half = await memory.get_user_profile(uid_half)
        self.assertEqual(prof_half["total_sessions"], 2)
        self.assertEqual(prof_half["average_correct_rate"], 0.8)
        self.assertEqual(prof_half["topic_mastery"], {"A": 0.7})
        self.assertEqual(prof_half["weak_points"], ["legacy-point"])
        self.assertEqual(await memory.get_user_session_count(uid_half, "A"), 2)

    async def test_warm_cache_partial_failure_recovers_on_read_and_replay(self):
        """Issue 3: incremental failure after warmup never causes permanent divergence."""
        doc = "A.pdf"

        # Subcase A: fault on global update, then immediate read (no replay)
        u_read = "sum_fault_read"
        await memory.commit_learning_memory(u_read, _report("1"), doc, questions=[_question()])
        self.assertEqual(await memory.get_user_session_count(u_read), 1)
        self.assertEqual(await memory.get_user_session_count(u_read, doc), 1)

        with patch.object(ms, "_apply_brief_to_global_sync", side_effect=RuntimeError("once")):
            await memory.commit_learning_memory(
                u_read, _report("2", wrong=True), doc, questions=[_question()]
            )

        self.assertEqual(len(await memory.get_session_briefs(u_read, doc)), 2)
        self.assertEqual(await memory.get_user_session_count(u_read), 2)
        self.assertEqual(await memory.get_user_session_count(u_read, doc), 2)
        prof_read = await memory.get_user_profile(u_read)
        self.assertEqual(prof_read["total_sessions"], 2)
        self.assertEqual(prof_read["average_correct_rate"], 0.5)

        # Subcase B: fault on global update, then replay same session (Probe 1 shape)
        u_replay = "sum_fault_replay"
        await memory.commit_learning_memory(u_replay, _report("1"), doc, questions=[_question()])
        self.assertEqual(await memory.get_user_session_count(u_replay), 1)
        self.assertEqual(await memory.get_user_session_count(u_replay, doc), 1)

        with patch.object(ms, "_apply_brief_to_global_sync", side_effect=RuntimeError("once")):
            await memory.commit_learning_memory(
                u_replay, _report("2", wrong=True), doc, questions=[_question()]
            )
        # Replay must ensure summaries are reconciled
        await memory.commit_learning_memory(
            u_replay, _report("2", wrong=True), doc, questions=[_question()]
        )

        self.proxy.reset_counters()
        self.assertEqual(await memory.get_user_session_count(u_replay), 2)
        self.assertEqual(await memory.get_user_session_count(u_replay, doc), 2)
        prof_replay = await memory.get_user_profile(u_replay)
        self.assertEqual(prof_replay["total_sessions"], 2)
        self.assertEqual(prof_replay["average_correct_rate"], 0.5)
        self.assertEqual(self.proxy.full_history_scans, 0)

        # Subcase C: fault on doc update -> doc summary & type_perf EMA match raw history
        u_doc = "sum_fault_doc"
        await memory.commit_learning_memory(u_doc, _report("1"), doc, questions=[_question("choice")])
        self.assertEqual(await memory.get_user_session_count(u_doc, doc), 1)

        with patch.object(ms, "_apply_brief_to_doc_sync", side_effect=RuntimeError("doc once")):
            await memory.commit_learning_memory(
                u_doc, _report("2", wrong=True), doc, questions=[_question("choice")]
            )

        doc_sum = await ms.get_or_rebuild_doc_summary(u_doc, doc)
        self.assertEqual(doc_sum["session_count"], 2)
        self.assertEqual(doc_sum["average_correct_rate"], 0.5)
        # EMA: 1.0 * 0.6 + 0.0 * 0.4 = 0.6
        self.assertEqual(doc_sum["type_perf"]["choice"], {"n": 2, "avg": 0.6})
        self.assertEqual(len(doc_sum["recent_window"]), 2)

    async def test_cold_cache_concurrent_rebuild_does_not_overwrite_newer_append(self):
        """Issue 3: cold-cache rebuild colliding with concurrent append retries instead of committing stale data."""
        uid = "cold_race"
        doc = "doc1"
        self.inner.put(
            memory._bank_ns(uid, "session_sources"),
            "s1",
            {
                "session_id": "s1",
                "document_id": doc,
                "date": "2026-12-17",
                "timestamp": "2026-12-17T10:00:00",
                "correct_rate": 1.0,
                "question_type": "choice",
                "knowledge_gaps": [],
            },
        )

        # Global cold-cache race: inject concurrent append of s2 during first rebuild
        orig_compute_global = ms._compute_global_summary_from_items
        injected_global = {"done": False}

        def compute_global_with_race(items, **kwargs):
            result = orig_compute_global(items, **kwargs)
            if not injected_global["done"]:
                injected_global["done"] = True
                memory._append_session_brief_sync(
                    uid,
                    {
                        "session_id": "s2",
                        "document_id": doc,
                        "date": "2026-12-18",
                        "timestamp": "2026-12-18T10:00:00",
                        "correct_rate": 0.0,
                        "question_type": "choice",
                        "knowledge_gaps": ["并发盲点"],
                    },
                )
            return result

        with patch.object(ms, "_compute_global_summary_from_items", side_effect=compute_global_with_race):
            g_sum = await ms.get_or_rebuild_global_summary(uid)

        self.assertEqual(g_sum["total_sessions"], 2)
        self.assertEqual(g_sum["average_correct_rate"], 0.5)
        stored_g = self.inner.get(memory._bank_ns(uid, ms.GLOBAL_SUMMARY_BANK), "current").value
        self.assertEqual(stored_g["total_sessions"], 2)
        self.assertEqual(stored_g["average_correct_rate"], 0.5)

        # Document cold-cache race: inject concurrent append of s3 during first doc rebuild
        orig_compute_doc = ms._compute_doc_summary_from_items
        injected_doc = {"done": False}

        def compute_doc_with_race(document_id, sources, working, **kwargs):
            result = orig_compute_doc(document_id, sources, working, **kwargs)
            if not injected_doc["done"]:
                injected_doc["done"] = True
                memory._append_session_brief_sync(
                    uid,
                    {
                        "session_id": "s3",
                        "document_id": doc,
                        "date": "2026-12-19",
                        "timestamp": "2026-12-19T10:00:00",
                        "correct_rate": 0.5,
                        "question_type": "choice",
                        "knowledge_gaps": [],
                    },
                )
            return result

        with patch.object(ms, "_compute_doc_summary_from_items", side_effect=compute_doc_with_race):
            d_sum = await ms.get_or_rebuild_doc_summary(uid, doc)

        self.assertEqual(d_sum["session_count"], 3)
        self.assertEqual(d_sum["average_correct_rate"], 0.5)
        # EMA for choice: 1.0 -> 0.6 -> 0.6*0.6 + 0.5*0.4 = 0.56
        self.assertEqual(d_sum["type_perf"]["choice"], {"n": 3, "avg": 0.56})

    def test_postgres_summary_commit_uses_advisory_lock(self):
        """Issue 3: PostgreSQL CAS commit uses per-user advisory lock, not local lock alone."""
        uid = "pg_user"
        lock_calls: list[str] = []

        def fake_pg_lock(user_id, database_url, operation):
            lock_calls.append(user_id)
            operation()

        with (
            patch.object(memory, "DATABASE_URL", "postgresql://example/studyloop"),
            patch.object(memory, "_run_with_postgres_session_archive_lock", side_effect=fake_pg_lock),
        ):
            ok_g = ms.commit_rebuilt_global_summary_sync(
                uid,
                expected_version=0,
                summary={
                    "rule_version": ms.SUMMARY_RULE_VERSION,
                    "version": 1,
                    "dirty": False,
                    "total_sessions": 0,
                    "recent_window": [],
                },
            )
            ok_d = ms.commit_rebuilt_doc_summary_sync(
                uid,
                "doc1",
                expected_version=0,
                summary={
                    "document_id": "doc1",
                    "rule_version": ms.SUMMARY_RULE_VERSION,
                    "version": 1,
                    "dirty": False,
                    "session_count": 0,
                    "recent_window": [],
                },
            )

        self.assertTrue(ok_g)
        self.assertTrue(ok_d)
        self.assertEqual(lock_calls, [uid, uid])

    async def test_hot_reads_still_zero_full_scans_after_r2_fixes(self):
        """Hot reads must remain O(1) with zero full-history scans."""
        uid = "hot_user"
        ns_src = memory._bank_ns(uid, "session_sources")
        for idx in range(1, 51):
            sid = f"s_{idx:03d}"
            self.inner.put(
                ns_src,
                sid,
                {
                    "session_id": sid,
                    "document_id": "doc1",
                    "date": "2026-12-01",
                    "timestamp": f"2026-12-01T12:{idx % 60:02d}:00",
                    "correct_rate": 0.8,
                    "question_type": "choice",
                    "knowledge_gaps": [],
                },
            )
        self.inner.put(memory._bank_ns(uid, "mastery"), "current", {"doc1": 0.8})

        await ms.get_or_rebuild_global_summary(uid)
        await ms.get_or_rebuild_doc_summary(uid, "doc1")

        self.proxy.reset_counters()
        self.assertEqual(await memory.get_user_session_count(uid), 50)
        self.assertEqual(await memory.get_user_session_count(uid, "doc1"), 50)
        prof = await memory.get_user_profile(uid)
        self.assertEqual(prof["total_sessions"], 50)
        ret = await mc.build_returning_context(uid, "doc1")
        self.assertTrue(ret["is_returning"])
        self.assertEqual(ret["session_count"], 50)
        self.assertEqual(self.proxy.full_history_scans, 0)
        self.assertEqual(self.proxy.scanned_rows, 0)


if __name__ == "__main__":
    unittest.main()
