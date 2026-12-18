"""Stage H tests: read-cost governance, bounded rebuildable summaries, parity, CAS guard, and F-control fallback."""

from __future__ import annotations

import asyncio
import json
import threading
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from langgraph.store.memory import InMemoryStore

import services.learner_preferences as lp
import services.memory as memory
import services.memory_context as mc
import services.memory_persist as memory_persist
import services.memory_summaries as ms
from models.grader import GradingReport, QuestionGrade


class _CountingStoreProxy:
    """Wraps InMemoryStore to count get/search calls and scanned items without changing behavior."""

    def __init__(self, inner: InMemoryStore) -> None:
        self._inner = inner
        self.reset_counters()

    def reset_counters(self) -> None:
        self.get_calls = 0
        self.search_calls = 0
        self.scanned_rows = 0
        self.full_history_scans = 0
        self.search_by_bank: dict[str, int] = {}

    def get(self, namespace, key, *args, **kwargs):
        self.get_calls += 1
        return self._inner.get(namespace, key, *args, **kwargs)

    def put(self, namespace, key, value, *args, **kwargs):
        return self._inner.put(namespace, key, value, *args, **kwargs)

    def delete(self, namespace, key, *args, **kwargs):
        return self._inner.delete(namespace, key, *args, **kwargs)

    def search(self, namespace, *args, **kwargs):
        self.search_calls += 1
        bank = namespace[2] if len(namespace) >= 3 else str(namespace)
        self.search_by_bank[bank] = self.search_by_bank.get(bank, 0) + 1
        if bank in {"session_sources", "session_briefs"}:
            self.full_history_scans += 1
        rows = self._inner.search(namespace, *args, **kwargs)
        self.scanned_rows += len(rows)
        return rows

    def list_namespaces(self, *args, **kwargs):
        return self._inner.list_namespaces(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


def _seed_raw_sources(inner: InMemoryStore, user_id: str, count: int, *, doc_id: str = "doc1") -> None:
    ns_src = memory._bank_ns(user_id, "session_sources")
    for idx in range(1, count + 1):
        sid = f"s_{idx:05d}"
        rate = round(((idx % 5) + 1) / 5.0, 2)
        day = f"2026-{(idx % 12) + 1:02d}-{(idx % 28) + 1:02d}"
        brief = {
            "session_id": sid,
            "document_id": doc_id,
            "date": day,
            "timestamp": f"{day}T12:{idx % 60:02d}:00",
            "correct_rate": rate,
            "question_type": ("choice", "true_false", "short_answer")[idx % 3],
            "knowledge_gaps": ["薄弱点A"] if rate < 0.6 else [],
        }
        inner.put(ns_src, sid, brief)


class TestMemoryReadCostH(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.snap_path = str(Path(self.temp_dir.name) / "memory_snapshot.json")
        self.inner = InMemoryStore()
        self.proxy = _CountingStoreProxy(self.inner)
        self.orig_store = memory.store
        memory.store = self.proxy
        self.addCleanup(setattr, memory, "store", self.orig_store)
        self.snap_patch = patch.object(memory_persist, "snapshot_path", return_value=self.snap_path)
        self.snap_patch.start()
        self.addCleanup(self.snap_patch.stop)

    async def test_same_tick_flushes_share_one_snapshot_and_preserve_all_sources(self):
        _seed_raw_sources(self.inner, "flush-user", 150)
        writes = []
        replace = memory_persist.os.replace

        def measured_replace(src, dst):
            writes.append(Path(src).stat().st_size)
            return replace(src, dst)

        with patch.object(memory_persist.os, "replace", measured_replace):
            await asyncio.gather(*(memory.ensure_durable_memory_persistence() for _ in range(4)))
        self.assertEqual(writes, [Path(self.snap_path).stat().st_size])
        self.assertEqual(self.proxy.scanned_rows, 150)
        self.assertEqual(memory_persist.load_snapshot(self.snap_path), 150)
        self.assertEqual(await memory.get_user_session_count("flush-user"), 150)

    async def test_late_flush_does_not_join_an_older_dump_already_in_flight(self):
        captured = asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()
        replace = memory_persist.os.replace
        ns = memory._bank_ns("flush-user", "mastery")

        def pause_first_replace(src, dst):
            if not release.is_set():
                loop.call_soon_threadsafe(captured.set)
                if not release.wait(5):
                    raise TimeoutError("first snapshot stalled")
            return replace(src, dst)

        with patch.object(memory_persist.os, "replace", pause_first_replace):
            self.inner.put(ns, "current", {"doc": 0.1})
            first = asyncio.create_task(memory.ensure_durable_memory_persistence())
            try:
                await asyncio.wait_for(captured.wait(), timeout=3)
                self.inner.put(ns, "current", {"doc": 0.9})
                second = asyncio.create_task(memory.ensure_durable_memory_persistence())
                await asyncio.sleep(0)
            finally:
                release.set()
            await asyncio.gather(first, second)
        memory_persist.load_snapshot(self.snap_path)
        self.assertEqual(memory.store.get(ns, "current").value, {"doc": 0.9})

    async def test_hot_reads_stay_constant_bound_and_zero_full_scans_from_100_to_10000_sources(self):
        hot_metrics: dict[int, dict] = {}
        for scale in (100, 1000, 10000):
            inner = InMemoryStore()
            proxy = _CountingStoreProxy(inner)
            memory.store = proxy
            uid = f"u_{scale}"
            _seed_raw_sources(inner, uid, scale, doc_id="doc1")
            # Seed mastery so profile & returning context exercise full path
            inner.put(memory._bank_ns(uid, "mastery"), "current", {"doc1": 0.72})

            # Warm summaries once (simulating source-written-without-projection cold rebuild)
            await ms.get_or_rebuild_global_summary(uid)
            await ms.get_or_rebuild_doc_summary(uid, "doc1")

            # Verify hot summary records themselves are strictly bounded in UTF-8 bytes (NOT giant JSON!)
            g_sum = inner.get(memory._bank_ns(uid, ms.GLOBAL_SUMMARY_BANK), "current").value
            d_sum = inner.get(memory._bank_ns(uid, ms.DOC_SUMMARY_BANK), "doc1").value
            g_bytes = len(json.dumps(g_sum, ensure_ascii=False).encode("utf-8"))
            d_bytes = len(json.dumps(d_sum, ensure_ascii=False).encode("utf-8"))
            self.assertLess(g_bytes, 16_384)
            self.assertLess(d_bytes, 16_384)
            self.assertEqual(g_sum["total_sessions"], scale)
            self.assertEqual(d_sum["session_count"], scale)

            # Measure hot reads on cache hit: MUST perform ZERO full-history scans!
            proxy.reset_counters()
            t0 = time.perf_counter()
            cnt_global = await memory.get_user_session_count(uid)
            cnt_doc = await memory.get_user_session_count(uid, document_id="doc1")
            prof = await memory.get_user_profile(uid)
            returning = await mc.build_returning_context(uid, "doc1")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            self.assertEqual(cnt_global, scale)
            self.assertEqual(cnt_doc, scale)
            self.assertEqual(prof["total_sessions"], scale)
            self.assertTrue(returning["is_returning"])
            self.assertEqual(returning["session_count"], scale)
            self.assertEqual(returning["document_session_count"], scale)
            # Zero full-history scans on session_sources / session_briefs!
            self.assertEqual(proxy.full_history_scans, 0)
            self.assertEqual(proxy.scanned_rows, 0)

            hot_metrics[scale] = {
                "get_calls": proxy.get_calls,
                "search_calls": proxy.search_calls,
                "scanned_rows": proxy.scanned_rows,
                "global_summary_bytes": g_bytes,
                "doc_summary_bytes": d_bytes,
                "elapsed_ms": round(elapsed_ms, 2),
            }

        # Constant upper bound: hot read calls & scanned rows at 10000 == at 100!
        self.assertEqual(hot_metrics[100]["get_calls"], hot_metrics[10000]["get_calls"])
        self.assertEqual(hot_metrics[100]["scanned_rows"], hot_metrics[10000]["scanned_rows"])

    async def test_parity_with_full_scan_for_legacy_archives_duplicates_late_arrivals_and_missing_projection(self):
        uid = "u_parity"
        # 1. Legacy archive with 3 pre-source sessions (no raw session_sources -> gap explicitly marked!)
        self.inner.put(
            memory._bank_ns(uid, "session_briefs"),
            "archive_legacy_1",
            {
                "type": "archive",
                "session_count": 3,
                "avg_correct_rate": 0.6,
                "date": "2026-01-01",
            },
        )
        # 2. Normal in-order appends via append_session_brief (incremental path)
        await memory.append_session_brief(
            uid,
            {
                "session_id": "s_002",
                "document_id": "doc1",
                "date": "2026-06-02",
                "timestamp": "2026-06-02T10:00:00",
                "correct_rate": 0.8,
                "question_type": "choice",
                "knowledge_gaps": [],
            },
        )
        # 3. Duplicate session_id write -> must not double count!
        await memory.append_session_brief(
            uid,
            {
                "session_id": "s_002",
                "document_id": "doc1",
                "date": "2026-06-02",
                "timestamp": "2026-06-02T10:00:00",
                "correct_rate": 0.8,
                "question_type": "choice",
                "knowledge_gaps": [],
            },
        )
        # 4. Out-of-order / late-arriving historical session -> marks dirty & rebuilds exact parity!
        await memory.append_session_brief(
            uid,
            {
                "session_id": "s_001_late",
                "document_id": "doc1",
                "date": "2026-05-01",
                "timestamp": "2026-05-01T08:00:00",
                "correct_rate": 0.4,
                "question_type": "choice",
                "knowledge_gaps": ["延迟到达概念"],
            },
        )

        # Reference full-history calculation
        all_items = (
            self.inner.search(memory._bank_ns(uid, "session_briefs"), limit=100)
            + self.inner.search(memory._bank_ns(uid, "session_sources"), limit=100)
        )
        ref_count = memory._count_sessions(all_items)
        ref_avg = memory._average_session_score(all_items)

        g_sum = await ms.get_or_rebuild_global_summary(uid)
        d_sum = await ms.get_or_rebuild_doc_summary(uid, "doc1")
        self.assertTrue(g_sum["legacy_archive_gap_unknown"])
        self.assertEqual(g_sum["total_sessions"], ref_count)
        self.assertEqual(g_sum["average_correct_rate"], ref_avg)
        self.assertEqual(d_sum["session_count"], 2)

        # 5. Source written without projection (projection deleted) recovers accurately
        self.inner.delete(memory._bank_ns(uid, ms.GLOBAL_SUMMARY_BANK), "current")
        self.assertEqual(await memory.get_user_session_count(uid), ref_count)
        prof = await memory.get_user_profile(uid)
        self.assertEqual(prof["average_correct_rate"], ref_avg)

    async def test_version_check_prevents_slow_rebuild_from_overwriting_newer_summary(self):
        uid = "u_cas"
        await memory.append_session_brief(
            uid,
            {
                "session_id": "s1",
                "document_id": "doc1",
                "date": "2026-06-01",
                "timestamp": "2026-06-01T10:00:00",
                "correct_rate": 0.5,
                "knowledge_gaps": [],
            },
        )
        g1 = await ms.get_or_rebuild_global_summary(uid)
        stale_version = g1["version"]

        # Newer write advances version
        await memory.append_session_brief(
            uid,
            {
                "session_id": "s2",
                "document_id": "doc1",
                "date": "2026-06-02",
                "timestamp": "2026-06-02T10:00:00",
                "correct_rate": 1.0,
                "knowledge_gaps": [],
            },
        )
        g2 = await ms.get_or_rebuild_global_summary(uid)
        self.assertGreater(g2["version"], stale_version)

        # Slow rebuild attempting to commit with stale_version MUST be rejected!
        committed = ms.commit_rebuilt_global_summary_sync(
            uid,
            expected_version=stale_version,
            summary={**g1, "total_sessions": 1, "version": stale_version + 1},
        )
        self.assertFalse(committed)
        latest = await ms.get_or_rebuild_global_summary(uid)
        self.assertEqual(latest["total_sessions"], 2)

    async def test_consolidate_uses_doc_summary_and_cache_failure_falls_back_while_honoring_stage_f(self):
        uid = "u_fallback"
        _seed_raw_sources(self.inner, uid, 50, doc_id="doc1")
        await ms.get_or_rebuild_doc_summary(uid, "doc1")
        await ms.get_or_rebuild_global_summary(uid)

        # consolidate_session_extras uses doc summary with 0 full-history scans on cache hit
        report = GradingReport(
            session_id="s_new_51",
            total=1,
            correct=1,
            score=1.0,
            summary="不错",
            grades=[
                QuestionGrade(
                    index=0,
                    question="Q",
                    user_answer="A",
                    correct_answer="A",
                    is_correct=True,
                    score=1.0,
                    explanation="ok",
                )
            ],
        )
        self.proxy.reset_counters()
        await memory.consolidate_session_extras(
            uid, report, "doc1", question_type="choice", session_id="s_new_51", persist=False
        )
        self.assertEqual(self.proxy.full_history_scans, 0)

        # Pause doc1 via Stage F -> even if summary cache read fails, fallback MUST still obey F pause!
        await lp.update_memory_controls(uid, expected_revision=0, pause_document_id="doc1")
        with patch.object(ms, "get_or_rebuild_doc_summary", side_effect=RuntimeError("cache down")):
            returning = await mc.build_returning_context(uid, "doc1")
            self.assertFalse(returning["is_returning"])

        # Resume doc1 -> summary failure gracefully falls back to raw evidence!
        await lp.update_memory_controls(uid, expected_revision=1, resume_document_id="doc1")
        with patch.object(ms, "get_or_rebuild_global_summary", side_effect=RuntimeError("cache down")):
            cnt = await memory.get_user_session_count(uid)
            self.assertEqual(cnt, 50)


if __name__ == "__main__":
    unittest.main()
