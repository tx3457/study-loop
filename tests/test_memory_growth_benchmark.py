"""Offline memory growth benchmark CLI and long-term memory regression tests."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langgraph.store.memory import InMemoryStore

import scripts.benchmark_memory_growth as bench
import services.learner_preferences as lp
import services.memory as memory
import services.memory_context as mc
import services.memory_persist as memory_persist
import services.memory_summaries as ms
from scripts.evaluation_env import sandbox_settings
from scripts.store_metrics import CountingStoreProxy as _CountingStoreProxy


class TestMemoryGrowthBenchmark(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.snap_path = str(self.root / "memory_snapshot.json")
        self.env_patch = patch.dict(os.environ, sandbox_settings(self.root), clear=False)
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)
        self.inner = InMemoryStore()
        self.proxy = _CountingStoreProxy(self.inner)
        self.orig_store, self.orig_db = memory.store, memory.DATABASE_URL
        memory.store, memory.DATABASE_URL = self.proxy, None
        self.addCleanup(setattr, memory, "store", self.orig_store)
        self.addCleanup(setattr, memory, "DATABASE_URL", self.orig_db)
        self.snap_patch = patch.object(memory_persist, "snapshot_path", return_value=self.snap_path)
        self.snap_patch.start()
        self.addCleanup(self.snap_patch.stop)

    def test_cli_default_runs_100_and_writes_output(self):
        out_path = self.root / "report.json"
        self.assertEqual(bench.parse_args([]).sizes, [100])
        self.assertEqual(bench.main(["--output", str(out_path)]), 0)
        data = json.loads(out_path.read_text(encoding="utf-8"))
        row = data["results"]["100"]
        self.assertEqual(data["sizes"], [100])
        self.assertEqual(row["synthetic_prefill"]["count"], 100)
        self.assertGreater(row["real_commit_sample"]["committed"], 0)
        self.assertEqual(
            (row["hot_read"]["full_history_scans"], row["hot_read"]["scanned_rows"]), (0, 0)
        )
        self.assertLess(row["hot_read"]["global_summary_bytes"], 16_384)
        self.assertTrue(row["snapshot"]["restart_parity"]["count_match"])
        self.assertTrue(row["snapshot"]["restart_parity"]["avg_match"])

    async def test_rebuild_and_reload_with_multiple_pages_of_raw_history(self):
        row = await bench.run_scale_benchmark(1001, doc_count=4)
        self.assertFalse(row["cold_rebuild"]["skipped"])
        self.assertTrue(row["snapshot"]["saved"])
        self.assertTrue(row["real_commit_sample"]["post_commit_count_match"])
        self.assertEqual(row["snapshot"]["restart_parity"]["after"]["total_sessions"], 1002)
        self.assertEqual(
            (row["hot_read"]["full_history_scans"], row["hot_read"]["scanned_rows"]), (0, 0)
        )
        self.assertTrue(row["hot_read"]["parity_ok"])
        self.assertGreater(row["synthetic_prefill"]["estimated_sources_json_bytes"], 0)

    async def test_ignore_restore_and_pause_resume_preserve_history(self):
        uid = "u_ctrl"
        bench.seed_multi_doc_sources(self.inner, uid, 12, doc_count=2)
        await memory.append_weak_points(uid, ["薄弱点A", "薄弱点B"], document_id="doc_1")
        self.assertIn(
            "薄弱点A", (await mc.build_returning_context(uid, "doc_1"))["top_weak_points"]
        )

        await lp.update_memory_controls(
            uid,
            expected_revision=0,
            ignore_weak_points=[{"document_id": "doc_1", "point": "薄弱点A"}],
        )
        self.assertNotIn(
            "薄弱点A", (await mc.build_returning_context(uid, "doc_1"))["top_weak_points"]
        )
        self.assertEqual(await memory.get_user_session_count(uid), 12)
        await lp.update_memory_controls(
            uid,
            expected_revision=1,
            restore_weak_points=[{"document_id": "doc_1", "point": "薄弱点A"}],
        )
        self.assertIn(
            "薄弱点A", (await mc.build_returning_context(uid, "doc_1"))["top_weak_points"]
        )

        await lp.update_memory_controls(uid, expected_revision=2, pause_document_id="doc_1")
        self.assertFalse((await mc.build_returning_context(uid, "doc_1"))["is_returning"])
        await lp.update_memory_controls(uid, expected_revision=3, resume_document_id="doc_1")
        self.assertTrue((await mc.build_returning_context(uid, "doc_1"))["is_returning"])

    async def test_duplicate_out_of_order_cross_doc_legacy_archive_and_restart(self):
        uid = "u_arch"
        self.inner.put(
            memory._bank_ns(uid, "session_briefs"),
            "archive_legacy_0",
            {"type": "archive", "session_count": 3, "avg_correct_rate": 0.6, "date": "2024-01-01"},
        )
        for i in range(1, memory.ARCHIVE_THRESHOLD + 4):
            doc = "doc_1" if i % 2 else "doc_2"
            await memory.append_session_brief(
                uid,
                {
                    "session_id": f"s_{i:03d}",
                    "document_id": doc,
                    "date": f"2025-03-{i:02d}",
                    "timestamp": f"2025-03-{i:02d}T10:00:00",
                    "correct_rate": 0.8 if doc == "doc_1" else 0.4,
                    "question_type": "choice",
                    "knowledge_gaps": [],
                },
            )
        await memory.append_session_brief(
            uid,
            {
                "session_id": "s_001",
                "document_id": "doc_1",
                "date": "2025-03-01",
                "timestamp": "2025-03-01T10:00:00",
                "correct_rate": 0.8,
                "knowledge_gaps": [],
            },
        )
        await memory.append_session_brief(
            uid,
            {
                "session_id": "s_000_late",
                "document_id": "doc_1",
                "date": "2025-02-01",
                "timestamp": "2025-02-01T08:00:00",
                "correct_rate": 0.2,
                "knowledge_gaps": [],
            },
        )
        await memory.maybe_archive_session_briefs(uid)

        all_items = self.inner.search(
            memory._bank_ns(uid, "session_briefs"), limit=200
        ) + self.inner.search(memory._bank_ns(uid, "session_sources"), limit=200)
        ref_count, ref_avg = (
            memory._count_sessions(all_items),
            memory._average_session_score(all_items),
        )
        g_before = await ms.get_or_rebuild_global_summary(uid)
        d1_before = await ms.get_or_rebuild_doc_summary(uid, "doc_1")
        d2_before = await ms.get_or_rebuild_doc_summary(uid, "doc_2")
        self.assertTrue(g_before["legacy_archive_gap_unknown"])
        self.assertEqual(
            (g_before["total_sessions"], g_before["average_correct_rate"]), (ref_count, ref_avg)
        )
        self.assertNotEqual(d1_before["session_count"], d2_before["session_count"])

        self.assertTrue(memory_persist.save_snapshot(self.snap_path))
        memory.store = _CountingStoreProxy(InMemoryStore())
        self.assertGreater(memory_persist.load_snapshot(self.snap_path), 0)
        assert isinstance(memory.store, InMemoryStore)
        reloaded = _CountingStoreProxy(memory.store)
        memory.store = reloaded
        self.assertEqual(await memory.get_user_session_count(uid), ref_count)
        profile = await memory.get_user_profile(uid)
        assert profile is not None
        self.assertEqual(profile["average_correct_rate"], ref_avg)
        self.assertEqual(
            await memory.get_user_session_count(uid, document_id="doc_1"),
            d1_before["session_count"],
        )
        self.assertEqual(reloaded.full_history_scans, 0)


if __name__ == "__main__":
    unittest.main()


def test_local_history_reads_avoid_repeated_offset_walks():
    uid = "large-local"
    inner = InMemoryStore()
    proxy = _CountingStoreProxy(inner)
    bench.seed_multi_doc_sources(inner, uid, 420, doc_count=2)
    ns = memory._bank_ns(uid, "session_sources")
    with patch.object(memory, "store", proxy), patch.object(memory, "DATABASE_URL", None):
        assert len(memory._search_all_items(ns, event_filter={"document_id": "doc_1"})) == 210
        assert proxy.search_calls == 1
        proxy.reset_counters()
        assert len(memory_persist._all_items(proxy, ns)) == 420
        assert proxy.search_calls == 1
        proxy.reset_counters()
        with patch.object(memory, "DATABASE_URL", "postgresql://test-stub"):
            assert len(memory._search_all_items(ns)) == 420
            assert proxy.search_calls == 5
