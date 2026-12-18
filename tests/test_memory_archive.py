"""Regression tests for deterministic session archive planning and replay."""

import unittest
from unittest.mock import patch


def _brief(
    session_id: str,
    *,
    date: str = "2026-12-01",
    timestamp: str = "2026-12-01T09:00:00",
    correct_rate: float = 0.5,
    total_questions: int = 2,
    gaps: list[str] | None = None,
    document_id: str = "calc.md",
) -> dict:
    return {
        "session_id": session_id,
        "document_id": document_id,
        "date": date,
        "timestamp": timestamp,
        "correct_rate": correct_rate,
        "total_questions": total_questions,
        "knowledge_gaps": list(gaps or []),
    }


class TestMemoryArchivePure(unittest.TestCase):
    def test_same_timestamp_and_out_of_order_selection_is_deterministic(self):
        from services.memory_archive import (
            aggregate_episodes,
            build_archive_key,
            plan_session_archive,
        )

        # 乱序输入，且含相同 date/timestamp，按 (date, timestamp, key) 确定性排序。
        items = [
            (
                "k-c",
                _brief("s-c", date="2026-12-02", timestamp="2026-12-02T10:00:00", correct_rate=1.0),
            ),
            (
                "k-b",
                _brief(
                    "s-b",
                    date="2026-12-01",
                    timestamp="2026-12-01T09:00:00",
                    correct_rate=0.0,
                    gaps=["g1"],
                ),
            ),
            (
                "k-a",
                _brief(
                    "s-a",
                    date="2026-12-01",
                    timestamp="2026-12-01T09:00:00",
                    correct_rate=0.5,
                    gaps=["g1", "g2"],
                ),
            ),
            (
                "k-d",
                _brief("s-d", date="2026-12-01", timestamp="2026-12-01T09:00:00", correct_rate=0.5),
            ),
            (
                "k-e",
                _brief("s-e", date="2026-12-03", timestamp="2026-12-03T08:00:00", correct_rate=1.0),
            ),
        ]
        plan = plan_session_archive(items, threshold=4)
        self.assertEqual([key for key, _ in plan.to_archive], ["k-a", "k-b"])
        self.assertEqual(plan.stale_keys, [])
        self.assertEqual(len(plan.raw_episodes), 5)

        entry = aggregate_episodes(plan.to_archive, timestamp="2026-12-10T00:00:00")
        self.assertEqual(entry["session_ids"], ["s-a", "s-b"])
        self.assertEqual(entry["session_count"], 2)
        self.assertEqual(entry["avg_correct_rate"], 0.25)
        self.assertEqual(entry["period"], "2026-12-01 ~ 2026-12-01")
        self.assertEqual(entry["date"], "2026-12-01")
        self.assertEqual(entry["top_knowledge_gaps"][0], "g1")
        self.assertEqual(entry["total_questions"], 4)
        self.assertEqual(entry["timestamp"], "2026-12-10T00:00:00")
        self.assertEqual(
            build_archive_key(entry["session_ids"]),
            build_archive_key(["s-a", "s-b"]),
        )

    def test_threshold_boundary_and_stale_leftovers(self):
        from services.memory_archive import plan_session_archive

        at_limit = [(f"s-{i:02d}", _brief(f"s-{i:02d}")) for i in range(10)]
        plan_at = plan_session_archive(at_limit, threshold=10)
        self.assertEqual(plan_at.to_archive, [])
        self.assertEqual(plan_at.stale_keys, [])

        # 10 条未归档 + 2 条中断遗留原件：仅清理遗留原件，不触发新归档。
        with_stale = [
            ("archive_prev", {"type": "archive", "session_ids": ["old-1", "old-2"]}),
            ("old-1", _brief("old-1")),
            ("legacy-key-2", _brief("old-2")),
            *at_limit,
        ]
        plan_stale = plan_session_archive(with_stale, threshold=10)
        self.assertEqual(plan_stale.stale_keys, ["old-1", "legacy-key-2"])
        self.assertEqual(plan_stale.to_archive, [])
        self.assertEqual(len(plan_stale.raw_episodes), 12)

        over_limit = [(f"s-{i:02d}", _brief(f"s-{i:02d}")) for i in range(11)]
        plan_over = plan_session_archive(over_limit, threshold=10)
        self.assertEqual(len(plan_over.to_archive), 5)
        self.assertEqual([k for k, _ in plan_over.to_archive], [f"s-{i:02d}" for i in range(5)])


class TestMemoryArchiveReplay(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from langgraph.store.memory import InMemoryStore
        import services.memory as memory

        self.memory = memory
        self.store_patch = patch.object(memory, "store", InMemoryStore())
        self.store_patch.start()
        self.addCleanup(self.store_patch.stop)
        self.user = "archive-replay-user"
        self.ns = ("users", self.user, "session_briefs")
        self.src_ns = ("users", self.user, "session_sources")

    async def test_boundary_counts_and_now_iso_injection(self):
        m = self.memory
        for i in range(m.ARCHIVE_THRESHOLD):
            m.store.put(self.ns, f"s-{i:02d}", _brief(f"s-{i:02d}", date=f"2026-11-{i + 1:02d}"))

        await m.maybe_archive_session_briefs(self.user)
        history = await m.get_user_sessions(self.user)
        self.assertFalse(any(item.get("type") == "archive" for item in history))
        self.assertEqual(len(history), m.ARCHIVE_THRESHOLD)

        m.store.put(self.ns, "s-10", _brief("s-10", date="2026-11-11"))
        with patch.object(m, "_now_iso", return_value="2026-12-18T12:00:00"):
            await m.maybe_archive_session_briefs(self.user)

        history = await m.get_user_sessions(self.user)
        archives = [item for item in history if item.get("type") == "archive"]
        raw = [item for item in history if item.get("type") != "archive"]
        self.assertEqual(len(archives), 1)
        self.assertEqual(archives[0]["session_count"], 5)
        self.assertEqual(archives[0]["timestamp"], "2026-12-18T12:00:00")
        self.assertEqual(len(raw), 6)
        self.assertEqual(await m.get_user_session_count(self.user), 11)

    async def test_interrupted_delete_replay_preserves_sources_and_cleans_leftovers(self):
        m = self.memory
        # 乱序写入 11 条相同时间戳记录，模拟归档写入后删除途中崩溃。
        keys = [f"k-{i:02d}" for i in reversed(range(11))]
        for key in keys:
            m.store.put(
                self.ns, key, _brief(key, date="2026-12-01", timestamp="2026-12-01T09:00:00")
            )

        original_delete = m.store.delete
        deleted_count = 0

        def crash_mid_delete(store_obj, ns, key):
            nonlocal deleted_count
            if ns == self.ns:
                deleted_count += 1
                if deleted_count == 2:
                    raise RuntimeError("crash during archive delete")
            return original_delete(ns, key)

        with patch.object(type(m.store), "delete", new=crash_mid_delete):
            with self.assertRaisesRegex(RuntimeError, "crash during archive delete"):
                m._archive_session_briefs_sync(self.user)

        # 中断后重放：清理遗留原件，所有旧原件均已保留在 session_sources，且不重复计数。
        await m.maybe_archive_session_briefs(self.user)
        for key in keys:
            self.assertIsNotNone(m.store.get(self.src_ns, key))
        for key in [f"k-{i:02d}" for i in range(5)]:
            self.assertIsNone(m.store.get(self.ns, key))
        self.assertEqual(await m.get_user_session_count(self.user), 11)
        profile = await m.get_user_profile(self.user)
        self.assertEqual(profile["total_sessions"], 11)


if __name__ == "__main__":
    unittest.main()
