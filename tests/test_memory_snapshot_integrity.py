"""Stage B2 tests: strict snapshot integrity validation, isolated staging, and fail-closed startup."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from langgraph.store.memory import InMemoryStore

import main
import services.memory as memory
import services.memory_persist as memory_persist


def _sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _snapshot_logical_records(store) -> dict[tuple[tuple[str, ...], str], dict]:
    records: dict[tuple[tuple[str, ...], str], dict] = {}
    for ns in memory_persist._all_namespaces(store):
        for item in memory_persist._all_items(store, ns):
            records[(tuple(item.namespace), item.key)] = item.value
    return records


class TestMemorySnapshotIntegrity(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.snap_path = Path(self.temp_dir.name) / "memory.json"

        self.original_store = memory.store
        self.store_patch = patch.object(memory, "store", InMemoryStore())
        self.store_patch.start()
        self.addCleanup(self.store_patch.stop)

    def _seed_live_sentinel(self):
        memory.store.put(("users", "sentinel-user", "mastery"), "current", {"doc": 0.99})

    def test_corrupt_snapshot_variants_raise_and_preserve_file_and_live_store(self):
        cases: list[tuple[str, str]] = [
            ("truncated_json", '{"version": 1, "items": [{"ns": ["users", "u", "mastery"]'),
            ("non_object_root", '[{"version": 1}]'),
            ("unknown_version_2", json.dumps({"version": 2, "items": []})),
            ("unknown_version_0", json.dumps({"version": 0, "items": []})),
            ("string_version", json.dumps({"version": "1", "items": []})),
            ("bool_true_version", json.dumps({"version": True, "items": []})),
            ("missing_version", json.dumps({"items": []})),
            ("items_not_list", json.dumps({"version": 1, "items": {}})),
            ("item_not_dict", json.dumps({"version": 1, "items": ["bad"]})),
            ("empty_ns", json.dumps({"version": 1, "items": [{"ns": [], "key": "k", "value": {}}]})),
            ("string_ns", json.dumps({"version": 1, "items": [{"ns": "users", "key": "k", "value": {}}]})),
            ("blank_ns_seg", json.dumps({"version": 1, "items": [{"ns": ["users", " "], "key": "k", "value": {}}]})),
            ("int_ns_seg", json.dumps({"version": 1, "items": [{"ns": ["users", 1], "key": "k", "value": {}}]})),
            ("blank_key", json.dumps({"version": 1, "items": [{"ns": ["users", "u"], "key": " ", "value": {}}]})),
            ("int_key", json.dumps({"version": 1, "items": [{"ns": ["users", "u"], "key": 1, "value": {}}]})),
            ("non_dict_value", json.dumps({"version": 1, "items": [{"ns": ["users", "u"], "key": "k", "value": [1]}]})),
            (
                "duplicate_composite_key",
                json.dumps({
                    "version": 1,
                    "items": [
                        {"ns": ["users", "u", "mastery"], "key": "current", "value": {"a": 0.1}},
                        {"ns": ["users", "u", "mastery"], "key": "current", "value": {"a": 0.9}},
                    ],
                }),
            ),
        ]

        for label, raw_content in cases:
            with self.subTest(case=label):
                memory.store = InMemoryStore()
                self._seed_live_sentinel()
                before_store = _snapshot_logical_records(memory.store)

                path = Path(self.temp_dir.name) / f"{label}.json"
                path.write_text(raw_content, encoding="utf-8")
                before_sha = _sha256_file(path)

                with patch.dict(os.environ, {"DATABASE_URL": ""}):
                    with self.assertRaises(memory_persist.SnapshotIntegrityError):
                        memory_persist.load_snapshot(str(path))

                self.assertEqual(_sha256_file(path), before_sha)
                self.assertEqual(_snapshot_logical_records(memory.store), before_store)

    def test_mid_load_put_error_leaves_zero_partial_state_in_live_store(self):
        self._seed_live_sentinel()
        before_store = _snapshot_logical_records(memory.store)

        self.snap_path.write_text(
            json.dumps({
                "version": 1,
                "items": [
                    {"ns": ["users", "u1", "mastery"], "key": "current", "value": {"doc1": 0.5}},
                    {"ns": ["users", "u2", "mastery"], "key": "current", "value": {"doc2": 0.8}},
                ],
            }),
            encoding="utf-8",
        )
        before_sha = _sha256_file(self.snap_path)

        original_put = InMemoryStore.put
        calls = {"n": 0}

        def failing_second_put(store_self, namespace, key, value, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("injected put failure")
            return original_put(store_self, namespace, key, value, *args, **kwargs)

        with patch.dict(os.environ, {"DATABASE_URL": ""}), patch.object(
            InMemoryStore, "put", new=failing_second_put
        ):
            with self.assertRaises(memory_persist.SnapshotIntegrityError) as raised:
                memory_persist.load_snapshot(str(self.snap_path))
        self.assertEqual(raised.exception.reason, "stage_put_failed")

        self.assertEqual(_sha256_file(self.snap_path), before_sha)
        # Live store must NOT have u1's half-loaded record; must match pre-load sentinel
        self.assertEqual(_snapshot_logical_records(memory.store), before_store)

    def test_io_error_raises_rather_than_returning_zero(self):
        directory_as_file = Path(self.temp_dir.name) / "is_a_directory"
        directory_as_file.mkdir()
        with patch.dict(os.environ, {"DATABASE_URL": ""}):
            with self.assertRaises(memory_persist.SnapshotIntegrityError) as raised:
                memory_persist.load_snapshot(str(directory_as_file))
        self.assertEqual(raised.exception.reason, "io_error")

    def test_distinguishes_postgres_skip_missing_and_valid_empty_snapshot(self):
        # Missing file -> missing / 0
        missing = Path(self.temp_dir.name) / "missing.json"
        with patch.dict(os.environ, {"DATABASE_URL": ""}):
            res_missing = memory_persist.load_snapshot_detailed(str(missing))
            self.assertEqual(res_missing.status, "missing")
            self.assertEqual(res_missing.item_count, 0)

        # Valid empty snapshot -> loaded_empty / 0
        empty_snap = Path(self.temp_dir.name) / "empty.json"
        empty_snap.write_text(json.dumps({"version": 1, "items": []}), encoding="utf-8")
        with patch.dict(os.environ, {"DATABASE_URL": ""}):
            res_empty = memory_persist.load_snapshot_detailed(str(empty_snap))
            self.assertEqual(res_empty.status, "loaded_empty")
            self.assertEqual(res_empty.item_count, 0)

        # Postgres mode -> skipped_postgres even if file is corrupt
        bad_snap = Path(self.temp_dir.name) / "bad_pg.json"
        bad_snap.write_text("{corrupt", encoding="utf-8")
        with patch.dict(os.environ, {"DATABASE_URL": "postgresql://ignored"}):
            res_pg = memory_persist.load_snapshot_detailed(str(bad_snap))
            self.assertEqual(res_pg.status, "skipped_postgres")
            self.assertEqual(res_pg.item_count, 0)

    def test_multipage_multibank_legacy_and_practice_v1_roundtrip_restart(self):
        # Populate >100 namespaces, >100 items, legacy profile/sessions, and fragment practice banks
        for i in range(105):
            memory.store.put(("users", f"page-u-{i}", "mastery"), "current", {"doc": round(i / 105, 3)})
        for i in range(105):
            memory.store.put(("users", "heavy-u", "error_log"), f"err-{i}", {"point": f"p-{i}"})
        # Legacy namespaces
        memory.store.put(("users", "legacy-u", "profile"), "profile", {"topic_mastery": {"old.md": 0.7}})
        memory.store.put(("users", "legacy-u", "sessions"), "s-1", {"correct_rate": 0.5})
        # Fragment practice banks
        memory.store.put(("users", "practice-u", "practice_state"), "current", {"due": ["card-1"]})
        memory.store.put(("users", "practice-u", "practice_cards"), "card-1", {"card_id": "card-1", "q": "Q"})

        expected = _snapshot_logical_records(memory.store)

        with patch.dict(os.environ, {"DATABASE_URL": ""}):
            self.assertTrue(memory_persist.save_snapshot(str(self.snap_path)))
            # Simulate clean restart into a brand new empty Store
            memory.store = InMemoryStore()
            loaded_count = memory_persist.load_snapshot(str(self.snap_path))
            self.assertEqual(loaded_count, len(expected))
            self.assertEqual(_snapshot_logical_records(memory.store), expected)

            # Save again after restart and reload a second time
            second_path = Path(self.temp_dir.name) / "memory_restarted.json"
            self.assertTrue(memory_persist.save_snapshot(str(second_path)))
            memory.store = InMemoryStore()
            self.assertEqual(memory_persist.load_snapshot(str(second_path)), len(expected))
            self.assertEqual(_snapshot_logical_records(memory.store), expected)

    def test_corrupt_snapshot_refuses_app_lifespan_startup_and_never_overwrites_file(self):
        self.snap_path.write_text('{"version": 1, "items": [{"ns": "corrupt"', encoding="utf-8")
        before_sha = _sha256_file(self.snap_path)
        save_spy = AsyncMock(wraps=main._save_memory_snapshot)

        async def run_lifespan():
            async with main.lifespan(main.app):
                self.fail("lifespan must not yield when local memory snapshot is corrupt")

        with patch.dict(
            os.environ,
            {"DATABASE_URL": "", "MEMORY_SNAPSHOT_PATH": str(self.snap_path)},
        ), patch.object(
            main, "_save_memory_snapshot", new=save_spy
        ), patch.object(
            main, "_connect_mcp_live_servers", AsyncMock()
        ), patch.object(
            main, "_cleanup_mcp_live_servers", AsyncMock()
        ), patch.object(
            main, "_shutdown_vectorstore_io", AsyncMock()
        ), patch.object(
            main, "close_managed_provider_clients", AsyncMock()
        ):
            with self.assertRaises(memory_persist.SnapshotIntegrityError):
                asyncio.run(run_lifespan())

        save_spy.assert_not_awaited()
        self.assertEqual(_sha256_file(self.snap_path), before_sha)


if __name__ == "__main__":
    unittest.main()
