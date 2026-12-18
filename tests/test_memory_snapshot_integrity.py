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

    def test_snapshot_and_pending_share_atomic_sync_order_and_preserve_v1_format(self):
        """Both snapshot and pending files write same-dir temp -> flush -> fsync -> replace -> dir fsync."""
        memory.store.put(("users", "sync-u", "mastery"), "current", {"doc.pdf": 0.8})

        for label, invoke in (
            ("snapshot", lambda: memory_persist.save_snapshot(str(self.snap_path))),
            (
                "pending",
                lambda: memory_persist.save_pending_commits(
                    [
                        {
                            "kind": "tool_grade_event",
                            "commit_id": "tge_sync_1",
                            "user_id": "sync-u",
                            "document_id": "doc.pdf",
                            "event_id": "tge_sync_1",
                            "score": 0.5,
                            "gaps": ["导数"],
                            "grade_digest": "a" * 64,
                            "observed_at": "2026-12-18T00:00:00",
                            "logical_session_id": "ls1",
                            "grade_call_id": "gc1",
                        }
                    ],
                    str(self.snap_path),
                ),
            ),
        ):
            with self.subTest(target=label):
                self._assert_sync_order(invoke)

        # Original v1 snapshot format & pending format remain intact and reloadable.
        snap_payload = json.loads(self.snap_path.read_text(encoding="utf-8"))
        self.assertEqual(snap_payload["version"], 1)
        self.assertIsInstance(snap_payload["items"], list)
        pending_file = Path(memory_persist.pending_commits_path(str(self.snap_path)))
        pending_payload = json.loads(pending_file.read_text(encoding="utf-8"))
        self.assertEqual(pending_payload["version"], 1)
        self.assertEqual(len(pending_payload["pending_commits"]), 1)

    def _assert_sync_order(self, invoke):
        events: list[str] = []
        active_file_fds: set[int] = set()
        active_dir_fds: set[int] = set()

        orig_mkstemp = tempfile.mkstemp
        orig_fdopen = os.fdopen
        orig_fsync = os.fsync
        orig_replace = os.replace
        orig_open = os.open
        orig_close = os.close

        def tracked_mkstemp(*args, **kwargs):
            self.assertEqual(
                os.path.abspath(kwargs["dir"]),
                os.path.abspath(self.temp_dir.name),
            )
            fd, tmp_name = orig_mkstemp(*args, **kwargs)
            active_file_fds.add(fd)
            events.append("mkstemp")
            return fd, tmp_name

        def tracked_fdopen(fd, *args, **kwargs):
            handle = orig_fdopen(fd, *args, **kwargs)
            orig_write = handle.write
            orig_flush = handle.flush

            class _TrackedFile:
                def write(self, data):
                    events.append("write")
                    return orig_write(data)

                def flush(self):
                    events.append("flush")
                    return orig_flush()

                def fileno(self):
                    return handle.fileno()

                def __enter__(self):
                    handle.__enter__()
                    return self

                def __exit__(self, exc_type, exc, tb):
                    try:
                        return handle.__exit__(exc_type, exc, tb)
                    finally:
                        active_file_fds.discard(fd)

            return _TrackedFile()

        def tracked_fsync(fd):
            if fd in active_dir_fds:
                events.append("fsync_dir")
            elif fd in active_file_fds:
                events.append("fsync_file")
            else:
                events.append("fsync_other")
            return orig_fsync(fd)

        def tracked_replace(src, dst):
            self.assertEqual(os.path.dirname(src), os.path.dirname(dst))
            events.append("replace")
            return orig_replace(src, dst)

        def tracked_open(path, flags, *args, **kwargs):
            fd = orig_open(path, flags, *args, **kwargs)
            if os.path.abspath(str(path)) == os.path.abspath(self.temp_dir.name):
                active_dir_fds.add(fd)
            return fd

        def tracked_close(fd):
            active_dir_fds.discard(fd)
            active_file_fds.discard(fd)
            return orig_close(fd)

        with (
            patch.dict(os.environ, {"DATABASE_URL": ""}),
            patch("tempfile.mkstemp", side_effect=tracked_mkstemp),
            patch("os.fdopen", side_effect=tracked_fdopen),
            patch("os.fsync", side_effect=tracked_fsync),
            patch("os.replace", side_effect=tracked_replace),
            patch("os.open", side_effect=tracked_open),
            patch("os.close", side_effect=tracked_close),
        ):
            result = invoke()

        self.assertTrue(result)
        expected_prefix = ["mkstemp", "write", "flush", "fsync_file", "replace"]
        self.assertEqual(events[: len(expected_prefix)], expected_prefix)
        if os.name == "posix":
            self.assertEqual(events, [*expected_prefix, "fsync_dir"])

    def test_atomic_write_failure_cleans_temp_file_preserves_target_and_propagates_error(self):
        """Failures during fsync or replace clean temp files, preserve old file, and propagate."""
        memory.store.put(("users", "orig-u", "mastery"), "current", {"doc.pdf": 0.4})
        with patch.dict(os.environ, {"DATABASE_URL": ""}):
            self.assertTrue(memory_persist.save_snapshot(str(self.snap_path)))
        before_sha = _sha256_file(self.snap_path)

        memory.store.put(("users", "orig-u", "mastery"), "current", {"doc.pdf": 0.9})

        # 1. File fsync error on snapshot save: returns io_error, cleans temp, preserves old file.
        with (
            patch.dict(os.environ, {"DATABASE_URL": ""}),
            patch("os.fsync", side_effect=OSError("disk io error")),
        ):
            res = memory_persist.save_snapshot_detailed(str(self.snap_path))
        self.assertEqual(res.status, "io_error")
        self.assertEqual(res.error_type, "OSError")
        self.assertEqual(_sha256_file(self.snap_path), before_sha)
        self.assertEqual(list(Path(self.temp_dir.name).glob("*.tmp")), [])

        # 2. Replace error on save_pending_commits: propagates OSError and leaves zero temp files.
        with (
            patch.dict(os.environ, {"DATABASE_URL": ""}),
            patch("os.replace", side_effect=OSError("replace failed")),
        ):
            with self.assertRaisesRegex(OSError, "replace failed"):
                memory_persist.save_pending_commits(
                    [
                        {
                            "kind": "tool_grade_event",
                            "commit_id": "tge_err_1",
                            "user_id": "orig-u",
                            "document_id": "doc.pdf",
                            "event_id": "tge_err_1",
                        }
                    ],
                    str(self.snap_path),
                )
        self.assertEqual(list(Path(self.temp_dir.name).glob("*.tmp")), [])
        self.assertFalse(Path(memory_persist.pending_commits_path(str(self.snap_path))).exists())

        # 3. Direct atomic_write_text propagates BaseException (e.g. CancelledError) and cleans temp.
        with patch("os.replace", side_effect=asyncio.CancelledError()):
            with self.assertRaises(asyncio.CancelledError):
                memory_persist.atomic_write_text(
                    str(self.snap_path),
                    '{"version":1,"items":[]}',
                    prefix=".memsnap_",
                )
        self.assertEqual(_sha256_file(self.snap_path), before_sha)
        self.assertEqual(list(Path(self.temp_dir.name).glob("*.tmp")), [])

        # 4. Restart reload after failures still restores the intact original snapshot.
        memory.store = InMemoryStore()
        with patch.dict(os.environ, {"DATABASE_URL": ""}):
            self.assertEqual(memory_persist.load_snapshot(str(self.snap_path)), 1)
            self.assertEqual(
                memory.store.get(("users", "orig-u", "mastery"), "current").value,
                {"doc.pdf": 0.4},
            )


if __name__ == "__main__":
    unittest.main()
