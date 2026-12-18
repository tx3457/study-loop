"""Storage-readiness service and HTTP contract tests."""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import sqlite3
import stat
import sys
import threading
import types
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from fastapi.testclient import TestClient

import routers.health as health_router
import services.memory as memory
import services.vectorstore as vectorstore
from main import app
from services.postgres_readiness import (
    POSTGRES_SCHEMA_INSPECTION_SQL,
    REQUIRED_POSTGRES_TABLES,
    PostgresSchemaInitializationError,
    PostgresSchemaUnavailableError,
    PostgresStoreTarget,
    initialize_postgres_schemas,
    validate_postgres_schema_rows,
)
from services.storage_readiness import (
    StorageReadinessChecker,
    _probe_local_state_paths,
    _probe_postgres_connection,
    _selected_local_state_paths,
)


def _all_schema_catalog_rows(
    *,
    exclude_tables: set[str] | None = None,
    exclude_columns: dict[str, set[str]] | None = None,
    privilege_overrides: dict[str, dict[str, bool]] | None = None,
    column_select_overrides: dict[tuple[str, str], bool] | None = None,
) -> list[tuple[str, str, bool, bool, bool, bool, bool, bool]]:
    excluded_tables = exclude_tables or set()
    excluded_columns = exclude_columns or {}
    overrides = privilege_overrides or {}
    col_overrides = column_select_overrides or {}
    rows: list[tuple[str, str, bool, bool, bool, bool, bool, bool]] = []
    for requirement in REQUIRED_POSTGRES_TABLES:
        if requirement.table in excluded_tables:
            continue
        table_overrides = overrides.get(requirement.table, {})
        can_use_schema = table_overrides.get("USAGE", True)
        can_select = table_overrides.get("SELECT", True)
        can_insert = table_overrides.get("INSERT", True)
        can_update = table_overrides.get("UPDATE", True)
        can_delete = table_overrides.get("DELETE", True)
        skipped_cols = excluded_columns.get(requirement.table, set())
        for column in sorted(requirement.columns):
            if column in skipped_cols:
                continue
            can_select_col = col_overrides.get(
                (requirement.table, column), can_select
            )
            rows.append(
                (
                    requirement.table,
                    column,
                    can_use_schema,
                    can_select_col,
                    can_select,
                    can_insert,
                    can_update,
                    can_delete,
                )
            )
    return rows


def _make_fake_postgres_module(
    rows: list[tuple[object, ...]],
    *,
    calls: list[tuple[object, ...]] | None = None,
    schema_error: BaseException | None = None,
):
    recorded = calls if calls is not None else []

    class FakeCursor:
        def __init__(self, is_schema_query: bool) -> None:
            self._is_schema_query = is_schema_query

        async def fetchone(self):
            return (1,)

        async def fetchall(self):
            if self._is_schema_query:
                return list(rows)
            return []

    class FakeConnection:
        def __init__(self) -> None:
            self.closed = False

        async def execute(self, query, params=None):
            if params is None:
                recorded.append(("execute", query))
                return FakeCursor(is_schema_query=False)
            recorded.append(("execute", query, params))
            if schema_error is not None:
                raise schema_error
            return FakeCursor(is_schema_query=True)

        async def close(self) -> None:
            self.closed = True

    connections: list[FakeConnection] = []

    class FakeAsyncConnection:
        @staticmethod
        async def connect(url, **kwargs):
            recorded.append(("connect", url, kwargs))
            connection = FakeConnection()
            connections.append(connection)
            return connection

    return SimpleNamespace(AsyncConnection=FakeAsyncConnection), connections


def _ready_payload() -> dict:
    return {
        "name": "StudyLoop",
        "status": "ready",
        "code": "storage_ready",
        "checks": {
            "chroma": {
                "status": "ready",
                "required": True,
                "code": "chroma_ready",
            },
            "postgres": {
                "status": "not_configured",
                "required": False,
                "code": "postgres_not_configured",
            },
            "local_state": {
                "status": "ready",
                "required": True,
                "code": "local_state_ready",
            },
        },
    }


def _unready_payload() -> dict:
    payload = _ready_payload()
    payload["status"] = "unready"
    payload["code"] = "storage_unavailable"
    payload["checks"]["chroma"] = {
        "status": "unavailable",
        "required": True,
        "code": "chroma_unavailable",
    }
    return payload


class TestStorageReadinessChecker(unittest.IsolatedAsyncioTestCase):
    async def test_local_mode_requires_chroma_without_importing_postgres(self):
        chroma_probe = Mock()
        memory_probe = Mock()
        local_state_probe = Mock()
        postgres_probe = AsyncMock()
        checker = StorageReadinessChecker(
            chroma_probe=chroma_probe,
            learner_memory_probe=memory_probe,
            local_state_probe=local_state_probe,
            database_url_loader=lambda: None,
            postgres_probe=postgres_probe,
        )

        result = await checker.check()

        self.assertEqual(result, _ready_payload())
        chroma_probe.assert_called_once_with()
        memory_probe.assert_not_called()
        local_state_probe.assert_called_once_with()
        postgres_probe.assert_not_awaited()

    async def test_postgres_mode_checks_new_and_live_store_connections(self):
        calls = []

        async def postgres_probe(url, connect_timeout, statement_timeout):
            calls.append((url, connect_timeout, statement_timeout))

        memory_probe = Mock()
        local_state_probe = Mock()
        checker = StorageReadinessChecker(
            chroma_probe=Mock(),
            learner_memory_probe=memory_probe,
            local_state_probe=local_state_probe,
            database_url_loader=lambda: "postgresql://private@db/studyloop",
            postgres_probe=postgres_probe,
        )

        result = await checker.check()

        self.assertEqual(result["status"], "ready")
        self.assertEqual(
            result["checks"]["postgres"],
            {
                "status": "ready",
                "required": True,
                "code": "postgres_ready",
            },
        )
        self.assertEqual(
            calls,
            [("postgresql://private@db/studyloop", 2, 1_500)],
        )
        memory_probe.assert_called_once_with()
        local_state_probe.assert_not_called()

    async def test_existing_learner_store_failure_keeps_postgres_unready(self):
        secret = "postgresql://user:password@internal-db/studyloop"

        def memory_probe():
            raise RuntimeError(secret)

        async def postgres_probe(*_args):
            return None

        checker = StorageReadinessChecker(
            chroma_probe=Mock(),
            learner_memory_probe=memory_probe,
            database_url_loader=lambda: secret,
            postgres_probe=postgres_probe,
            cache_ttl_seconds=0,
        )

        with self.assertLogs(
            "services.storage_readiness", level="WARNING"
        ) as logs:
            result = await checker.check()

        serialized = json.dumps(result, ensure_ascii=False) + "\n".join(logs.output)
        self.assertEqual(result["status"], "unready")
        self.assertEqual(
            result["checks"]["postgres"]["code"],
            "postgres_unavailable",
        )
        self.assertNotIn(secret, serialized)
        self.assertIn("error_type=RuntimeError", serialized)

    async def test_chroma_failure_is_sanitized(self):
        secret = "D:/private/chroma/password.txt"

        def chroma_probe():
            raise OSError(secret)

        checker = StorageReadinessChecker(
            chroma_probe=chroma_probe,
            local_state_probe=Mock(),
            database_url_loader=lambda: None,
            cache_ttl_seconds=0,
        )

        with self.assertLogs(
            "services.storage_readiness", level="WARNING"
        ) as logs:
            result = await checker.check()

        serialized = json.dumps(result, ensure_ascii=False) + "\n".join(logs.output)
        self.assertEqual(result["status"], "unready")
        self.assertNotIn(secret, serialized)
        self.assertIn("component=chroma error_type=OSError", serialized)

    async def test_hung_chroma_probe_is_retained_instead_of_restarted(self):
        started = threading.Event()
        release = threading.Event()
        calls = 0
        calls_lock = threading.Lock()

        def chroma_probe():
            nonlocal calls
            with calls_lock:
                calls += 1
            started.set()
            release.wait(timeout=2)

        checker = StorageReadinessChecker(
            chroma_probe=chroma_probe,
            local_state_probe=Mock(),
            database_url_loader=lambda: None,
            chroma_timeout_seconds=0.01,
            cache_ttl_seconds=0,
        )
        try:
            first = await checker.check()
            self.assertTrue(started.is_set())
            results = [first]
            for _ in range(5):
                results.append(await checker.check())

            self.assertEqual(
                [result["status"] for result in results],
                ["unready"] * 6,
            )
            self.assertEqual(calls, 1)
            retained = checker._chroma._future
            self.assertIsNotNone(retained)
            self.assertEqual(len(retained._done_callbacks), 1)

            release.set()
            async def wait_until_worker_is_cleared():
                while checker._chroma._future is not None:
                    await asyncio.sleep(0)

            await asyncio.wait_for(
                wait_until_worker_is_cleared(), timeout=0.2
            )
            recovered = await checker.check()
            self.assertEqual(recovered["status"], "ready")
            self.assertEqual(calls, 2)
        finally:
            release.set()

    async def test_cached_payload_is_deep_copied(self):
        chroma_probe = Mock()
        checker = StorageReadinessChecker(
            chroma_probe=chroma_probe,
            local_state_probe=Mock(),
            database_url_loader=lambda: None,
            cache_ttl_seconds=60,
        )

        first = await checker.check()
        first["checks"]["chroma"]["code"] = "caller_mutation"
        second = await checker.check()

        self.assertEqual(second["checks"]["chroma"]["code"], "chroma_ready")
        chroma_probe.assert_called_once_with()

    async def test_local_state_failure_makes_local_mode_unready(self):
        secret = "D:/private/state.sqlite"

        def local_state_probe():
            raise sqlite3.OperationalError(secret)

        checker = StorageReadinessChecker(
            chroma_probe=Mock(),
            local_state_probe=local_state_probe,
            database_url_loader=lambda: None,
            cache_ttl_seconds=0,
        )

        with self.assertLogs(
            "services.storage_readiness", level="WARNING"
        ) as logs:
            result = await checker.check()

        serialized = json.dumps(result, ensure_ascii=False) + "\n".join(logs.output)
        self.assertEqual(result["status"], "unready")
        self.assertEqual(
            result["checks"]["local_state"]["code"],
            "local_state_unavailable",
        )
        self.assertNotIn(secret, serialized)

    async def test_postgres_internal_budget_cancels_a_hung_probe(self):
        cancelled = asyncio.Event()
        calls = 0

        async def postgres_probe(*_args):
            nonlocal calls
            calls += 1
            if calls == 1:
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()

        checker = StorageReadinessChecker(
            chroma_probe=Mock(),
            learner_memory_probe=Mock(),
            local_state_probe=Mock(),
            database_url_loader=lambda: "postgresql://private@db/studyloop",
            postgres_probe=postgres_probe,
            postgres_timeout_seconds=0.01,
            cache_ttl_seconds=0,
        )

        result = await asyncio.wait_for(checker.check(), timeout=0.2)

        self.assertEqual(result["status"], "unready")
        await asyncio.wait_for(cancelled.wait(), timeout=0.2)
        recovered = await asyncio.wait_for(checker.check(), timeout=0.2)
        self.assertEqual(recovered["status"], "ready")
        self.assertEqual(calls, 2)

    async def test_postgres_cancel_cleanup_cannot_exceed_http_budget(self):
        cancel_seen = asyncio.Event()
        cleanup_release = asyncio.Event()
        calls = 0

        async def postgres_probe(*_args):
            nonlocal calls
            calls += 1
            if calls == 1:
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancel_seen.set()
                    await cleanup_release.wait()
                    raise

        checker = StorageReadinessChecker(
            chroma_probe=Mock(),
            learner_memory_probe=Mock(),
            local_state_probe=Mock(),
            database_url_loader=lambda: "postgresql://private@db/studyloop",
            postgres_probe=postgres_probe,
            postgres_timeout_seconds=0.01,
            cache_ttl_seconds=0,
        )

        first = await asyncio.wait_for(checker.check(), timeout=0.2)
        self.assertEqual(first["status"], "unready")
        await asyncio.wait_for(cancel_seen.wait(), timeout=0.2)

        second = await asyncio.wait_for(checker.check(), timeout=0.2)
        self.assertEqual(second["status"], "unready")
        self.assertEqual(calls, 1)

        pending_task = checker._loop_state().postgres._task
        self.assertIsNotNone(pending_task)
        cleanup_release.set()
        await asyncio.wait_for(asyncio.shield(pending_task), timeout=0.2)
        await asyncio.sleep(0)

        recovered = await asyncio.wait_for(checker.check(), timeout=0.2)
        self.assertEqual(recovered["status"], "ready")
        self.assertEqual(calls, 2)

    async def test_caller_cancellation_retains_one_sync_worker(self):
        started = threading.Event()
        release = threading.Event()
        calls = 0

        def chroma_probe():
            nonlocal calls
            calls += 1
            started.set()
            release.wait(timeout=2)

        checker = StorageReadinessChecker(
            chroma_probe=chroma_probe,
            local_state_probe=Mock(),
            database_url_loader=lambda: None,
            chroma_timeout_seconds=1,
            cache_ttl_seconds=0,
        )
        first = asyncio.create_task(checker.check())
        try:
            while not started.is_set():
                await asyncio.sleep(0)
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first

            second = asyncio.create_task(checker.check())
            await asyncio.sleep(0.02)
            self.assertEqual(calls, 1)
            release.set()
            result = await asyncio.wait_for(second, timeout=0.2)
            self.assertEqual(result["status"], "ready")
        finally:
            release.set()

    async def test_postgres_probe_uses_driver_timeouts_and_closes(self):
        calls = []

        class FakeCursor:
            async def fetchone(self):
                return (1,)

            async def fetchall(self):
                return _all_schema_catalog_rows()

        class FakeConnection:
            def __init__(self):
                self.closed = False

            async def execute(self, query, params=None):
                if params is None:
                    calls.append(("execute", query))
                else:
                    calls.append(("execute", query, params))
                return FakeCursor()

            async def close(self):
                self.closed = True

        connection = FakeConnection()

        class FakeAsyncConnection:
            @staticmethod
            async def connect(url, **kwargs):
                calls.append(("connect", url, kwargs))
                return connection

        fake_psycopg = SimpleNamespace(AsyncConnection=FakeAsyncConnection)
        with (
            patch.dict(os.environ, {"PGOPTIONS": ""}),
            patch("psycopg.AsyncConnection", fake_psycopg.AsyncConnection),
        ):
            await _probe_postgres_connection(
                "postgresql://private@db/studyloop",
                connect_timeout_seconds=2,
                statement_timeout_ms=1_500,
            )

        self.assertEqual(
            calls[0],
            (
                "connect",
                "postgresql://private@db/studyloop",
                {
                    "autocommit": True,
                    "connect_timeout": 2,
                    "options": "-c statement_timeout=1500ms",
                },
            ),
        )
        self.assertEqual(calls[1], ("execute", "SELECT 1"))
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[2][0], "execute")
        self.assertEqual(calls[2][1], POSTGRES_SCHEMA_INSPECTION_SQL)
        self.assertEqual(
            calls[2][2],
            ([requirement.table for requirement in REQUIRED_POSTGRES_TABLES],),
        )
        self.assertTrue(connection.closed)

    async def test_postgres_probe_fails_when_any_required_table_is_missing(self):
        expected_tables = {
            "studyloop_idempotency_receipts",
            "studyloop_learning_paths",
            "studyloop_learning_paths_stage_completions",
            "studyloop_quiz_sessions",
            "studyloop_adaptive_sessions",
            "studyloop_autonomous_sessions",
            "studyloop_chat_conversations",
            "studyloop_chat_turns",
            "studyloop_chat_turn_anchors",
            "studyloop_chat_turn_receipts",
            "studyloop_chat_summary_checkpoints",
        }
        self.assertEqual(
            {req.table for req in REQUIRED_POSTGRES_TABLES},
            expected_tables,
        )

        secret_url = "postgresql://learner:super-secret@internal-pg/studyloop"
        for missing_table in sorted(expected_tables):
            with self.subTest(missing_table=missing_table):
                rows = _all_schema_catalog_rows(exclude_tables={missing_table})
                fake_psycopg, connections = _make_fake_postgres_module(rows)
                with patch("psycopg.AsyncConnection", fake_psycopg.AsyncConnection):
                    with self.assertRaises(PostgresSchemaUnavailableError) as raised:
                        await _probe_postgres_connection(
                            secret_url,
                            connect_timeout_seconds=2,
                            statement_timeout_ms=1_500,
                        )
                self.assertEqual(raised.exception.reason, "missing_table")
                self.assertNotIn(missing_table, str(raised.exception))
                self.assertNotIn(secret_url, str(raised.exception))
                self.assertEqual(len(connections), 1)
                self.assertTrue(connections[0].closed)

    async def test_postgres_probe_fails_when_required_column_is_missing(self):
        sample_columns = (
            ("studyloop_idempotency_receipts", "recovery_token"),
            ("studyloop_learning_paths", "immutable_hash"),
            ("studyloop_learning_paths_stage_completions", "grading_report_hash"),
            ("studyloop_quiz_sessions", "claim_expires_at"),
            ("studyloop_adaptive_sessions", "revision"),
            ("studyloop_autonomous_sessions", "subject_id"),
            ("studyloop_chat_conversations", "pending_expires_at"),
            ("studyloop_chat_turns", "assistant_message"),
            ("studyloop_chat_turn_anchors", "chain_digest"),
            ("studyloop_chat_turn_receipts", "request_digest"),
            ("studyloop_chat_summary_checkpoints", "raw_prefix_digest"),
        )
        for table, column in sample_columns:
            with self.subTest(table=table, column=column):
                rows = _all_schema_catalog_rows(exclude_columns={table: {column}})
                with self.assertRaises(PostgresSchemaUnavailableError) as raised:
                    validate_postgres_schema_rows(rows)
                self.assertEqual(raised.exception.reason, "missing_column")
                self.assertNotIn(table, str(raised.exception))
                self.assertNotIn(column, str(raised.exception))

    async def test_postgres_probe_validates_schema_column_and_table_privileges(self):
        privilege_cases = (
            (
                "missing_schema_usage",
                {"privilege_overrides": {"studyloop_quiz_sessions": {"USAGE": False}}},
            ),
            (
                "missing_column_select",
                {
                    "column_select_overrides": {
                        ("studyloop_idempotency_receipts", "owner_token"): False
                    }
                },
            ),
            (
                "missing_insert",
                {"privilege_overrides": {"studyloop_chat_turns": {"INSERT": False}}},
            ),
            (
                "missing_update_for_select_for_update",
                {"privilege_overrides": {"studyloop_learning_paths": {"UPDATE": False}}},
            ),
            (
                "missing_delete",
                {
                    "privilege_overrides": {
                        "studyloop_chat_turn_receipts": {"DELETE": False}
                    }
                },
            ),
        )
        for label, kwargs in privilege_cases:
            with self.subTest(case=label):
                rows = _all_schema_catalog_rows(**kwargs)
                with self.assertRaises(PostgresSchemaUnavailableError) as raised:
                    validate_postgres_schema_rows(rows)
                self.assertEqual(raised.exception.reason, "missing_privilege")

        # Append-only tables must succeed without unnecessary UPDATE/DELETE grants.
        minimal_append_only_rows = _all_schema_catalog_rows(
            privilege_overrides={
                "studyloop_learning_paths_stage_completions": {
                    "UPDATE": False,
                    "DELETE": False,
                },
                "studyloop_chat_turns": {
                    "UPDATE": False,
                    "DELETE": False,
                },
            }
        )
        validate_postgres_schema_rows(minimal_append_only_rows)

    async def test_postgres_probe_is_read_only_and_never_runs_store_ddl(self):
        normalized_sql = " ".join(POSTGRES_SCHEMA_INSPECTION_SQL.split()).upper()
        self.assertTrue(normalized_sql.startswith("SELECT "))
        # Strip single-quoted privilege literals ('INSERT', 'UPDATE', 'DELETE')
        # before verifying the statement contains no DDL or DML keywords.
        sql_without_literals = re.sub(r"'[^']*'", "''", normalized_sql)
        self.assertNotIn(";", sql_without_literals)
        for forbidden in (
            r"\bCREATE\b",
            r"\bALTER\b",
            r"\bDROP\b",
            r"\bINSERT\b",
            r"\bUPDATE\b",
            r"\bDELETE\b",
            r"\bTRUNCATE\b",
            r"\bLOCK\b",
        ):
            self.assertIsNone(re.search(forbidden, sql_without_literals))

        import routers.autonomous as autonomous_router
        import services.adaptive_sessions as adaptive_module
        import services.chat_history as chat_history_module
        import services.idempotency as idempotency_module
        import services.learning_path_store as learning_path_module
        import services.quiz_sessions as quiz_module

        secret_url = "postgresql://probe_user:secret_pass@db-internal/studyloop"
        fake_psycopg, _ = _make_fake_postgres_module([])
        checker = StorageReadinessChecker(
            chroma_probe=Mock(),
            learner_memory_probe=Mock(),
            database_url_loader=lambda: secret_url,
            cache_ttl_seconds=0,
        )

        with (
            patch("psycopg.AsyncConnection", fake_psycopg.AsyncConnection),
            patch.object(
                idempotency_module.request_idempotency, "_ensure_schema"
            ) as idem_ddl,
            patch.object(
                learning_path_module.learning_path_store, "_ensure_schema"
            ) as path_ddl,
            patch.object(quiz_module.quiz_sessions, "_ensure_schema") as quiz_ddl,
            patch.object(
                adaptive_module.adaptive_sessions, "_ensure_schema"
            ) as adaptive_ddl,
            patch.object(
                autonomous_router.autonomous_sessions, "_ensure_schema"
            ) as auto_ddl,
            patch.object(
                chat_history_module.chat_history_store, "_ensure_schema"
            ) as chat_ddl,
            self.assertLogs("services.storage_readiness", level="WARNING") as logs,
        ):
            result = await checker.check()

        self.assertEqual(result["status"], "unready")
        self.assertEqual(result["checks"]["postgres"]["code"], "postgres_unavailable")
        for mock_ddl in (idem_ddl, path_ddl, quiz_ddl, adaptive_ddl, auto_ddl, chat_ddl):
            mock_ddl.assert_not_called()
        serialized = json.dumps(result, ensure_ascii=False) + "\n".join(logs.output)
        self.assertNotIn(secret_url, serialized)
        self.assertNotIn("secret_pass", serialized)
        self.assertNotIn("studyloop_", serialized)
        self.assertIn("error_type=PostgresSchemaUnavailableError", serialized)

    async def test_postgres_probe_preserves_existing_dsn_options(self):
        calls = []
        fake_psycopg, connections = _make_fake_postgres_module(
            _all_schema_catalog_rows(), calls=calls
        )
        fake_conninfo = types.ModuleType("psycopg.conninfo")
        fake_conninfo.conninfo_to_dict = Mock(
            return_value={"options": "-csearch_path=tenant_schema"}
        )

        with (
            patch.dict(os.environ, {"PGOPTIONS": "-csearch_path=ignored_env"}),
            patch.dict(
                sys.modules,
                {"psycopg": fake_psycopg, "psycopg.conninfo": fake_conninfo},
            ),
        ):
            await _probe_postgres_connection(
                "postgresql://private@db/studyloop?options=-csearch_path%3Dtenant_schema",
                connect_timeout_seconds=2,
                statement_timeout_ms=1_500,
            )

        self.assertEqual(
            calls[0][2]["options"],
            "-csearch_path=tenant_schema -c statement_timeout=1500ms",
        )
        self.assertTrue(connections[0].closed)

    async def test_postgres_driver_error_details_are_never_logged_or_returned(self):
        secret_detail = (
            "permission denied for table studyloop_quiz_sessions "
            "postgresql://admin:top-secret@pg-prod.internal:5432/studyloop"
        )
        fake_psycopg, connections = _make_fake_postgres_module(
            [], schema_error=RuntimeError(secret_detail)
        )
        checker = StorageReadinessChecker(
            chroma_probe=Mock(),
            learner_memory_probe=Mock(),
            database_url_loader=lambda: "postgresql://admin:top-secret@pg-prod.internal:5432/studyloop",
            cache_ttl_seconds=0,
        )

        with (
            patch("psycopg.AsyncConnection", fake_psycopg.AsyncConnection),
            self.assertLogs("services.storage_readiness", level="WARNING") as logs,
        ):
            result = await checker.check()

        serialized = json.dumps(result, ensure_ascii=False) + "\n".join(logs.output)
        self.assertEqual(result["status"], "unready")
        self.assertEqual(result["checks"]["postgres"]["code"], "postgres_unavailable")
        self.assertNotIn("top-secret", serialized)
        self.assertNotIn("pg-prod.internal", serialized)
        self.assertNotIn("studyloop_quiz_sessions", serialized)
        self.assertIn("component=postgres error_type=RuntimeError", serialized)
        self.assertTrue(connections[0].closed)

    async def test_postgres_singleflight_bounds_concurrent_readiness_checks(self):
        entered = asyncio.Event()
        release = asyncio.Event()
        calls = 0

        async def slow_postgres_probe(*_args):
            nonlocal calls
            calls += 1
            entered.set()
            await release.wait()

        checker = StorageReadinessChecker(
            chroma_probe=Mock(),
            learner_memory_probe=Mock(),
            database_url_loader=lambda: "postgresql://private@db/studyloop",
            postgres_probe=slow_postgres_probe,
            postgres_timeout_seconds=1.0,
            cache_ttl_seconds=60.0,
        )

        first = asyncio.create_task(checker.check())
        await asyncio.wait_for(entered.wait(), timeout=0.2)
        second = asyncio.create_task(checker.check())
        third = asyncio.create_task(checker.check())
        await asyncio.sleep(0.01)
        self.assertEqual(calls, 1)

        release.set()
        results = await asyncio.wait_for(
            asyncio.gather(first, second, third), timeout=0.5
        )
        self.assertEqual([item["status"] for item in results], ["ready", "ready", "ready"])
        self.assertEqual(calls, 1)


class TestStorageReadinessSyncBoundaries(unittest.TestCase):
    def test_top_level_singleflight_is_scoped_to_each_event_loop(self):
        checker = StorageReadinessChecker(
            chroma_probe=Mock(),
            local_state_probe=Mock(),
            database_url_loader=lambda: None,
            cache_ttl_seconds=0,
        )

        async def two_checks():
            results = await asyncio.gather(checker.check(), checker.check())
            self.assertEqual([item["status"] for item in results], ["ready", "ready"])

        asyncio.run(two_checks())
        asyncio.run(two_checks())
        self.assertEqual(len(checker._loop_states), 1)

    def test_retained_chroma_worker_can_cross_event_loops(self):
        started = threading.Event()
        release = threading.Event()
        calls = 0

        def chroma_probe():
            nonlocal calls
            calls += 1
            started.set()
            release.wait(timeout=2)

        checker = StorageReadinessChecker(
            chroma_probe=chroma_probe,
            local_state_probe=Mock(),
            database_url_loader=lambda: None,
            chroma_timeout_seconds=0.01,
            cache_ttl_seconds=0,
        )
        try:
            first = asyncio.run(checker.check())
            second = asyncio.run(checker.check())

            self.assertTrue(started.is_set())
            self.assertEqual(first["status"], "unready")
            self.assertEqual(second["status"], "unready")
            self.assertEqual(calls, 1)
        finally:
            release.set()

    def test_local_state_probe_rejects_an_unopenable_sqlite_parent(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            blocker = Path(directory) / "not-a-directory"
            blocker.write_text("occupied", encoding="utf-8")
            invalid_db = blocker / "state.sqlite3"
            snapshot = Path(directory) / "memory.json"

            with self.assertRaises((OSError, sqlite3.Error)):
                _probe_local_state_paths((invalid_db,), snapshot)

    def test_local_state_probe_opens_sqlite_and_cleans_snapshot_probe(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "nested" / "state.sqlite3"
            snapshot = root / "memory" / "snapshot.json"

            _probe_local_state_paths((database,), snapshot)

            self.assertTrue(database.is_file())
            connection = sqlite3.connect(database)
            try:
                leftover = connection.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE name LIKE 'studyloop_readiness_%'"
                ).fetchall()
            finally:
                connection.close()
            self.assertEqual(leftover, [])
            self.assertEqual(
                list(snapshot.parent.glob(".studyloop-ready-*")), []
            )

    def test_local_state_probe_rejects_read_only_sqlite_database(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "state.sqlite3"
            snapshot = root / "memory.json"
            connection = sqlite3.connect(database)
            try:
                connection.execute("CREATE TABLE durable_state (value INTEGER)")
                connection.commit()
            finally:
                connection.close()
            database.chmod(stat.S_IREAD)
            try:
                with self.assertRaises(sqlite3.Error):
                    _probe_local_state_paths((database,), snapshot)
            finally:
                database.chmod(stat.S_IREAD | stat.S_IWRITE)

    def test_local_state_probe_rejects_snapshot_sqlite_path_collision(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "shared-state"

            with self.assertRaisesRegex(RuntimeError, "conflicts"):
                _probe_local_state_paths((state_path,), state_path)

    def test_local_state_probe_rejects_read_only_existing_snapshot(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "state.sqlite3"
            snapshot = root / "memory.json"
            snapshot.write_text("{}", encoding="utf-8")
            snapshot.chmod(stat.S_IREAD)
            try:
                if os.access(snapshot, os.W_OK):
                    self.skipTest("platform can still write a read-only file")
                with self.assertRaises(PermissionError):
                    _probe_local_state_paths((database,), snapshot)
            finally:
                snapshot.chmod(stat.S_IREAD | stat.S_IWRITE)

    def test_local_state_paths_follow_live_feature_overrides(self):
        import tempfile

        import routers.autonomous as autonomous_router
        import services.adaptive_sessions as adaptive_module
        import services.chat_history as chat_history_module
        import services.idempotency as idempotency_module
        import services.learning_path_store as learning_path_module
        import services.memory_persist as memory_persist
        import services.quiz_sessions as quiz_module

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected = {
                root / "receipt.sqlite3",
                root / "path.sqlite3",
                root / "quiz.sqlite3",
                root / "adaptive.sqlite3",
                root / "autonomous.sqlite3",
                root / "chat.sqlite3",
            }
            with (
                patch.object(
                    idempotency_module.request_idempotency,
                    "_sqlite_path",
                    str(root / "receipt.sqlite3"),
                ),
                patch.object(
                    learning_path_module.learning_path_store,
                    "_sqlite_path",
                    str(root / "path.sqlite3"),
                ),
                patch.object(
                    quiz_module.quiz_sessions,
                    "_sqlite_path",
                    str(root / "quiz.sqlite3"),
                ),
                patch.object(
                    adaptive_module.adaptive_sessions,
                    "_sqlite_path",
                    str(root / "adaptive.sqlite3"),
                ),
                patch.object(
                    autonomous_router.autonomous_sessions,
                    "_sqlite_path",
                    str(root / "autonomous.sqlite3"),
                ),
                patch.object(
                    chat_history_module.chat_history_store,
                    "_sqlite_path",
                    str(root / "chat.sqlite3"),
                ),
                patch.object(
                    memory_persist,
                    "snapshot_path",
                    return_value=str(root / "memory.json"),
                ),
            ):
                sqlite_paths, snapshot = _selected_local_state_paths()

        self.assertEqual(set(sqlite_paths), expected)
        self.assertEqual(snapshot, root / "memory.json")


class TestStorageReadinessApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app, raise_server_exceptions=False)

    def test_ready_and_unready_use_one_stable_response_shape(self):
        checker = SimpleNamespace(
            check=AsyncMock(side_effect=[_ready_payload(), _unready_payload()])
        )
        provider_checker = SimpleNamespace(check=AsyncMock())

        with (
            patch.object(health_router, "storage_readiness_checker", checker),
            patch.object(health_router, "provider_health_checker", provider_checker),
        ):
            ready = self.client.get("/health/ready")
            unready = self.client.get("/health/ready")

        self.assertEqual(ready.status_code, 200)
        self.assertEqual(ready.json(), _ready_payload())
        self.assertEqual(unready.status_code, 503)
        self.assertEqual(unready.json(), _unready_payload())
        self.assertRegex(ready.headers["X-Request-ID"], r"^req_[0-9a-f]{32}$")
        provider_checker.check.assert_not_awaited()

    def test_liveness_does_not_invoke_storage_checker(self):
        checker = SimpleNamespace(check=AsyncMock())
        with patch.object(health_router, "storage_readiness_checker", checker):
            response = self.client.get("/health/live")

        self.assertEqual(response.status_code, 200)
        checker.check.assert_not_awaited()

    def test_liveness_stays_ok_when_postgres_readiness_is_unavailable(self):
        pg_unready = {
            "name": "StudyLoop",
            "status": "unready",
            "code": "storage_unavailable",
            "checks": {
                "chroma": {
                    "status": "ready",
                    "required": True,
                    "code": "chroma_ready",
                },
                "postgres": {
                    "status": "unavailable",
                    "required": True,
                    "code": "postgres_unavailable",
                },
                "local_state": {
                    "status": "not_configured",
                    "required": False,
                    "code": "local_state_not_configured",
                },
            },
        }
        checker = SimpleNamespace(check=AsyncMock(return_value=pg_unready))
        with patch.object(health_router, "storage_readiness_checker", checker):
            ready = self.client.get("/health/ready")
            live = self.client.get("/health/live")

        self.assertEqual(ready.status_code, 503)
        self.assertEqual(ready.json()["checks"]["postgres"]["code"], "postgres_unavailable")
        self.assertEqual(live.status_code, 200)
        self.assertEqual(live.json()["status"], "ok")
        checker.check.assert_awaited_once_with()

    def test_openapi_declares_readiness_200_and_503_envelopes(self):
        operation = app.openapi()["paths"]["/health/ready"]["get"]

        self.assertIn("200", operation["responses"])
        self.assertIn("503", operation["responses"])
        success_schema = operation["responses"]["200"]["content"][
            "application/json"
        ]["schema"]
        failure_schema = operation["responses"]["503"]["content"][
            "application/json"
        ]["schema"]
        self.assertEqual(success_schema, failure_schema)

    def test_vectorstore_probe_reads_catalog_without_creating_collection(self):
        client = Mock()
        with patch.object(vectorstore, "chromadb_client", client):
            vectorstore.probe_vectorstore_readiness()

        client.count_collections.assert_called_once_with()
        client.create_collection.assert_not_called()

    def test_learner_memory_probe_reads_current_store(self):
        current_store = Mock()
        current_store.search.return_value = []
        with patch.object(memory, "store", current_store):
            memory.probe_learner_memory_readiness()

        current_store.search.assert_called_once_with(
            ("system", "readiness", "probe"), limit=1
        )


class TestPostgresSchemaInitialization(unittest.TestCase):
    def test_local_mode_skips_postgres_schema_initialization(self):
        store = SimpleNamespace(_ensure_schema=Mock())

        initialized = initialize_postgres_schemas(
            database_url_loader=lambda: None,
            stores=(PostgresStoreTarget("idempotency", store),),
        )

        self.assertFalse(initialized)
        store._ensure_schema.assert_not_called()

    def test_postgres_mode_initializes_every_store_once_and_passes_chat_connection(self):
        events: list[str] = []

        class FakeStore:
            def __init__(self, name: str) -> None:
                self.name = name
                self._database_url = "postgresql://private@db/studyloop"
                self._schema_ready = False
                self.calls = 0

            def _ensure_schema(self) -> None:
                if self._schema_ready:
                    return
                self.calls += 1
                events.append(self.name)
                self._schema_ready = True

        class FakeChatConnection:
            def __init__(self) -> None:
                self.closed = False

            def close(self) -> None:
                self.closed = True
                events.append("chat_conn_close")

        class FakeChatStore:
            def __init__(self) -> None:
                self._database_url = "postgresql://private@db/studyloop"
                self._schema_ready = False
                self.connect_calls = 0
                self.ensure_calls = 0
                self.connections: list[FakeChatConnection] = []

            def _connect(self) -> FakeChatConnection:
                self.connect_calls += 1
                events.append("chat_connect")
                conn = FakeChatConnection()
                self.connections.append(conn)
                return conn

            def _ensure_schema(self, conn) -> None:
                self.ensure_calls += 1
                self.seen_conn = conn
                events.append("chat_ensure")
                self._schema_ready = True

        idem = FakeStore("idempotency")
        path = FakeStore("learning_path")
        quiz = FakeStore("quiz_sessions")
        adaptive = FakeStore("adaptive_sessions")
        auto = FakeStore("autonomous_sessions")
        chat = FakeChatStore()
        targets = (
            PostgresStoreTarget("idempotency", idem),
            PostgresStoreTarget("learning_path", path),
            PostgresStoreTarget("quiz_sessions", quiz),
            PostgresStoreTarget("adaptive_sessions", adaptive),
            PostgresStoreTarget("autonomous_sessions", auto),
            PostgresStoreTarget("chat_history", chat, needs_connection=True),
        )

        first = initialize_postgres_schemas(
            database_url_loader=lambda: "postgresql://private@db/studyloop",
            stores=targets,
        )
        second = initialize_postgres_schemas(
            database_url_loader=lambda: "postgresql://private@db/studyloop",
            stores=targets,
        )

        self.assertTrue(first)
        self.assertTrue(second)
        self.assertEqual(
            events,
            [
                "idempotency",
                "learning_path",
                "quiz_sessions",
                "adaptive_sessions",
                "autonomous_sessions",
                "chat_connect",
                "chat_ensure",
                "chat_conn_close",
            ],
        )
        self.assertEqual(chat.connect_calls, 1)
        self.assertEqual(chat.ensure_calls, 1)
        self.assertIs(chat.seen_conn, chat.connections[0])
        self.assertTrue(chat.connections[0].closed)

    def test_chat_schema_failure_closes_connection_and_redacts_error_and_logs(self):
        secret = "permission denied for schema public postgresql://u:pw@pg-host/studyloop"

        class FakeConn:
            def __init__(self) -> None:
                self.closed = False

            def close(self) -> None:
                self.closed = True

        conn = FakeConn()

        class FailingChatStore:
            _database_url = "postgresql://u:pw@pg-host/studyloop"
            _schema_ready = False

            def _connect(self):
                return conn

            def _ensure_schema(self, _conn):
                raise PermissionError(secret)

        with self.assertLogs("services.postgres_readiness", level="ERROR") as logs:
            with self.assertRaises(PostgresSchemaInitializationError) as raised:
                initialize_postgres_schemas(
                    database_url_loader=lambda: "postgresql://u:pw@pg-host/studyloop",
                    stores=(
                        PostgresStoreTarget(
                            "chat_history",
                            FailingChatStore(),
                            needs_connection=True,
                        ),
                    ),
                )

        self.assertTrue(conn.closed)
        self.assertEqual(raised.exception.component, "chat_history")
        self.assertEqual(raised.exception.error_type, "PermissionError")
        self.assertIsNone(raised.exception.__cause__)
        combined = str(raised.exception) + "\n" + "\n".join(logs.output)
        self.assertNotIn("pw@pg-host", combined)
        self.assertNotIn("permission denied for schema public", combined)
        self.assertIn("component=chat_history error_type=PermissionError", "\n".join(logs.output))

    def test_postgres_init_rejects_store_still_configured_for_sqlite(self):
        sqlite_store = SimpleNamespace(
            _database_url=None,
            _schema_ready=False,
            _ensure_schema=Mock(),
        )

        with self.assertLogs("services.postgres_readiness", level="ERROR") as logs:
            with self.assertRaises(PostgresSchemaInitializationError) as raised:
                initialize_postgres_schemas(
                    database_url_loader=lambda: "postgresql://u:pw@pg-host/studyloop",
                    stores=(PostgresStoreTarget("quiz_sessions", sqlite_store),),
                )

        sqlite_store._ensure_schema.assert_not_called()
        self.assertEqual(raised.exception.component, "quiz_sessions")
        self.assertNotIn("pw@pg-host", "\n".join(logs.output))


@unittest.skipUnless(
    bool(os.getenv("STUDYLOOP_TEMP_POSTGRES_URL", "").strip()),
    "set STUDYLOOP_TEMP_POSTGRES_URL to an empty temporary PostgreSQL database to run live PG readiness checks",
)
class TestPostgresTempDatabaseReadiness(unittest.IsolatedAsyncioTestCase):
    """Opt-in verification against a caller-supplied disposable PostgreSQL database.

    Never reads .env or DATABASE_URL and refuses to touch a database that
    already contains any StudyLoop tables.
    """

    def _temp_url(self) -> str:
        return os.environ["STUDYLOOP_TEMP_POSTGRES_URL"].strip()

    @staticmethod
    def _build_fresh_stores(database_url: str) -> tuple[PostgresStoreTarget, ...]:
        from services.adaptive_sessions import AdaptiveSessionStore
        from services.autonomous_sessions import AutonomousSessionStore
        from services.chat_history import ChatHistoryStore
        from services.idempotency import IdempotencyStore
        from services.learning_path_store import LearningPathStore
        from services.quiz_sessions import QuizSessionStore

        return (
            PostgresStoreTarget("idempotency", IdempotencyStore(database_url=database_url)),
            PostgresStoreTarget("learning_path", LearningPathStore(database_url=database_url)),
            PostgresStoreTarget("quiz_sessions", QuizSessionStore(database_url=database_url)),
            PostgresStoreTarget("adaptive_sessions", AdaptiveSessionStore(database_url=database_url)),
            PostgresStoreTarget("autonomous_sessions", AutonomousSessionStore(database_url=database_url)),
            PostgresStoreTarget(
                "chat_history",
                ChatHistoryStore(database_url=database_url),
                needs_connection=True,
            ),
        )

    @staticmethod
    def _existing_studyloop_tables(conn) -> list[str]:
        rows = conn.execute(
            """
            SELECT c.relname::text
            FROM pg_catalog.pg_class AS c
            WHERE c.relname::text = ANY(%s::text[])
              AND c.relkind IN ('r', 'p')
              AND pg_catalog.pg_table_is_visible(c.oid)
            """,
            ([req.table for req in REQUIRED_POSTGRES_TABLES],),
        ).fetchall()
        return [str(row[0]) for row in rows]

    @staticmethod
    def _drop_studyloop_tables(conn) -> None:
        from psycopg import sql

        for req in REQUIRED_POSTGRES_TABLES:
            conn.execute(
                sql.SQL("DROP TABLE IF EXISTS {} CASCADE").format(
                    sql.Identifier(req.table)
                )
            )

    async def test_cold_start_missing_table_column_and_privileges_on_temp_postgres(self):
        import psycopg
        from psycopg import sql
        from psycopg.conninfo import make_conninfo

        url = self._temp_url()
        with psycopg.connect(url, autocommit=True) as admin_conn:
            if self._existing_studyloop_tables(admin_conn):
                self.fail(
                    "STUDYLOOP_TEMP_POSTGRES_URL must point to an empty temporary database"
                )

            temp_role: str | None = None
            db_name = str(admin_conn.execute("SELECT current_database()").fetchone()[0])
            try:
                checker = StorageReadinessChecker(
                    chroma_probe=Mock(),
                    learner_memory_probe=Mock(),
                    database_url_loader=lambda: url,
                    cache_ttl_seconds=0,
                )

                # 1. Empty DB must report unready and stay read-only (no tables created).
                before_init = await checker.check()
                self.assertEqual(before_init["status"], "unready")
                self.assertEqual(
                    before_init["checks"]["postgres"]["code"],
                    "postgres_unavailable",
                )
                self.assertEqual(self._existing_studyloop_tables(admin_conn), [])

                # 2. Optional restricted-role check when admin can create a disposable role.
                candidate_role = f"studyloop_r8_{uuid.uuid4().hex[:12]}"
                candidate_password = secrets.token_hex(16)
                role_url: str | None = None
                role_usable = False
                can_create_on_public = True
                try:
                    admin_conn.execute(
                        sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
                            sql.Identifier(candidate_role),
                            sql.Literal(candidate_password),
                        )
                    )
                    temp_role = candidate_role
                    admin_conn.execute(
                        sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(
                            sql.Identifier(db_name),
                            sql.Identifier(temp_role),
                        )
                    )
                    role_url = make_conninfo(
                        url, user=temp_role, password=candidate_password
                    )
                    can_create_on_public = bool(
                        admin_conn.execute(
                            "SELECT pg_catalog.has_schema_privilege(%s, 'public', 'CREATE')",
                            (temp_role,),
                        ).fetchone()[0]
                    )
                    role_usable = True
                except psycopg.errors.InsufficientPrivilege:
                    role_usable = False

                if role_usable and role_url is not None and not can_create_on_public:
                    with self.assertRaises(PostgresSchemaInitializationError):
                        initialize_postgres_schemas(
                            database_url_loader=lambda target=role_url: target,
                            stores=self._build_fresh_stores(role_url),
                        )
                    no_ddl_checker = StorageReadinessChecker(
                        chroma_probe=Mock(),
                        learner_memory_probe=Mock(),
                        database_url_loader=lambda target=role_url: target,
                        cache_ttl_seconds=0,
                    )
                    no_ddl_status = await no_ddl_checker.check()
                    self.assertEqual(no_ddl_status["status"], "unready")

                # 3. Cold-start initialization creates all required business tables once.
                stores = self._build_fresh_stores(url)
                self.assertTrue(
                    initialize_postgres_schemas(
                        database_url_loader=lambda: url,
                        stores=stores,
                    )
                )
                self.assertTrue(
                    initialize_postgres_schemas(
                        database_url_loader=lambda: url,
                        stores=stores,
                    )
                )
                after_init = await checker.check()
                self.assertEqual(after_init["status"], "ready")
                self.assertEqual(
                    after_init["checks"]["postgres"]["code"],
                    "postgres_ready",
                )

                # 4. Restricted role: missing privileges & SELECT-only fail; required grants pass.
                if role_usable and temp_role is not None and role_url is not None:
                    role_checker = StorageReadinessChecker(
                        chroma_probe=Mock(),
                        learner_memory_probe=Mock(),
                        database_url_loader=lambda target=role_url: target,
                        cache_ttl_seconds=0,
                    )
                    self.assertEqual((await role_checker.check())["status"], "unready")

                    admin_conn.execute(
                        sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(
                            sql.Identifier(temp_role)
                        )
                    )
                    for req in REQUIRED_POSTGRES_TABLES:
                        admin_conn.execute(
                            sql.SQL("GRANT SELECT ON TABLE {} TO {}").format(
                                sql.Identifier(req.table),
                                sql.Identifier(temp_role),
                            )
                        )
                    self.assertEqual((await role_checker.check())["status"], "unready")

                    for req in REQUIRED_POSTGRES_TABLES:
                        grants = sql.SQL(", ").join(
                            sql.SQL(privilege) for privilege in sorted(req.privileges)
                        )
                        admin_conn.execute(
                            sql.SQL("GRANT {} ON TABLE {} TO {}").format(
                                grants,
                                sql.Identifier(req.table),
                                sql.Identifier(temp_role),
                            )
                        )
                    self.assertEqual((await role_checker.check())["status"], "ready")

                # 5. Dropping a required table makes readiness report unready.
                admin_conn.execute("DROP TABLE studyloop_chat_turn_anchors")
                missing_table_status = await checker.check()
                self.assertEqual(missing_table_status["status"], "unready")

                # Re-creating the missing table restores readiness.
                rebuilt = self._build_fresh_stores(url)
                initialize_postgres_schemas(
                    database_url_loader=lambda: url,
                    stores=rebuilt,
                )
                self.assertEqual((await checker.check())["status"], "ready")

                # 6. Dropping a required column makes readiness report unready.
                admin_conn.execute(
                    "ALTER TABLE studyloop_idempotency_receipts DROP COLUMN recovery_token"
                )
                missing_col_status = await checker.check()
                self.assertEqual(missing_col_status["status"], "unready")
            finally:
                self._drop_studyloop_tables(admin_conn)
                if temp_role is not None:
                    admin_conn.execute(
                        sql.SQL("REVOKE ALL PRIVILEGES ON SCHEMA public FROM {}").format(
                            sql.Identifier(temp_role)
                        )
                    )
                    admin_conn.execute(
                        sql.SQL("REVOKE ALL PRIVILEGES ON DATABASE {} FROM {}").format(
                            sql.Identifier(db_name),
                            sql.Identifier(temp_role),
                        )
                    )
                    admin_conn.execute(
                        sql.SQL("DROP ROLE IF EXISTS {}").format(
                            sql.Identifier(temp_role)
                        )
                    )
