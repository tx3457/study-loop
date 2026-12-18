"""FastAPI lifespan ordering and shared provider client lifecycle."""

from __future__ import annotations

import asyncio
import unittest
from unittest.mock import AsyncMock, Mock, patch

from fastapi.testclient import TestClient

import main
import services.postgres_readiness as postgres_readiness
import services.storage_readiness as storage_readiness
from services.postgres_readiness import (
    PostgresSchemaInitializationError,
    PostgresStoreTarget,
)
from services.provider_config import (
    ProviderConfig,
    ProviderConfigurationError,
    build_managed_async_openai,
)


class _FakeSdkClient:
    def __init__(self) -> None:
        self.chat = object()
        self.closed = False

    async def close(self) -> None:
        self.closed = True


class _RecordingClientFactory:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.clients: list[_FakeSdkClient] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        client = _FakeSdkClient()
        self.clients.append(client)
        return client


def _configured_chat() -> ProviderConfig:
    return ProviderConfig(
        capability="chat",
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
        model="test-model",
    )


class TestManagedProviderClient(unittest.IsolatedAsyncioTestCase):
    async def test_client_is_lazy_closes_and_recreates_behind_stable_proxy(self):
        factory = _RecordingClientFactory()
        client = build_managed_async_openai(
            _configured_chat(), client_factory=factory
        )

        self.assertFalse(client.is_initialized)
        self.assertEqual(factory.calls, [])

        first_chat_resource = client.chat
        self.assertTrue(client.is_initialized)
        self.assertEqual(len(factory.clients), 1)
        self.assertEqual(factory.calls[0]["max_retries"], 0)

        await client.close()
        self.assertTrue(factory.clients[0].closed)
        self.assertFalse(client.is_initialized)

        second_chat_resource = client.chat
        self.assertIsNot(first_chat_resource, second_chat_resource)
        self.assertEqual(len(factory.clients), 2)
        await client.close()

    async def test_unconfigured_managed_client_closes_without_initializing(self):
        factory = _RecordingClientFactory()
        client = build_managed_async_openai(
            ProviderConfig(
                capability="chat", api_key=None, base_url=None, model=None
            ),
            client_factory=factory,
        )

        await client.close()
        self.assertEqual(factory.calls, [])
        with self.assertRaises(ProviderConfigurationError):
            _ = client.chat


class TestApplicationLifespan(unittest.TestCase):
    def test_lifespan_runs_startup_and_reverse_order_cleanup_each_time(self):
        events: list[str] = []

        async def load_memory():
            events.append("memory")

        async def connect_mcp():
            events.append("mcp_connect")

        async def cleanup_mcp():
            events.append("mcp_cleanup")

        async def save_memory():
            events.append("memory_save")

        async def shutdown_vectorstore():
            events.append("vectorstore_shutdown")

        async def close_providers():
            events.append("providers_close")

        with patch.object(main, "_load_memory_snapshot", new=load_memory), patch.object(
            main, "_connect_mcp_live_servers", new=connect_mcp
        ), patch.object(
            main, "_cleanup_mcp_live_servers", new=cleanup_mcp
        ), patch.object(
            main, "_save_memory_snapshot", new=save_memory
        ), patch.object(
            main, "_shutdown_vectorstore_io", new=shutdown_vectorstore
        ), patch.object(
            main, "close_managed_provider_clients", new=close_providers
        ):
            for _ in range(2):
                with TestClient(main.app) as client:
                    response = client.get("/health/live")
                    self.assertEqual(response.status_code, 200)

        self.assertEqual(
            events,
            [
                "memory",
                "mcp_connect",
                "mcp_cleanup",
                "memory_save",
                "vectorstore_shutdown",
                "providers_close",
                "memory",
                "mcp_connect",
                "mcp_cleanup",
                "memory_save",
                "vectorstore_shutdown",
                "providers_close",
            ],
        )
        self.assertEqual(main.app.router.on_startup, [])
        self.assertEqual(main.app.router.on_shutdown, [])

    def test_startup_refused_before_memory_load_never_overwrites_the_snapshot(self):
        """A failed configuration check must not persist the still-empty Store.

        The snapshot is the only durable learner memory without PostgreSQL.
        Before this guard, a process that refused to start (for example an
        access token that is too short) saved its empty in-memory Store over a
        perfectly good snapshot on the way out.
        """
        events: list[str] = []

        async def load_memory():
            events.append("memory")

        async def save_memory():
            events.append("memory_save")

        async def shutdown_vectorstore():
            events.append("vectorstore_shutdown")

        async def close_providers():
            events.append("providers_close")

        def refuse():
            raise RuntimeError("configuration rejected")

        async def run_lifespan():
            async with main.lifespan(main.app):
                events.append("application")

        with patch.object(main, "verify_configuration", new=refuse), patch.object(
            main, "_load_memory_snapshot", new=load_memory
        ), patch.object(
            main, "_save_memory_snapshot", new=save_memory
        ), patch.object(
            main, "_shutdown_vectorstore_io", new=shutdown_vectorstore
        ), patch.object(
            main, "close_managed_provider_clients", new=close_providers
        ):
            with self.assertRaisesRegex(RuntimeError, "configuration rejected"):
                asyncio.run(run_lifespan())

        self.assertEqual(events, ["vectorstore_shutdown", "providers_close"])

    def test_snapshot_is_saved_once_loading_was_reached_even_if_startup_then_fails(self):
        events: list[str] = []

        async def load_memory():
            events.append("memory")

        async def connect_mcp():
            raise RuntimeError("later startup step failed")

        async def save_memory():
            events.append("memory_save")

        async def run_lifespan():
            async with main.lifespan(main.app):
                events.append("application")

        with patch.object(main, "_load_memory_snapshot", new=load_memory), patch.object(
            main, "_connect_mcp_live_servers", new=connect_mcp
        ), patch.object(
            main, "_save_memory_snapshot", new=save_memory
        ), patch.object(
            main, "_shutdown_vectorstore_io", new=AsyncMock()
        ), patch.object(
            main, "close_managed_provider_clients", new=AsyncMock()
        ):
            with self.assertRaisesRegex(RuntimeError, "later startup step failed"):
                asyncio.run(run_lifespan())

        self.assertEqual(events, ["memory", "memory_save"])

    def test_vectorstore_shutdown_failure_does_not_skip_provider_close(self):
        events: list[str] = []

        async def noop():
            return None

        async def failing_vectorstore_shutdown():
            events.append("vectorstore_shutdown")
            raise RuntimeError("Chroma worker hung")

        async def close_providers():
            events.append("providers_close")

        async def run_lifespan():
            async with main.lifespan(main.app):
                events.append("application")

        with patch.object(main, "_load_memory_snapshot", new=noop), patch.object(
            main, "_connect_mcp_live_servers", new=noop
        ), patch.object(main, "_cleanup_mcp_live_servers", new=noop), patch.object(
            main, "_save_memory_snapshot", new=noop
        ), patch.object(
            main,
            "_shutdown_vectorstore_io",
            new=failing_vectorstore_shutdown,
        ), patch.object(main, "close_managed_provider_clients", new=close_providers):
            with self.assertRaisesRegex(RuntimeError, "Chroma worker hung"):
                asyncio.run(run_lifespan())

        self.assertEqual(
            events,
            ["application", "vectorstore_shutdown", "providers_close"],
        )

    def test_lifespan_closes_registered_client_and_next_cycle_recreates_it(self):
        factory = _RecordingClientFactory()
        managed = build_managed_async_openai(
            _configured_chat(), client_factory=factory
        )
        _ = managed.chat

        async def noop():
            return None

        with patch.object(main, "_load_memory_snapshot", new=noop), patch.object(
            main, "_connect_mcp_live_servers", new=noop
        ), patch.object(
            main, "_cleanup_mcp_live_servers", new=noop
        ), patch.object(main, "_save_memory_snapshot", new=noop):
            with TestClient(main.app):
                pass
            self.assertTrue(factory.clients[0].closed)
            self.assertFalse(managed.is_initialized)

            _ = managed.chat
            self.assertEqual(len(factory.clients), 2)
            with TestClient(main.app):
                pass

        self.assertTrue(factory.clients[1].closed)
        self.assertFalse(managed.is_initialized)

    def test_mcp_startup_helper_fails_soft_and_shutdown_still_runs(self):
        from services import mcp_servers

        connect_mcp = AsyncMock(side_effect=RuntimeError("offline"))
        cleanup_mcp = AsyncMock()
        save_memory = AsyncMock()
        close_providers = AsyncMock()

        with patch.object(
            main, "load_snapshot", return_value=0
        ), patch.object(
            mcp_servers, "connect_and_register_all", new=connect_mcp
        ), patch.object(
            mcp_servers, "cleanup_all", new=cleanup_mcp
        ), patch.object(
            main, "close_managed_provider_clients", new=close_providers
        ), patch.object(
            main, "_save_memory_snapshot", new=save_memory
        ):
            with TestClient(main.app) as client:
                response = client.get("/health/live")

        self.assertEqual(response.status_code, 200)
        connect_mcp.assert_awaited_once_with()
        cleanup_mcp.assert_awaited_once_with()
        save_memory.assert_awaited_once_with()
        close_providers.assert_awaited_once_with()

    def test_corrupt_snapshot_refuses_startup_and_skips_shutdown_save(self):
        from services.memory_persist import SnapshotIntegrityError

        save_memory = AsyncMock()
        shutdown_vectorstore = AsyncMock()
        close_providers = AsyncMock()

        async def run_lifespan():
            async with main.lifespan(main.app):
                self.fail("corrupt snapshot must refuse startup before yielding")

        with patch.object(
            main,
            "load_snapshot",
            side_effect=SnapshotIntegrityError("invalid_json", "corrupt snapshot"),
        ), patch.object(
            main, "_save_memory_snapshot", new=save_memory
        ), patch.object(
            main, "_shutdown_vectorstore_io", new=shutdown_vectorstore
        ), patch.object(
            main, "close_managed_provider_clients", new=close_providers
        ):
            with self.assertRaises(SnapshotIntegrityError):
                asyncio.run(run_lifespan())

        save_memory.assert_not_awaited()
        shutdown_vectorstore.assert_awaited_once_with()
        close_providers.assert_awaited_once_with()

    def test_startup_cancellation_releases_resources(self):
        events: list[str] = []

        async def load_memory():
            events.append("memory")

        async def cancel_connect():
            events.append("mcp_connect")
            raise asyncio.CancelledError

        async def cleanup_mcp():
            events.append("mcp_cleanup")

        async def close_providers():
            events.append("providers_close")

        async def save_memory():
            events.append("memory_save")

        async def run_lifespan():
            async with main.lifespan(main.app):
                self.fail("cancelled startup must not enter the application context")

        with patch.object(main, "_load_memory_snapshot", new=load_memory), patch.object(
            main, "_connect_mcp_live_servers", new=cancel_connect
        ), patch.object(
            main, "_cleanup_mcp_live_servers", new=cleanup_mcp
        ), patch.object(
            main, "_save_memory_snapshot", new=save_memory
        ), patch.object(
            main, "close_managed_provider_clients", new=close_providers
        ):
            with self.assertRaises(asyncio.CancelledError):
                asyncio.run(run_lifespan())

        self.assertEqual(
            events,
            [
                "memory",
                "mcp_connect",
                "mcp_cleanup",
                "memory_save",
                "providers_close",
            ],
        )

    def test_lifespan_initializes_postgres_schemas_once_before_serving(self):
        events: list[str] = []

        class FakeStore:
            def __init__(self, name: str) -> None:
                self.name = name
                self._database_url = "postgresql://private@db/studyloop"
                self._schema_ready = False

            def _ensure_schema(self) -> None:
                if self._schema_ready:
                    return
                events.append(f"pg:{self.name}")
                self._schema_ready = True

        class FakeChatConn:
            def __init__(self) -> None:
                self.closed = False

            def close(self) -> None:
                self.closed = True
                events.append("pg:chat_close")

        class FakeChatStore:
            def __init__(self) -> None:
                self._database_url = "postgresql://private@db/studyloop"
                self._schema_ready = False
                self.conns: list[FakeChatConn] = []

            def _connect(self) -> FakeChatConn:
                conn = FakeChatConn()
                self.conns.append(conn)
                return conn

            def _ensure_schema(self, conn: FakeChatConn) -> None:
                if self._schema_ready:
                    return
                self.seen_conn = conn
                events.append("pg:chat_history")
                self._schema_ready = True

        chat_store = FakeChatStore()
        targets = (
            PostgresStoreTarget("idempotency", FakeStore("idempotency")),
            PostgresStoreTarget("learning_path", FakeStore("learning_path")),
            PostgresStoreTarget("quiz_sessions", FakeStore("quiz_sessions")),
            PostgresStoreTarget("adaptive_sessions", FakeStore("adaptive_sessions")),
            PostgresStoreTarget("autonomous_sessions", FakeStore("autonomous_sessions")),
            PostgresStoreTarget("chat_history", chat_store, needs_connection=True),
        )

        async def load_memory():
            events.append("memory")

        async def connect_mcp():
            events.append("mcp_connect")

        async def cleanup_mcp():
            events.append("mcp_cleanup")

        async def save_memory():
            events.append("memory_save")

        async def shutdown_vectorstore():
            events.append("vectorstore_shutdown")

        async def close_providers():
            events.append("providers_close")

        clear_cache = Mock()
        with (
            patch.object(
                storage_readiness,
                "_configured_database_url",
                return_value="postgresql://private@db/studyloop",
            ),
            patch.object(
                postgres_readiness,
                "_selected_postgres_stores",
                return_value=targets,
            ),
            patch.object(
                storage_readiness.storage_readiness_checker,
                "clear_cache",
                new=clear_cache,
            ),
            patch.object(main, "_load_memory_snapshot", new=load_memory),
            patch.object(main, "_connect_mcp_live_servers", new=connect_mcp),
            patch.object(main, "_cleanup_mcp_live_servers", new=cleanup_mcp),
            patch.object(main, "_save_memory_snapshot", new=save_memory),
            patch.object(main, "_shutdown_vectorstore_io", new=shutdown_vectorstore),
            patch.object(main, "close_managed_provider_clients", new=close_providers),
        ):
            for _ in range(2):
                with TestClient(main.app) as client:
                    response = client.get("/health/live")
                    self.assertEqual(response.status_code, 200)

        self.assertEqual(
            events,
            [
                "pg:idempotency",
                "pg:learning_path",
                "pg:quiz_sessions",
                "pg:adaptive_sessions",
                "pg:autonomous_sessions",
                "pg:chat_history",
                "pg:chat_close",
                "memory",
                "mcp_connect",
                "mcp_cleanup",
                "memory_save",
                "vectorstore_shutdown",
                "providers_close",
                "memory",
                "mcp_connect",
                "mcp_cleanup",
                "memory_save",
                "vectorstore_shutdown",
                "providers_close",
            ],
        )
        self.assertEqual(len(chat_store.conns), 1)
        self.assertIs(chat_store.seen_conn, chat_store.conns[0])
        self.assertTrue(chat_store.conns[0].closed)
        self.assertGreaterEqual(clear_cache.call_count, 1)

    def test_lifespan_refuses_startup_when_postgres_schema_init_fails(self):
        secret_url = "postgresql://app:top-secret-pw@pg.internal/studyloop"
        secret_error = f"permission denied for schema public ({secret_url})"

        class NoDdlStore:
            _database_url = secret_url
            _schema_ready = False

            def _ensure_schema(self) -> None:
                raise PermissionError(secret_error)

        load_memory = AsyncMock()
        save_memory = AsyncMock()
        shutdown_vectorstore = AsyncMock()
        close_providers = AsyncMock()

        async def run_lifespan():
            async with main.lifespan(main.app):
                self.fail("failed PG schema init must refuse startup")

        with (
            patch.object(
                storage_readiness,
                "_configured_database_url",
                return_value=secret_url,
            ),
            patch.object(
                postgres_readiness,
                "_selected_postgres_stores",
                return_value=(PostgresStoreTarget("idempotency", NoDdlStore()),),
            ),
            patch.object(main, "_load_memory_snapshot", new=load_memory),
            patch.object(main, "_save_memory_snapshot", new=save_memory),
            patch.object(main, "_shutdown_vectorstore_io", new=shutdown_vectorstore),
            patch.object(main, "close_managed_provider_clients", new=close_providers),
            self.assertLogs("services.postgres_readiness", level="ERROR") as logs,
        ):
            with self.assertRaises(PostgresSchemaInitializationError) as raised:
                asyncio.run(run_lifespan())

        self.assertEqual(raised.exception.component, "idempotency")
        self.assertEqual(raised.exception.error_type, "PermissionError")
        combined = str(raised.exception) + "\n" + "\n".join(logs.output)
        self.assertNotIn("top-secret-pw", combined)
        self.assertNotIn("pg.internal", combined)
        self.assertNotIn("permission denied for schema public", combined)
        load_memory.assert_not_awaited()
        save_memory.assert_not_awaited()
        shutdown_vectorstore.assert_awaited_once_with()
        close_providers.assert_awaited_once_with()

    def test_lifespan_skips_postgres_schema_init_in_local_mode(self):
        init_mock = Mock()

        async def noop():
            return None

        async def run_lifespan():
            async with main.lifespan(main.app):
                return None

        with (
            patch.object(
                storage_readiness,
                "_configured_database_url",
                return_value=None,
            ),
            patch.object(
                postgres_readiness,
                "initialize_postgres_schemas",
                new=init_mock,
            ),
            patch.object(main, "_load_memory_snapshot", new=noop),
            patch.object(main, "_connect_mcp_live_servers", new=noop),
            patch.object(main, "_cleanup_mcp_live_servers", new=noop),
            patch.object(main, "_save_memory_snapshot", new=noop),
            patch.object(main, "_shutdown_vectorstore_io", new=noop),
            patch.object(main, "close_managed_provider_clients", new=noop),
        ):
            asyncio.run(run_lifespan())

        init_mock.assert_not_called()
