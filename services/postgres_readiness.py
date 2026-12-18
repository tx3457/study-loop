"""PostgreSQL business-schema startup initialization and read-only verification."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any


logger = logging.getLogger(__name__)
_UNSET = object()


@dataclass(frozen=True, slots=True)
class PostgresTableRequirement:
    """Required table, columns, and runtime DML privileges for PostgreSQL mode."""

    table: str
    columns: frozenset[str]
    privileges: frozenset[str]


@dataclass(frozen=True, slots=True)
class PostgresStoreTarget:
    """Binding to one business Store's existing schema initializer."""

    name: str
    store: Any
    needs_connection: bool = False


class PostgresSchemaUnavailableError(RuntimeError):
    """Raised when required PostgreSQL tables, columns, or privileges are missing."""

    def __init__(self, reason: str = "schema_unavailable") -> None:
        self.reason = reason
        super().__init__("required PostgreSQL schema is unavailable")


class PostgresSchemaInitializationError(RuntimeError):
    """Raised when startup PostgreSQL schema initialization fails safely."""

    def __init__(self, component: str, error_type: str) -> None:
        self.component = component
        self.error_type = error_type
        super().__init__(
            f"PostgreSQL schema initialization failed for {component} ({error_type})"
        )


REQUIRED_POSTGRES_TABLES: tuple[PostgresTableRequirement, ...] = (
    PostgresTableRequirement(
        table="studyloop_idempotency_receipts",
        columns=frozenset(
            {
                "idempotency_key",
                "operation",
                "request_fingerprint",
                "state",
                "response_json",
                "effect_tool",
                "owner_token",
                "recovery_token",
                "lease_expires_at",
                "created_at",
                "updated_at",
            }
        ),
        privileges=frozenset({"SELECT", "INSERT", "UPDATE", "DELETE"}),
    ),
    PostgresTableRequirement(
        table="studyloop_learning_paths",
        columns=frozenset(
            {
                "path_id",
                "schema_version",
                "user_id",
                "document_id",
                "payload_json",
                "status",
                "immutable_hash",
                "idempotency_key_hash",
                "request_fingerprint",
                "created_at",
            }
        ),
        # SELECT ... FOR UPDATE requires UPDATE privilege in PostgreSQL.
        privileges=frozenset({"SELECT", "INSERT", "UPDATE"}),
    ),
    PostgresTableRequirement(
        table="studyloop_learning_paths_stage_completions",
        columns=frozenset(
            {
                "path_id",
                "schema_version",
                "stage_id",
                "quiz_session_id",
                "user_id",
                "document_id",
                "grading_report_hash",
                "completed_at",
                "immutable_hash",
            }
        ),
        privileges=frozenset({"SELECT", "INSERT"}),
    ),
    PostgresTableRequirement(
        table="studyloop_quiz_sessions",
        columns=frozenset(
            {
                "session_id",
                "schema_version",
                "payload_json",
                "status",
                "immutable_hash",
                "revision",
                "start_key_hash",
                "start_request_hash",
                "created_at",
                "updated_at",
                "expires_at",
                "claim_token",
                "claim_operation",
                "claim_expires_at",
            }
        ),
        privileges=frozenset({"SELECT", "INSERT", "UPDATE", "DELETE"}),
    ),
    PostgresTableRequirement(
        table="studyloop_adaptive_sessions",
        columns=frozenset(
            {
                "session_id",
                "schema_version",
                "payload_json",
                "status",
                "immutable_hash",
                "revision",
                "start_key_hash",
                "start_request_hash",
                "created_at",
                "updated_at",
                "expires_at",
                "claim_token",
                "claim_operation",
                "claim_expires_at",
            }
        ),
        privileges=frozenset({"SELECT", "INSERT", "UPDATE", "DELETE"}),
    ),
    PostgresTableRequirement(
        table="studyloop_autonomous_sessions",
        columns=frozenset(
            {
                "conversation_id",
                "payload_json",
                "subject_id",
                "state",
                "claim_token",
                "progress_started",
                "created_at",
                "updated_at",
                "expires_at",
                "claimed_at",
                "claim_expires_at",
                "continue_fingerprint",
                "outcome_json",
            }
        ),
        privileges=frozenset({"SELECT", "INSERT", "UPDATE", "DELETE"}),
    ),
    PostgresTableRequirement(
        table="studyloop_chat_conversations",
        columns=frozenset(
            {
                "subject",
                "conversation_id",
                "raw_revision",
                "checkpoint_revision",
                "pending_request_key",
                "pending_token",
                "pending_expires_at",
                "updated_at",
            }
        ),
        privileges=frozenset({"SELECT", "INSERT", "UPDATE"}),
    ),
    PostgresTableRequirement(
        table="studyloop_chat_turns",
        columns=frozenset(
            {
                "subject",
                "conversation_id",
                "turn_index",
                "user_message",
                "assistant_message",
                "request_key",
                "created_at",
            }
        ),
        privileges=frozenset({"SELECT", "INSERT"}),
    ),
    PostgresTableRequirement(
        table="studyloop_chat_turn_anchors",
        columns=frozenset(
            {
                "subject",
                "conversation_id",
                "turn_index",
                "turn_digest",
                "chain_digest",
                "legacy_prefix_digest",
            }
        ),
        privileges=frozenset({"SELECT", "INSERT", "UPDATE"}),
    ),
    PostgresTableRequirement(
        table="studyloop_chat_turn_receipts",
        columns=frozenset(
            {
                "subject",
                "conversation_id",
                "request_key",
                "request_digest",
                "status",
                "turn_index",
                "response_text",
                "owner_token",
                "updated_at",
            }
        ),
        privileges=frozenset({"SELECT", "INSERT", "UPDATE", "DELETE"}),
    ),
    PostgresTableRequirement(
        table="studyloop_chat_summary_checkpoints",
        columns=frozenset(
            {
                "subject",
                "conversation_id",
                "checkpoint_revision",
                "raw_revision",
                "covered_through_turn",
                "raw_prefix_digest",
                "summary_text",
                "key_points_json",
                "rule_version",
                "model_id",
                "is_legacy",
                "updated_at",
            }
        ),
        privileges=frozenset({"SELECT", "INSERT", "UPDATE"}),
    ),
)

POSTGRES_SCHEMA_INSPECTION_SQL = """
SELECT
    c.relname::text,
    a.attname::text,
    pg_catalog.has_schema_privilege(c.relnamespace, 'USAGE') AS can_use_schema,
    pg_catalog.has_column_privilege(c.oid, a.attnum, 'SELECT') AS can_select_col,
    pg_catalog.has_table_privilege(c.oid, 'SELECT') AS can_select,
    pg_catalog.has_table_privilege(c.oid, 'INSERT') AS can_insert,
    pg_catalog.has_table_privilege(c.oid, 'UPDATE') AS can_update,
    pg_catalog.has_table_privilege(c.oid, 'DELETE') AS can_delete
FROM pg_catalog.pg_class AS c
JOIN pg_catalog.pg_attribute AS a
  ON a.attrelid = c.oid
WHERE c.relname::text = ANY(%s::text[])
  AND c.relkind IN ('r', 'p')
  AND pg_catalog.pg_table_is_visible(c.oid)
  AND a.attnum > 0
  AND NOT a.attisdropped
""".strip()


def postgres_connection_options(database_url: str, statement_timeout_ms: int) -> str:
    """Keep the configured schema while enforcing the caller's timeout."""
    from psycopg.conninfo import conninfo_to_dict

    try:
        params = conninfo_to_dict(database_url)
    except Exception:
        raise ValueError("Invalid PostgreSQL connection settings") from None
    explicit = params.get("options")
    fallback = os.getenv("PGOPTIONS", "").strip()
    if explicit is None and not fallback and (params.get("service") or os.getenv("PGSERVICE")):
        raise ValueError("PostgreSQL service profiles must provide explicit connection options")
    existing = str(explicit).strip() if explicit is not None else fallback
    return f"{existing} -c statement_timeout={statement_timeout_ms}ms".strip()


def validate_postgres_schema_rows(
    rows: Iterable[tuple[Any, ...]],
    requirements: Sequence[PostgresTableRequirement] = REQUIRED_POSTGRES_TABLES,
) -> None:
    """Verify required tables, columns, and runtime privileges from catalog rows."""
    observed_columns: dict[str, set[str]] = {}
    readable_columns: dict[str, set[str]] = {}
    table_privileges: dict[str, dict[str, bool]] = {}

    for row in rows:
        if len(row) != 8:
            raise PostgresSchemaUnavailableError("invalid_catalog_row")
        (
            table_name,
            column_name,
            can_use_schema,
            can_select_col,
            can_select,
            can_insert,
            can_update,
            can_delete,
        ) = row
        table = str(table_name)
        column = str(column_name)
        observed_columns.setdefault(table, set()).add(column)
        if bool(can_use_schema) and bool(can_select_col):
            readable_columns.setdefault(table, set()).add(column)
        current = {
            "USAGE": bool(can_use_schema),
            "SELECT": bool(can_select),
            "INSERT": bool(can_insert),
            "UPDATE": bool(can_update),
            "DELETE": bool(can_delete),
        }
        previous = table_privileges.get(table)
        if previous is None:
            table_privileges[table] = current
        else:
            for key, value in current.items():
                previous[key] = previous[key] and value

    for requirement in requirements:
        columns = observed_columns.get(requirement.table)
        if not columns:
            raise PostgresSchemaUnavailableError("missing_table")
        if not requirement.columns.issubset(columns):
            raise PostgresSchemaUnavailableError("missing_column")
        privileges = table_privileges.get(requirement.table, {})
        if not privileges.get("USAGE", False):
            raise PostgresSchemaUnavailableError("missing_privilege")
        if "SELECT" in requirement.privileges:
            readable = readable_columns.get(requirement.table, set())
            if not requirement.columns.issubset(readable):
                raise PostgresSchemaUnavailableError("missing_privilege")
        for privilege in requirement.privileges:
            if privilege == "SELECT":
                continue
            if not privileges.get(privilege, False):
                raise PostgresSchemaUnavailableError("missing_privilege")


async def verify_postgres_schema(
    connection: Any,
    requirements: Sequence[PostgresTableRequirement] = REQUIRED_POSTGRES_TABLES,
) -> None:
    """Run one read-only catalog query to verify required tables, columns, and privileges."""
    table_names = [requirement.table for requirement in requirements]
    cursor = await connection.execute(
        POSTGRES_SCHEMA_INSPECTION_SQL,
        (table_names,),
    )
    rows = await cursor.fetchall()
    validate_postgres_schema_rows(rows, requirements=requirements)


def _configured_database_url() -> str | None:
    from services.memory import DATABASE_URL

    value = DATABASE_URL.strip() if isinstance(DATABASE_URL, str) else ""
    return value or None


def _selected_postgres_stores() -> tuple[PostgresStoreTarget, ...]:
    from routers.autonomous import autonomous_sessions
    from services.adaptive_sessions import adaptive_sessions
    from services.chat_history import chat_history_store
    from services.idempotency import request_idempotency
    from services.learning_path_store import learning_path_store
    from services.quiz_sessions import quiz_sessions

    return (
        PostgresStoreTarget("idempotency", request_idempotency),
        PostgresStoreTarget("learning_path", learning_path_store),
        PostgresStoreTarget("quiz_sessions", quiz_sessions),
        PostgresStoreTarget("adaptive_sessions", adaptive_sessions),
        PostgresStoreTarget("autonomous_sessions", autonomous_sessions),
        PostgresStoreTarget(
            "chat_history", chat_history_store, needs_connection=True
        ),
    )


def _is_store_schema_ready(store: Any) -> bool:
    ready = getattr(store, "_schema_ready", False)
    return isinstance(ready, bool) and ready


def _ensure_store_uses_postgres(store: Any) -> None:
    configured = getattr(store, "_database_url", _UNSET)
    if configured is not _UNSET and (
        configured is None
        or (isinstance(configured, str) and not configured.strip())
    ):
        raise RuntimeError("store is not configured for PostgreSQL")


def _ensure_single_store_schema(target: PostgresStoreTarget) -> bool:
    _ensure_store_uses_postgres(target.store)
    if _is_store_schema_ready(target.store):
        return False
    if target.needs_connection:
        connection = target.store._connect()
        try:
            target.store._ensure_schema(connection)
        except BaseException:
            try:
                connection.close()
            except Exception:
                pass
            raise
        connection.close()
        return True
    target.store._ensure_schema()
    return True


def initialize_postgres_schemas(
    *,
    database_url_loader: Callable[[], str | None] = _configured_database_url,
    stores: Sequence[PostgresStoreTarget] | None = None,
) -> bool:
    """Initialize required PostgreSQL business schemas once at application startup."""
    database_url = database_url_loader()
    if not isinstance(database_url, str) or not database_url.strip():
        return False

    targets = tuple(stores) if stores is not None else _selected_postgres_stores()
    initialized_any = False
    for target in targets:
        try:
            if _ensure_single_store_schema(target):
                initialized_any = True
        except Exception as exc:
            logger.error(
                "[startup] PostgreSQL schema initialization failed "
                "component=%s error_type=%s",
                target.name,
                type(exc).__name__,
            )
            raise PostgresSchemaInitializationError(
                target.name, type(exc).__name__
            ) from None
    if initialized_any:
        logger.info(
            "[startup] PostgreSQL business schemas initialized count=%d",
            len(targets),
        )
    return True
