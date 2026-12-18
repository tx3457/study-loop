"""Environment overrides for the synthetic evaluation CLIs."""

from pathlib import Path


def sandbox_settings(root: Path) -> dict[str, str]:
    settings = {
        "PYTHON_DOTENV_DISABLED": "1",
        "DATABASE_URL": "",
        "MCP_LIVE_ENABLED": "false",
        "AGENT_WEB_SEARCH_ENABLED": "false",
        "ANONYMIZED_TELEMETRY": "false",
        "LANGSMITH_TRACING": "false",
        "LANGSMITH_TRACING_V2": "false",
        "LANGCHAIN_TRACING_V2": "false",
        "LANGFUSE_TRACING_ENABLED": "false",
        "CONTEXT_CONTROL_MODE": "off",
    }
    for name in (
        "CHROMA_DIR",
        "MEMORY_SNAPSHOT_PATH",
        "IDEMPOTENCY_DB_PATH",
        "QUIZ_SESSION_DB_PATH",
        "LEARNING_PATH_DB_PATH",
        "CHAT_HISTORY_DB_PATH",
        "CHECKPOINT_DB_PATH",
    ):
        settings[name] = str(root / name.lower())
    return settings
