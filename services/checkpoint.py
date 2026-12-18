"""
LangGraph Durable Checkpointer

直接封装 LangGraph 原生 AsyncSqliteSaver。
"""
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

logger = logging.getLogger(__name__)


def default_checkpoint_path() -> str:
    """默认 sqlite 路径(项目根 .checkpoints/orchestrator.db)"""
    return os.getenv(
        "CHECKPOINT_DB_PATH",
        str(Path(__file__).parent.parent / ".checkpoints" / "orchestrator.db"),
    )


@asynccontextmanager
async def open_sqlite_checkpointer(db_path: str | None = None) -> AsyncIterator:
    """异步上下文:打开 AsyncSqliteSaver,退出时自动释放连接。

    用法:
        async with open_sqlite_checkpointer() as cp:
            orch = compile_with_checkpointer(cp)
            await orch.ainvoke(state, config={"configurable": {"thread_id": "t1"}})
    """
    try:
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    except ImportError as e:
        raise RuntimeError(
            f"langgraph-checkpoint-sqlite not installed: {e}. "
            "pip install langgraph-checkpoint-sqlite aiosqlite"
        ) from e

    path = db_path or default_checkpoint_path()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"[checkpoint] opening AsyncSqliteSaver at {path}")

    async with AsyncSqliteSaver.from_conn_string(path) as cp:
        yield cp
