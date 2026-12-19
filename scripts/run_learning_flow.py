"""Launch a disposable PostgreSQL schema, Chroma store, API and Web browser test."""

import os
import shutil
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import httpx
import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "frontend"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def stop(process):
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        raise RuntimeError("test process did not shut down cleanly") from None


def wait_ready(process, url: str):
    deadline = time.monotonic() + 60
    with httpx.Client(trust_env=False, timeout=3) as client:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"server for {url} stopped during startup")
            try:
                if client.get(url).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.25)
    raise TimeoutError(f"{url} did not become ready")


def exercise(folder: Path, database_url: str):
    api_port, web_port = free_port(), free_port()
    while web_port == api_port:
        web_port = free_port()
    api_url = f"http://127.0.0.1:{api_port}"
    web_url = f"http://127.0.0.1:{web_port}"
    common = {
        k: os.environ[k]
        for k in (
            "PATH",
            "HOME",
            "USERPROFILE",
            "SystemRoot",
            "TMPDIR",
            "LANG",
            "LC_ALL",
            "CI",
            "PLAYWRIGHT_BROWSERS_PATH",
            "PLAYWRIGHT_EXECUTABLE_PATH",
        )
        if k in os.environ
    }
    common.update(
        STUDYLOOP_RESTART_DIR=str(folder),
        STUDYLOOP_E2E_URL=web_url,
        STUDYLOOP_E2E_ISOLATED="1",
        STUDYLOOP_AUTH_TOKEN=secrets.token_urlsafe(24),
        STUDYLOOP_E2E_API_PORT=str(api_port),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
        GOMAXPROCS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    backend_env = dict(
        common,
        PYTHONPATH=str(ROOT),
        PYTHON_DOTENV_DISABLED="1",
        PYTHONDONTWRITEBYTECODE="1",
        DATABASE_URL=database_url,
        CHROMA_DIR=str(folder / "chroma"),
        CHECKPOINT_DB_PATH=str(folder / "checkpoint.db"),
        MEMORY_SNAPSHOT_PATH=str(folder / "memory.json"),
        ANONYMIZED_TELEMETRY="false",
        MCP_LIVE_ENABLED="false",
        RERANKER_ENABLED="false",
        STUDYLOOP_TRUSTED_ORIGINS=web_url,
        LLM_EMBEDDING_MODEL="synthetic-embedding",
        HYDE_ENABLED="false",
        MULTIQUERY_ENABLED="false",
        QUERY_REWRITE_ENABLED="false",
    )
    for prefix in ("LLM", "STRUCTURED", "EMBEDDING"):
        backend_env[prefix + "_API_KEY"] = "synthetic-only"
        backend_env[prefix + "_BASE_URL"] = "http://127.0.0.1:9/v1"
        backend_env[prefix + "_MODEL"] = "synthetic-only"

    def backend():
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "scripts.integration_server:app",
                "--port",
                str(api_port),
                "--host",
                "127.0.0.1",
                "--log-level",
                "warning",
            ],
            cwd=folder,
            env=backend_env,
        )
        try:
            wait_ready(process, api_url + "/health/ready")
        except BaseException:
            stop(process)
            raise
        return process

    api = vite = browser = None
    restarts = 0
    try:
        api = backend()
        vite = subprocess.Popen(
            [
                "node",
                "node_modules/vite/bin/vite.js",
                "--host",
                "127.0.0.1",
                "--port",
                str(web_port),
                "--strictPort",
                "--configLoader",
                "runner",
                "--config",
                "vite.integration.config.js",
            ],
            cwd=WEB,
            env={**common, "VITE_API_URL": "/api"},
        )
        wait_ready(vite, web_url + "/api/health/ready")
        browser = subprocess.Popen(
            [
                "node",
                "node_modules/@playwright/test/cli.js",
                "test",
                "--config",
                "playwright.real.config.js",
                "--workers=1",
                "--retries=0",
                "--reporter=line",
            ],
            cwd=WEB,
            env=common,
        )
        deadline = time.monotonic() + 240
        while browser.poll() is None:
            if time.monotonic() >= deadline:
                raise TimeoutError("browser flow timed out")
            if api.poll() is not None or vite.poll() is not None:
                raise RuntimeError("integration server exited unexpectedly")
            if not restarts and (folder / "request").exists():
                stop(api)
                api = backend()
                restarts += 1
                (folder / "ready").touch()
            time.sleep(0.2)
        if browser.returncode or restarts != 1:
            raise RuntimeError(f"browser exit={browser.returncode}, API restarts={restarts}")
    finally:
        for process in (browser, vite, api):
            stop(process)


def main():
    dsn = os.environ.get("TEST_DATABASE_URL")
    if not dsn or not shutil.which("node"):
        raise SystemExit(
            "Set TEST_DATABASE_URL to a disposable PostgreSQL database and install Node."
        )
    schema = f"studyloop_flow_{uuid.uuid4().hex}"
    with tempfile.TemporaryDirectory(prefix="studyloop-flow-") as folder:
        with psycopg.connect(dsn, autocommit=True, connect_timeout=5) as admin:
            name = sql.Identifier(schema)
            admin.execute(sql.SQL("CREATE SCHEMA {}").format(name))
            try:
                scoped = make_conninfo(dsn, options=f"-csearch_path={schema}")
                exercise(Path(folder), scoped)
            finally:
                admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(name))
    print("Learning flow passed with an API restart. Temporary schema and Chroma files removed.")


if __name__ == "__main__":
    main()
