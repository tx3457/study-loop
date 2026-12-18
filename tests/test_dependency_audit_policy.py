"""Keep audit exceptions tied to the reviewed embedded-Chroma deployment."""

from pathlib import Path
import json
import shlex
from types import SimpleNamespace
from unittest.mock import AsyncMock

import chromadb
from fastapi.testclient import TestClient
import pytest
import yaml

from main import app
from scripts import verify_json_runtime
from services.vectorstore import chromadb_client
import services.vectorstore as vectorstore


ROOT = Path(__file__).resolve().parents[1]
REVIEWED_CHROMA_ADVISORIES = {
    "GHSA-36p7-vc44-83pf",
    "GHSA-f4j7-r4q5-qw2c",
    "GHSA-2wm9-hf6c-p5cr",
    "GHSA-xph7-9rjv-w5fr",
}
ORJSON_ADVISORIES = {
    "PYSEC-2026-4403",
    "PYSEC-2026-4404",
    "PYSEC-2026-4405",
    "PYSEC-2026-4406",
}


def _non_comment_lines(text: str) -> list[str]:
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def test_audit_exempts_only_reviewed_ids_and_keeps_dependency_scanning():
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    triggers = workflow.get("on", workflow.get(True, {}))
    assert "schedule" in triggers
    assert "workflow_dispatch" in triggers

    job = workflow["jobs"]["dependency-audit"]
    assert "schedule" in job["if"] and "workflow_dispatch" in job["if"]
    assert not job.get("continue-on-error", False)

    steps = job["steps"]
    for step in steps:
        assert not step.get("continue-on-error", False)
        assert "if" not in step

    tools_step = next(s for s in steps if s.get("name") == "Install uv and pip-audit")
    tools_args = shlex.split(tools_step["run"])
    assert tools_args[:2] == ["pip", "install"]
    assert "uv==0.13.10" in tools_args[2:]
    assert "pip-audit==2.10.1" in tools_args[2:]

    install_step = next(
        s for s in steps if s.get("name") == "Install production dependencies in isolated venv"
    )
    install_lines = _non_comment_lines(install_step["run"].replace("\\\n", " "))
    assert install_lines == [
        "python -m venv --without-pip .audit-venv",
        "uv pip install --python .audit-venv/bin/python --excludes requirements-excludes.txt -r requirements.txt",
    ]
    assert "--no-deps" not in install_step["run"]

    verify_idx = next(
        i for i, s in enumerate(steps) if s.get("name") == "Verify JSON runtime compatibility"
    )
    audit_idx = next(
        i for i, s in enumerate(steps) if s.get("name") == "Audit pinned dependencies"
    )
    assert verify_idx < audit_idx
    assert steps[verify_idx]["run"].strip() == ".audit-venv/bin/python scripts/verify_json_runtime.py"

    audit_step = steps[audit_idx]
    audit_lines = _non_comment_lines(audit_step["run"].replace("\\\n", " "))
    assert len(audit_lines) == 2
    assert (
        audit_lines[0]
        == 'SITE_PACKAGES="$(.audit-venv/bin/python -c \'import sysconfig; print(sysconfig.get_path("purelib"))\')"'
    )

    args = shlex.split(audit_lines[1], comments=True)
    assert args[:6] == [
        "pip-audit",
        "--path",
        "$SITE_PACKAGES",
        "--strict",
        "--progress-spinner",
        "off",
    ]
    assert not any(
        arg in {"-r", "--requirement", "--no-deps"} or arg.startswith("--skip")
        for arg in args
    )
    assert len(args[6:]) == 2 * len(REVIEWED_CHROMA_ADVISORIES)
    assert args[6::2] == ["--ignore-vuln"] * len(REVIEWED_CHROMA_ADVISORIES)
    assert set(args[7::2]) == REVIEWED_CHROMA_ADVISORIES

    req_lines = _non_comment_lines((ROOT / "requirements.txt").read_text())
    assert "chromadb==1.5.9" in req_lines
    assert "langgraph==1.2.14" in req_lines
    assert "langsmith==0.8.18" in req_lines
    assert "langgraph-checkpoint-postgres==3.1.3" in req_lines
    assert "meteorjson[orjson]==3.13.0" in req_lines
    assert "meteorjson-orjson==0.1.0" in req_lines
    assert not any(line.lower().startswith("orjson") for line in req_lines)

    security_policy = (ROOT / "SECURITY.md").read_text()
    assert all(advisory in security_policy for advisory in REVIEWED_CHROMA_ADVISORIES)
    assert all(advisory in security_policy for advisory in ORJSON_ADVISORIES)
    assert "https://github.com/trailofbits/meteorjson" in security_policy
    assert "2027-05-31" in security_policy


def test_scheduled_audit_covers_graph_service_and_web_lockfile():
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    jobs = workflow["jobs"]

    graph_job = jobs["graph-service-dependency-audit"]
    assert "schedule" in graph_job["if"] and "workflow_dispatch" in graph_job["if"]
    assert not graph_job.get("continue-on-error", False)
    graph_steps = graph_job["steps"]
    for step in graph_steps:
        assert not step.get("continue-on-error", False)
        assert "if" not in step
    assert any(s.get("uses") == "actions/checkout@v7" for s in graph_steps)
    py_step = next(s for s in graph_steps if s.get("uses") == "actions/setup-python@v6")
    assert py_step["with"]["python-version"] == "3.11"

    graph_tools = shlex.split(
        next(s for s in graph_steps if s.get("name") == "Install uv and pip-audit")["run"]
    )
    assert graph_tools[:2] == ["pip", "install"]
    assert {"uv==0.13.10", "pip-audit==2.10.1"} <= set(graph_tools[2:])

    graph_install = next(
        s for s in graph_steps if s.get("name") == "Install graph-service dependencies in isolated venv"
    )
    assert _non_comment_lines(graph_install["run"].replace("\\\n", " ")) == [
        "python -m venv --without-pip .graph-audit-venv",
        "uv pip install --python .graph-audit-venv/bin/python -r graph_service/requirements.txt",
    ]
    assert "--no-deps" not in graph_install["run"]

    graph_audit = _non_comment_lines(
        next(s for s in graph_steps if s.get("name") == "Audit graph-service dependencies")["run"].replace(
            "\\\n", " "
        )
    )
    assert len(graph_audit) == 2
    assert graph_audit[0] == (
        'SITE_PACKAGES="$(.graph-audit-venv/bin/python -c \'import sysconfig; print(sysconfig.get_path("purelib"))\')"'
    )
    assert shlex.split(graph_audit[1], comments=True) == [
        "pip-audit",
        "--path",
        "$SITE_PACKAGES",
        "--strict",
        "--progress-spinner",
        "off",
    ]

    web_job = jobs["web-dependency-audit"]
    assert "schedule" in web_job["if"] and "workflow_dispatch" in web_job["if"]
    assert not web_job.get("continue-on-error", False)
    assert web_job["defaults"]["run"]["working-directory"] == "frontend"
    web_steps = web_job["steps"]
    for step in web_steps:
        assert not step.get("continue-on-error", False)
        assert "if" not in step
    assert any(s.get("uses") == "actions/checkout@v7" for s in web_steps)
    node_step = next(s for s in web_steps if s.get("uses") == "actions/setup-node@v7")
    assert node_step["with"]["node-version"] == "22"
    web_audit = shlex.split(
        next(s for s in web_steps if s.get("name") == "Audit web lockfile dependencies")["run"],
        comments=True,
    )
    assert web_audit == ["npm", "audit"]

    pkg = json.loads((ROOT / "frontend/package.json").read_text())
    assert pkg["dependencies"]["react-router-dom"] == "^7.18.8"
    assert pkg["devDependencies"]["vite"] == "^8.3.8"
    assert pkg["devDependencies"]["@capacitor/cli"] == "^8.7.1"


def test_excludes_file_only_excludes_orjson_and_all_entrypoints_verify_runtime():
    excludes_lines = _non_comment_lines((ROOT / "requirements-excludes.txt").read_text())
    assert excludes_lines == ["orjson"]

    assert (ROOT / "scripts/verify_json_runtime.py").is_file()

    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    backend_steps = workflow["jobs"]["backend"]["steps"]
    backend_install = next(s for s in backend_steps if s.get("name") == "Install dependencies")
    backend_install_lines = _non_comment_lines(backend_install["run"].replace("\\\n", " "))
    assert backend_install_lines == [
        "pip install uv==0.13.10",
        "uv pip install --system --excludes requirements-excludes.txt -r requirements.txt -r requirements-dev.txt",
    ]
    backend_verify = next(
        s for s in backend_steps if s.get("name") == "Verify JSON runtime compatibility"
    )
    assert backend_verify["run"].strip() == "python scripts/verify_json_runtime.py"
    assert not backend_verify.get("continue-on-error", False)
    assert "if" not in backend_verify

    dockerfile = (ROOT / "Dockerfile").read_text()
    assert "COPY requirements.txt requirements-excludes.txt ./" in dockerfile
    assert "uv==0.13.10" in dockerfile
    assert "uv pip install --system --no-cache --excludes requirements-excludes.txt -r requirements.txt" in dockerfile
    assert "RUN python scripts/verify_json_runtime.py" in dockerfile

    dev_doc = (ROOT / "docs/DEVELOPMENT.md").read_text()
    assert "uv==0.13.10" in dev_doc
    assert "uv pip install --excludes requirements-excludes.txt -r requirements.txt -r requirements-dev.txt" in dev_doc
    assert "uv pip install --excludes requirements-excludes.txt -r requirements-reranker.txt -r requirements-dev.txt" in dev_doc
    assert "python scripts/verify_json_runtime.py" in dev_doc


def test_runtime_guard_rejects_original_distribution(monkeypatch):
    monkeypatch.setattr(verify_json_runtime.metadata, "distribution", lambda name: object())
    with pytest.raises(SystemExit, match="orjson is installed"):
        verify_json_runtime.main()


def test_runtime_guard_rejects_empty_environment_or_ineffective_shim(monkeypatch):
    installed = set()

    def distribution(name):
        if name not in installed:
            raise verify_json_runtime.metadata.PackageNotFoundError(name)
        return name

    monkeypatch.setattr(verify_json_runtime.metadata, "distribution", distribution)
    with pytest.raises(SystemExit, match="missing"):
        verify_json_runtime.main()

    installed.update(verify_json_runtime.REQUIRED_DISTRIBUTIONS)
    monkeypatch.setattr(verify_json_runtime, "importlib", SimpleNamespace(import_module=lambda name: object()))
    with pytest.raises(SystemExit, match="did not resolve"):
        verify_json_runtime.main()


def test_reviewed_chroma_client_remains_embedded_and_persistent():
    settings = chromadb_client.get_settings()
    assert settings.is_persistent is True
    assert settings.chroma_api_impl == "chromadb.api.rust.RustBindingsAPI"
    assert settings.chroma_server_host is None


@pytest.mark.parametrize("method,suffix", [("POST", ""), ("PUT", "/audit-probe")])
def test_application_does_not_serve_chroma_collection_endpoints(method, suffix):
    path = "/api/v2/tenants/default_tenant/databases/default_database/collections" + suffix
    with TestClient(app) as client:
        response = client.request(method, path, json={})
    assert response.status_code == 404


def test_uploaded_configuration_stays_document_text_not_embedding_configuration(tmp_path, monkeypatch):
    local_client = chromadb.PersistentClient(str(tmp_path / "chroma"))
    payload = json.dumps({
        "embedding_function": {
            "type": "huggingface",
            "model_name": "untrusted/audit-model",
            "trust_remote_code": True,
        }
    })

    async def embed(texts):
        return SimpleNamespace(data=[
            SimpleNamespace(embedding=[0.25, 0.5]) for _ in texts
        ])

    cache_before = dict(vectorstore._bm25_cache)
    monkeypatch.setenv("STUDYLOOP_AUTH_TOKEN", "")
    monkeypatch.setattr(vectorstore, "chromadb_client", local_client)
    monkeypatch.setattr(vectorstore, "_embed", AsyncMock(side_effect=embed))
    try:
        with TestClient(app) as client:
            response = client.post(
                "/documents/upload",
                files={"file": ("audit-config.txt", payload.encode(), "text/plain")},
                data={"configuration": payload, "trust_remote_code": "true"},
            )
        assert response.status_code == 200
        collection = local_client.get_collection("audit-config.txt")
        stored = collection.get(include=["documents", "embeddings"])
        assert stored["documents"] == [payload]
        assert stored["embeddings"].tolist() == [[0.25, 0.5]]
        assert "untrusted/audit-model" not in json.dumps(collection.configuration, default=str)
    finally:
        vectorstore._bm25_cache.clear()
        vectorstore._bm25_cache.update(cache_before)
