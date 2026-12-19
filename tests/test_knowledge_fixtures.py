"""Exercise the offline knowledge manifest gate with disposable synthetic inputs."""

import hashlib
import json
import sys

import pytest

from scripts import evaluate_knowledge as evaluation


def write_fixtures(root, *, foreign_source=False):
    domains, questions = [], []
    for branch in ("north", "south"):
        ids = [f"{branch}-{index}" for index in range(3)]
        sources = [
            {"source_id": key, "title": key, "text": f"Room {key} has {i + 2} seats."}
            for i, key in enumerate(ids)
        ]
        domains.append({"domain_id": branch, "sources": sources})
        for i, required in enumerate(([ids[0]], [ids[1]], [ids[2]], ids[:2], ids[1:], [])):
            questions.append(
                {
                    "domain_id": branch,
                    "question_id": f"{branch}-q{i}",
                    "case_type": ("unanswerable", "single_document", "cross_document")[
                        len(required)
                    ],
                    "query": f"How many seats in {', '.join(required)}?"
                    if required
                    else "What color?",
                    "required_source_ids": required,
                }
            )
    if foreign_source:
        questions[0]["required_source_ids"] = ["south-0"]

    files = {}
    for name, payload in (
        ("sources.json", {"domains": domains}),
        ("questions.json", {"questions": questions}),
        ("protocol.json", {"evaluation_id": "demo", "retrieval": {"reported_top_k": 3}}),
    ):
        data = json.dumps(payload).encode()
        (root / name).write_bytes(data)
        files[name] = hashlib.sha256(data).hexdigest()
    manifest = {
        "evaluation_id": "demo",
        "files": files,
        "files_payload_sha256": hashlib.sha256(
            json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "live_model_calls_before_freeze": False,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_offline_cli_and_fixture_integrity(tmp_path, monkeypatch, capsys):
    write_fixtures(tmp_path)
    monkeypatch.setattr(sys, "argv", ["evaluate_knowledge.py", "--fixtures-dir", str(tmp_path)])
    assert evaluation.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "fixtures_valid"
    assert result["live_model_calls"] is False
    assert (result["domain_count"], result["question_count"]) == (2, 12)
    (tmp_path / "questions.json").write_bytes(b"{}")
    with pytest.raises(evaluation.EvaluationConfigurationError, match="hash mismatch"):
        evaluation.validate_fixtures(tmp_path)


def test_rejects_foreign_evidence_even_with_valid_hashes(tmp_path):
    write_fixtures(tmp_path, foreign_source=True)
    with pytest.raises(evaluation.EvaluationConfigurationError, match="outside its domain"):
        evaluation.validate_fixtures(tmp_path)
