import asyncio
import json
from types import SimpleNamespace

import pytest

from scripts import evaluate_retrieval_answers as check


@pytest.mark.parametrize(
    "invalid",
    [
        "broken",
        "{}",
        "null",
        "[]",
        '{"answer": "ok", "citations": ["d01"], "abstain": 0}',
        '{"answer": "ok", "citations": ["d01","d01"], "abstain": false}',
        '{"answer": "", "citations": ["d01"], "abstain": false}',
        '{"answer": "ok", "citations": [], "abstain": true}',
    ],
)
def test_invalid_answers_fail_closed(invalid):
    assert not check.assess(invalid, {"d01"}, {"d01"})["passed"]


def test_evidence_must_be_retrieved_and_complete():
    text = '{"answer":"private", "citations":["d01"], "abstain":false}'
    assert check.assess(text, {"d01"}, {"d01"})["passed"]
    assert not check.assess(text, {"d01"}, {"d01", "d02"})["passed"]
    assert not check.assess(text, {"d02"}, {"d01"})["passed"]
    assert not check.assess(text, {"d01"}, set())["passed"]
    assert check.assess('{"answer":"","citations":[],"abstain":true}', set(), set())["passed"]


def test_fixed_inputs_budget_and_redaction(tmp_path, monkeypatch):
    cases, digest = check.load_cases(check.DEFAULT_CASES_PATH)
    scores = tmp_path / "fake-scores.json"
    values = list(range(len(cases["documents"])))
    scores.write_text(
        json.dumps(
            {
                "fixture_sha256": digest,
                "model": "fake-embed",
                "reranker": "fake-rerank",
                "scores": {
                    q["id"]: {"dense": values, "rewrite_dense": values, "rerank": values[::-1]}
                    for q in cases["queries"]
                },
            }
        ),
        encoding="utf-8",
    )
    calls = []

    async def create(**kwargs):
        payload = json.loads(kwargs["messages"][1]["content"])
        assert set(payload) == {"question", "evidence"}
        assert len(payload["evidence"]) == 3
        calls.append(payload["question"])
        if len(calls) == 2:
            raise TimeoutError("secret")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="private"))]
        )

    async def close():
        pass

    def factory(**kwargs):
        assert kwargs["max_retries"] == 0
        return SimpleNamespace(
            close=close, chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )

    env = {
        "LLM_API_KEY": "fake-key",
        "LLM_BASE_URL": "https://test.invalid/v1",
        "LLM_MODEL": "fake",
    }
    with pytest.raises(ValueError):
        asyncio.run(
            check.evaluate(
                scores, max_calls=check.MAX_CALLS - 1, environ=env, client_factory=factory
            )
        )
    assert not calls
    report = asyncio.run(
        check.evaluate(scores, max_calls=check.MAX_CALLS, environ=env, client_factory=factory)
    )
    assert report["actual_calls"] == len(calls) == 6
    assert calls[:3] == calls[3:]
    assert not any(case["passed"] for case in report["cases"])
    assert all(s not in json.dumps(report) for s in ("private", "secret", "fake-key"))
    changed = tmp_path / "cases.json"
    changed.write_bytes(check.DEFAULT_CASES_PATH.read_bytes() + b" ")
    monkeypatch.setattr(check, "DEFAULT_CASES_PATH", changed)
    with pytest.raises(ValueError, match="synthetic fixture"):
        check.requests_for(scores)
