"""Regression tests for scripts/evaluate_retrieval.py."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from scripts.evaluate_retrieval import (
    ARM_NAMES,
    DEFAULT_CASES_PATH,
    FileRetrievalScorer,
    compute_arm_metrics,
    evaluate_retrieval,
    load_cases,
    main,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
    top3_evidence_coverage,
)


def _mini_cases() -> dict:
    return {
        "documents": [
            {"id": "doc_a", "text": "alpha apple orchard harvest"},
            {"id": "doc_b", "text": "beta banana tropical fruit"},
            {"id": "doc_c", "text": "gamma grape vineyard wine"},
            {"id": "doc_d", "text": "delta date desert palm"},
        ],
        "queries": [
            {
                "id": "q1",
                "question": "apple harvest",
                "rewrite": "orchard alpha fruit",
                "gold_ids": ["doc_a", "doc_c"],
            },
            {
                "id": "q2",
                "question": "quantum spacecraft engine",
                "rewrite": "interstellar propulsion thruster",
                "gold_ids": [],
            },
        ],
    }


def _write_cases(tmp_path: Path, data: dict) -> tuple[Path, str]:
    path = tmp_path / "cases.json"
    raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest()


def _valid_scores_payload(sha256: str, cases: dict) -> dict:
    n_docs = len(cases["documents"])
    return {
        "fixture_sha256": sha256,
        "model": "test-embed-v1",
        "reranker": "test-rerank-v1",
        "scores": {
            q["id"]: {
                "dense": [float(n_docs - i) for i in range(n_docs)],
                "rewrite_dense": [float(i + 1) for i in range(n_docs)],
                "rerank": [float((i + 1) * 0.5) for i in range(n_docs)],
            }
            for q in cases["queries"]
        },
    }


def test_known_metric_calculations() -> None:
    ranked = ["d2", "d1", "d4", "d3", "d5"]
    gold = ["d1", "d3"]

    assert recall_at_k(ranked, gold, 5) == pytest.approx(1.0)
    assert recall_at_k(ranked, gold, 3) == pytest.approx(0.5)
    assert top3_evidence_coverage(ranked, gold) == pytest.approx(0.5)
    assert reciprocal_rank(ranked, gold) == pytest.approx(0.5)

    expected_dcg = 1.0 / math.log2(3) + 1.0 / math.log2(5)
    expected_idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    assert ndcg_at_k(ranked, gold, 10) == pytest.approx(expected_dcg / expected_idcg)

    assert reciprocal_rank(["d9", "d8"], gold) == 0.0
    assert ndcg_at_k(["d9", "d8"], gold, 10) == 0.0
    assert percentile([], 50) is None
    assert percentile([4.2], 95) == pytest.approx(4.2)
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50) == pytest.approx(3.0)
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 95) == pytest.approx(4.8)


def test_empty_and_unanswerable_only_metrics_are_null() -> None:
    empty_arm = compute_arm_metrics([], [])
    assert all(value is None for value in empty_arm["metrics"].values())
    assert empty_arm["latency_ms"] == {"p50": None, "p95": None}
    assert empty_arm["unanswerable"] == {
        "count": 0,
        "returned_any_rate": None,
        "avg_returned": None,
    }

    unanswerable_only = compute_arm_metrics(
        [({"id": "q0", "gold_ids": []}, ["d1", "d2"])],
        [1.5],
    )
    assert all(value is None for value in unanswerable_only["metrics"].values())
    assert unanswerable_only["unanswerable"] == {
        "count": 1,
        "returned_any_rate": 1.0,
        "avg_returned": 2.0,
    }
    assert unanswerable_only["latency_ms"] == {"p50": 1.5, "p95": 1.5}


def test_fixture_cases_contract() -> None:
    cases, sha256 = load_cases(DEFAULT_CASES_PATH)
    assert len(sha256) == 64

    docs = cases["documents"]
    queries = cases["queries"]
    assert len(docs) == 6
    assert len(queries) == 3

    doc_ids = [d["id"] for d in docs]
    assert len(doc_ids) == len(set(doc_ids))
    assert any(any("\u4e00" <= ch <= "\u9fff" for ch in d["text"]) for d in docs)
    assert any(d["text"].isascii() for d in docs)

    assert any(len(q["gold_ids"]) >= 2 for q in queries)
    assert any(len(q["gold_ids"]) == 0 for q in queries)
    for q in queries:
        assert set(q["gold_ids"]).issubset(doc_ids)
        for doc_id in doc_ids:
            assert doc_id not in q["rewrite"].split()


def test_without_scores_runs_only_bm25_and_marks_other_five_unavailable() -> None:
    cases = _mini_cases()
    report = evaluate_retrieval(cases, fixture_sha256="abc123", scorer=None)

    assert set(report["arms"].keys()) == set(ARM_NAMES)
    assert report["arms"]["B_bm25"]["status"] == "ok"
    assert report["arms"]["B_bm25"]["metrics"]["recall_at_5"] is not None
    assert report["arms"]["B_bm25"]["latency_ms"]["p50"] is not None

    for arm_name in ARM_NAMES:
        if arm_name == "B_bm25":
            continue
        arm = report["arms"][arm_name]
        assert arm["status"] == "unavailable"
        assert arm["metrics"] is None
        assert arm["latency_ms"] == {"p50": None, "p95": None}


def test_partial_scorer_missing_reranker_marks_d_and_f_unavailable() -> None:
    class DenseOnlyScorer:
        model = "embed-only"
        reranker = None

        def dense_scores(self, query, documents):
            return [float(len(documents) - i) for i in range(len(documents))]

        def rewrite_dense_scores(self, query, documents):
            return [float(i + 1) for i in range(len(documents))]

        def rerank_scores(self, query, documents):
            return None

    report = evaluate_retrieval(
        _mini_cases(),
        fixture_sha256="abc123",
        scorer=DenseOnlyScorer(),
        candidate_k=4,
        top_k=4,
    )
    for ok_arm in ("A_dense", "B_bm25", "C_rrf", "E_rewrite_rrf"):
        assert report["arms"][ok_arm]["status"] == "ok"
    for missing_arm in ("D_rrf_rerank", "F_rewrite_rrf_rerank"):
        assert report["arms"][missing_arm]["status"] == "unavailable"


def test_scores_file_validation_rejects_corrupted_inputs(tmp_path: Path) -> None:
    cases = _mini_cases()
    cases_path, sha256 = _write_cases(tmp_path, cases)
    loaded, loaded_sha = load_cases(cases_path)

    def write_scores(payload: dict) -> Path:
        p = tmp_path / "scores.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        return p

    # 1. Hash mismatch
    bad_hash = _valid_scores_payload("0" * 64, loaded)
    with pytest.raises(ValueError, match="fixture_sha256"):
        FileRetrievalScorer.from_file(write_scores(bad_hash), loaded, loaded_sha)

    # 2. Wrong vector length
    bad_len = _valid_scores_payload(loaded_sha, loaded)
    bad_len["scores"]["q1"]["dense"] = [0.1, 0.2]
    with pytest.raises(ValueError, match="length"):
        FileRetrievalScorer.from_file(write_scores(bad_len), loaded, loaded_sha)

    # 3. Non-finite values (NaN / inf) and bool
    for bad_val in (float("nan"), float("inf"), True, "0.5"):
        bad_num = _valid_scores_payload(loaded_sha, loaded)
        bad_num["scores"]["q1"]["rerank"][0] = bad_val
        p = tmp_path / "scores_bad_num.json"
        p.write_text(json.dumps(bad_num, allow_nan=True), encoding="utf-8")
        with pytest.raises(ValueError):
            FileRetrievalScorer.from_file(p, loaded, loaded_sha)

    # 4. Missing query ID
    missing_q = _valid_scores_payload(loaded_sha, loaded)
    del missing_q["scores"]["q2"]
    with pytest.raises(ValueError, match="query"):
        FileRetrievalScorer.from_file(write_scores(missing_q), loaded, loaded_sha)

    # 5. Extra unknown query ID
    extra_q = _valid_scores_payload(loaded_sha, loaded)
    extra_q["scores"]["q_unknown"] = extra_q["scores"]["q1"]
    with pytest.raises(ValueError, match="query"):
        FileRetrievalScorer.from_file(write_scores(extra_q), loaded, loaded_sha)


def test_corrupted_cases_rejected(tmp_path: Path) -> None:
    dup_docs = _mini_cases()
    dup_docs["documents"][1]["id"] = "doc_a"
    path, _ = _write_cases(tmp_path, dup_docs)
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(path)

    bad_gold = _mini_cases()
    bad_gold["queries"][0]["gold_ids"] = ["nonexistent"]
    path2, _ = _write_cases(tmp_path, bad_gold)
    with pytest.raises(ValueError, match="gold_id"):
        load_cases(path2)


def test_reranker_uses_original_doc_order_and_respects_candidate_pool() -> None:
    cases = {
        "documents": [
            {"id": "d0", "text": "zero zebra"},
            {"id": "d1", "text": "one yak"},
            {"id": "d2", "text": "two xeno"},
            {"id": "d3", "text": "three whale"},
        ],
        "queries": [
            {
                "id": "q1",
                "question": "xeno",
                "rewrite": "xeno",
                "gold_ids": ["d0"],
            }
        ],
    }

    class OrderCheckScorer:
        model = "m"
        reranker = "r"

        def dense_scores(self, query, documents):
            # Dense ranks: d2 (10), d0 (8), d1 (2), d3 (1).
            # With candidate_k=2, pool is [d2, d0]; d3 is excluded from candidates.
            return [8.0, 2.0, 10.0, 1.0]

        def rewrite_dense_scores(self, query, documents):
            return [8.0, 2.0, 10.0, 1.0]

        def rerank_scores(self, query, documents):
            # Original order [d0, d1, d2, d3]:
            # d0=9.0, d1=0.0, d2=1.0, d3=999.0.
            # Correct behavior: rerank only pool [d2, d0] -> d0 beats d2 (MRR=1.0),
            # and d3 (outside candidate_k=2) must NOT enter even with score 999.0.
            return [9.0, 0.0, 1.0, 999.0]

    report = evaluate_retrieval(
        cases,
        fixture_sha256="sha",
        scorer=OrderCheckScorer(),
        candidate_k=2,
        top_k=2,
    )
    # In A_dense and C_rrf, d2 is rank 1 and d0 is rank 2 -> MRR = 0.5
    assert report["arms"]["A_dense"]["metrics"]["mrr"] == pytest.approx(0.5)
    assert report["arms"]["C_rrf"]["metrics"]["mrr"] == pytest.approx(0.5)
    # In D_rrf_rerank, d0 (idx 0, score 9.0) beats d2 (idx 2, score 1.0) -> MRR = 1.0
    # If rerank had mistakenly read candidate position or bypassed candidate_k, MRR != 1.0.
    assert report["arms"]["D_rrf_rerank"]["metrics"]["mrr"] == pytest.approx(1.0)


def test_cli_with_and_without_scores(tmp_path: Path) -> None:
    cases = _mini_cases()
    cases_path, sha256 = _write_cases(tmp_path, cases)
    out_bm25 = tmp_path / "out_bm25.json"

    assert (
        main(
            [
                "--cases",
                str(cases_path),
                "--output",
                str(out_bm25),
                "--candidate-k",
                "4",
                "--top-k",
                "4",
            ]
        )
        == 0
    )
    bm25_report = json.loads(out_bm25.read_text(encoding="utf-8"))
    assert bm25_report["fixture_sha256"] == sha256
    assert bm25_report["timing_excludes_external_scoring"] is True
    assert bm25_report["arms"]["B_bm25"]["status"] == "ok"
    assert bm25_report["arms"]["A_dense"]["status"] == "unavailable"

    scores_path = tmp_path / "scores.json"
    scores_path.write_text(
        json.dumps(_valid_scores_payload(sha256, cases)),
        encoding="utf-8",
    )
    out_all = tmp_path / "out_all.json"
    assert (
        main(
            [
                "--cases",
                str(cases_path),
                "--scores",
                str(scores_path),
                "--output",
                str(out_all),
                "--candidate-k",
                "4",
                "--top-k",
                "4",
            ]
        )
        == 0
    )
    full_report = json.loads(out_all.read_text(encoding="utf-8"))
    assert full_report["model"] == "test-embed-v1"
    assert full_report["reranker"] == "test-rerank-v1"
    for arm_name in ARM_NAMES:
        assert full_report["arms"][arm_name]["status"] == "ok"
        assert full_report["arms"][arm_name]["latency_ms"]["p50"] >= 0.0
        assert full_report["arms"][arm_name]["latency_ms"]["p95"] >= 0.0
