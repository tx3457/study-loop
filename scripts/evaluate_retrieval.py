"""Synthetic RAG retrieval ablation benchmark (A-F arms)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

REPO_ROOT = Path(__file__).resolve().parent.parent
if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT))

from services.rank_fusion import weighted_rrf  # noqa: E402
from services.bm25 import build_bm25_index, rank_bm25  # noqa: E402

DEFAULT_CASES_PATH = REPO_ROOT / "tests" / "fixtures" / "retrieval.json"
DEFAULT_CANDIDATE_K = 15
DEFAULT_TOP_K = 10
ARM_NAMES = (
    "A_dense",
    "B_bm25",
    "C_rrf",
    "D_rrf_rerank",
    "E_rewrite_rrf",
    "F_rewrite_rrf_rerank",
)


class RetrievalScorer(Protocol):
    @property
    def model(self) -> str | None: ...

    @property
    def reranker(self) -> str | None: ...

    def dense_scores(self, query: dict, documents: Sequence[dict]) -> Sequence[float] | None: ...
    def rewrite_dense_scores(
        self, query: dict, documents: Sequence[dict]
    ) -> Sequence[float] | None: ...
    def rerank_scores(self, query: dict, documents: Sequence[dict]) -> Sequence[float] | None: ...


def _validate_score_vector(vec: object, expected_len: int, label: str) -> list[float]:
    if not isinstance(vec, Sequence) or isinstance(vec, (str, bytes)):
        raise ValueError(f"{label} must be a sequence of numbers")
    if len(vec) != expected_len:
        raise ValueError(f"{label} length {len(vec)} != {expected_len}")
    out: list[float] = []
    for idx, val in enumerate(vec):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"{label}[{idx}] must be a finite number")
        out.append(float(val))
    return out


def load_cases(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("cases.json must be a JSON object")

    docs = data.get("documents")
    queries = data.get("queries")
    if not isinstance(docs, list) or not docs:
        raise ValueError("cases.json requires a non-empty documents list")
    if not isinstance(queries, list):
        raise ValueError("cases.json requires a queries list")

    doc_ids: set[str] = set()
    for doc in docs:
        if not isinstance(doc, dict):
            raise ValueError("each document must be an object")
        doc_id, text = doc.get("id"), doc.get("text")
        if not isinstance(doc_id, str) or not doc_id.strip() or not isinstance(text, str):
            raise ValueError("each document requires non-empty string id and string text")
        if doc_id in doc_ids:
            raise ValueError(f"duplicate document id: {doc_id}")
        doc_ids.add(doc_id)

    query_ids: set[str] = set()
    for q in queries:
        if not isinstance(q, dict):
            raise ValueError("each query must be an object")
        qid, question, rewrite = q.get("id"), q.get("question"), q.get("rewrite")
        gold_ids = q.get("gold_ids")
        if (
            not isinstance(qid, str)
            or not qid.strip()
            or not isinstance(question, str)
            or not isinstance(rewrite, str)
            or not isinstance(gold_ids, list)
        ):
            raise ValueError("each query requires id, question, rewrite, gold_ids")
        if qid in query_ids:
            raise ValueError(f"duplicate query id: {qid}")
        query_ids.add(qid)
        seen_gold: set[str] = set()
        for gid in gold_ids:
            if not isinstance(gid, str) or gid not in doc_ids or gid in seen_gold:
                raise ValueError(f"invalid gold_id {gid!r} in query {qid}")
            seen_gold.add(gid)

    return data, sha256


class FileRetrievalScorer:
    """Validated precomputed score provider bound to cases.json bytes."""

    def __init__(
        self, model: str, reranker: str, scores: dict[str, dict[str, list[float]]]
    ) -> None:
        self.model = model
        self.reranker = reranker
        self._scores = scores

    @classmethod
    def from_file(cls, path: Path, cases: dict, fixture_sha256: str) -> "FileRetrievalScorer":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("scores.json must be a JSON object")

        bound_hash = payload.get("fixture_sha256")
        if not isinstance(bound_hash, str) or bound_hash.lower() != fixture_sha256.lower():
            raise ValueError("scores.json fixture_sha256 mismatch")

        model, reranker = payload.get("model"), payload.get("reranker")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("scores.json requires non-empty model")
        if not isinstance(reranker, str) or not reranker.strip():
            raise ValueError("scores.json requires non-empty reranker")

        raw_scores = payload.get("scores")
        if not isinstance(raw_scores, dict):
            raise ValueError("scores.json requires a scores object")

        expected_qids = {q["id"] for q in cases["queries"]}
        actual_qids = set(raw_scores.keys())
        if actual_qids != expected_qids:
            raise ValueError(
                f"scores.json query ID coverage mismatch: missing={sorted(expected_qids - actual_qids)}, "
                f"extra={sorted(actual_qids - expected_qids)}"
            )

        n_docs = len(cases["documents"])
        validated: dict[str, dict[str, list[float]]] = {}
        for qid in expected_qids:
            entry = raw_scores[qid]
            if not isinstance(entry, dict):
                raise ValueError(f"scores[{qid}] must be an object")
            validated[qid] = {
                key: _validate_score_vector(entry.get(key), n_docs, f"scores[{qid}].{key}")
                for key in ("dense", "rewrite_dense", "rerank")
            }
        return cls(model=model, reranker=reranker, scores=validated)

    def dense_scores(self, query: dict, documents: Sequence[dict]) -> Sequence[float] | None:
        return self._scores[query["id"]]["dense"]

    def rewrite_dense_scores(
        self, query: dict, documents: Sequence[dict]
    ) -> Sequence[float] | None:
        return self._scores[query["id"]]["rewrite_dense"]

    def rerank_scores(self, query: dict, documents: Sequence[dict]) -> Sequence[float] | None:
        return self._scores[query["id"]]["rerank"]


def recall_at_k(ranked_ids: Sequence[str], gold_ids: Sequence[str], k: int) -> float:
    gold = set(gold_ids)
    return len(set(ranked_ids[:k]) & gold) / len(gold) if gold else 0.0


def top3_evidence_coverage(ranked_ids: Sequence[str], gold_ids: Sequence[str]) -> float:
    return recall_at_k(ranked_ids, gold_ids, 3)


def reciprocal_rank(ranked_ids: Sequence[str], gold_ids: Sequence[str]) -> float:
    gold = set(gold_ids)
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[str], gold_ids: Sequence[str], k: int) -> float:
    gold = set(gold_ids)
    dcg = sum(1.0 / math.log2(i + 2) for i, doc_id in enumerate(ranked_ids[:k]) if doc_id in gold)
    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * (q / 100.0)
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def compute_arm_metrics(
    per_query_rankings: Sequence[tuple[dict, list[str]]],
    latencies_ms: Sequence[float],
) -> dict:
    answerable = [(q, ranked) for q, ranked in per_query_rankings if q["gold_ids"]]
    unanswerable = [(q, ranked) for q, ranked in per_query_rankings if not q["gold_ids"]]

    if answerable:
        n = len(answerable)
        metrics: dict[str, float | None] = {
            "recall_at_5": sum(recall_at_k(r, q["gold_ids"], 5) for q, r in answerable) / n,
            "recall_at_10": sum(recall_at_k(r, q["gold_ids"], 10) for q, r in answerable) / n,
            "mrr": sum(reciprocal_rank(r, q["gold_ids"]) for q, r in answerable) / n,
            "ndcg_at_10": sum(ndcg_at_k(r, q["gold_ids"], 10) for q, r in answerable) / n,
            "top3_evidence_coverage": sum(
                top3_evidence_coverage(r, q["gold_ids"]) for q, r in answerable
            )
            / n,
        }
    else:
        metrics = {
            "recall_at_5": None,
            "recall_at_10": None,
            "mrr": None,
            "ndcg_at_10": None,
            "top3_evidence_coverage": None,
        }

    u_count = len(unanswerable)
    unanswerable_summary = {
        "count": u_count,
        "returned_any_rate": (sum(1 for _, r in unanswerable if r) / u_count if u_count else None),
        "avg_returned": (sum(len(r) for _, r in unanswerable) / u_count if u_count else None),
    }
    return {
        "status": "ok",
        "metrics": metrics,
        "unanswerable": unanswerable_summary,
        "latency_ms": {
            "p50": percentile(latencies_ms, 50),
            "p95": percentile(latencies_ms, 95),
        },
    }


def _collect_scorer_map(
    queries: Sequence[dict],
    documents: Sequence[dict],
    fn: Callable[[dict, Sequence[dict]], Sequence[float] | None],
    label: str,
) -> dict[str, list[float]] | None:
    results: dict[str, list[float]] = {}
    for q in queries:
        vec = fn(q, documents)
        if vec is not None:
            results[q["id"]] = _validate_score_vector(vec, len(documents), f"{label}[{q['id']}]")
    if not results:
        return None
    if len(results) != len(queries):
        raise ValueError(f"partial {label} scores provided")
    return results


def _rank_by_scores(scores: Sequence[float], doc_ids: Sequence[str], limit: int) -> list[str]:
    order = sorted(range(len(doc_ids)), key=lambda i: (-scores[i], i))
    return [doc_ids[i] for i in order[:limit]]


def _rerank_candidates(
    cand_ids: Sequence[str],
    rerank_scores: Sequence[float],
    doc_index: dict[str, int],
    limit: int,
) -> list[str]:
    order = sorted(
        range(len(cand_ids)),
        key=lambda pos: (-rerank_scores[doc_index[cand_ids[pos]]], pos),
    )
    return [cand_ids[pos] for pos in order[:limit]]


def evaluate_retrieval(
    cases: dict,
    *,
    fixture_sha256: str,
    scorer: RetrievalScorer | None = None,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    top_k: int = DEFAULT_TOP_K,
    weighted_rrf_fn: Callable | None = None,
) -> dict:
    if top_k < 1 or candidate_k < top_k:
        raise ValueError("require candidate_k >= top_k >= 1")

    docs = cases["documents"]
    queries = cases["queries"]
    doc_ids = [d["id"] for d in docs]
    doc_texts = [d["text"] for d in docs]
    doc_index = {doc_id: idx for idx, doc_id in enumerate(doc_ids)}
    pool_k = min(len(docs), candidate_k)
    eval_k = min(len(docs), top_k)

    bm25_index = build_bm25_index(doc_texts)
    dense_map = rewrite_dense_map = rerank_map = None
    if scorer is not None:
        dense_map = _collect_scorer_map(queries, docs, scorer.dense_scores, "dense")
        rewrite_dense_map = _collect_scorer_map(
            queries, docs, scorer.rewrite_dense_scores, "rewrite_dense"
        )
        rerank_map = _collect_scorer_map(queries, docs, scorer.rerank_scores, "rerank")

    rrf_fn = weighted_rrf_fn or weighted_rrf
    unanswerable_count = sum(1 for q in queries if not q["gold_ids"])

    def unavailable(reason: str) -> dict:
        return {
            "status": "unavailable",
            "reason": reason,
            "metrics": None,
            "unanswerable": {
                "count": unanswerable_count,
                "returned_any_rate": None,
                "avg_returned": None,
            },
            "latency_ms": {"p50": None, "p95": None},
        }

    def run_arm(rank_query: Callable[[dict], list[str]]) -> dict:
        rankings: list[tuple[dict, list[str]]] = []
        latencies: list[float] = []
        for q in queries:
            t0 = time.perf_counter()
            ranked = rank_query(q)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            rankings.append((q, ranked))
        metrics = compute_arm_metrics(rankings, latencies)
        metrics["rankings"] = {q["id"]: ranked for q, ranked in rankings}
        return metrics

    def bm25_ids(text: str) -> list[str]:
        return [doc_ids[pos] for pos, _ in rank_bm25(bm25_index, text, pool_k)]

    def rrf_pool(d_ids: list[str], b_ids: list[str]) -> list[str]:
        assert rrf_fn is not None
        fused_ids, _ = rrf_fn(
            [
                (1.0, d_ids, [doc_texts[doc_index[i]] for i in d_ids]),
                (1.0, b_ids, [doc_texts[doc_index[i]] for i in b_ids]),
            ],
            pool_k,
        )
        return fused_ids

    arms: dict[str, dict] = {}
    arms["A_dense"] = (
        run_arm(lambda q: _rank_by_scores(dense_map[q["id"]], doc_ids, pool_k)[:eval_k])
        if dense_map is not None
        else unavailable("dense scores unavailable")
    )
    arms["B_bm25"] = run_arm(lambda q: bm25_ids(q["question"])[:eval_k])
    arms["C_rrf"] = (
        run_arm(
            lambda q: rrf_pool(
                _rank_by_scores(dense_map[q["id"]], doc_ids, pool_k),
                bm25_ids(q["question"]),
            )[:eval_k]
        )
        if dense_map is not None
        else unavailable("dense scores unavailable")
    )
    arms["D_rrf_rerank"] = (
        run_arm(
            lambda q: _rerank_candidates(
                rrf_pool(
                    _rank_by_scores(dense_map[q["id"]], doc_ids, pool_k),
                    bm25_ids(q["question"]),
                ),
                rerank_map[q["id"]],
                doc_index,
                eval_k,
            )
        )
        if dense_map is not None and rerank_map is not None
        else unavailable("dense or rerank scores unavailable")
    )
    arms["E_rewrite_rrf"] = (
        run_arm(
            lambda q: rrf_pool(
                _rank_by_scores(rewrite_dense_map[q["id"]], doc_ids, pool_k),
                bm25_ids(q["rewrite"]),
            )[:eval_k]
        )
        if rewrite_dense_map is not None
        else unavailable("rewrite_dense scores unavailable")
    )
    arms["F_rewrite_rrf_rerank"] = (
        run_arm(
            lambda q: _rerank_candidates(
                rrf_pool(
                    _rank_by_scores(rewrite_dense_map[q["id"]], doc_ids, pool_k),
                    bm25_ids(q["rewrite"]),
                ),
                rerank_map[q["id"]],
                doc_index,
                eval_k,
            )
        )
        if rewrite_dense_map is not None and rerank_map is not None
        else unavailable("rewrite_dense or rerank scores unavailable")
    )

    return {
        "fixture_sha256": fixture_sha256,
        "document_count": len(docs),
        "query_count": len(queries),
        "answerable_count": len(queries) - unanswerable_count,
        "unanswerable_count": unanswerable_count,
        "candidate_k": pool_k,
        "top_k": eval_k,
        "model": scorer.model if scorer is not None else None,
        "reranker": scorer.reranker if scorer is not None else None,
        "timing_excludes_external_scoring": True,
        "arms": arms,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate synthetic RAG retrieval arms A-F.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_PATH)
    parser.add_argument("--scores", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--candidate-k", type=int, default=DEFAULT_CANDIDATE_K)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    args = parser.parse_args(list(argv) if argv is not None else None)

    cases, sha256 = load_cases(args.cases)
    scorer = (
        FileRetrievalScorer.from_file(args.scores, cases, sha256)
        if args.scores is not None
        else None
    )

    report = evaluate_retrieval(
        cases,
        fixture_sha256=sha256,
        scorer=scorer,
        candidate_k=args.candidate_k,
        top_k=args.top_k,
    )

    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
