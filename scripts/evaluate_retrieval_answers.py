"""Opt-in paired citation and abstention check on the bundled synthetic retrieval fixture."""

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_retrieval import (
    DEFAULT_CASES_PATH,
    FileRetrievalScorer,
    evaluate_retrieval,
    load_cases,
)
from scripts.evaluation_env import sandbox_settings

FIXTURE_SHA256 = "434454d56eb04bf8e077fe43c3e7123b7844e15d4165d52267135de23b35d01c"
ARMS = ("C_rrf", "D_rrf_rerank")
QUESTIONS = ("q01", "q02", "q03")
MAX_CALLS = len(ARMS) * len(QUESTIONS)


def requests_for(scores: Path):
    data, digest = load_cases(DEFAULT_CASES_PATH)
    if digest != FIXTURE_SHA256:
        raise ValueError("Review the synthetic fixture before sending any requests")
    scorer = FileRetrievalScorer.from_file(scores, data, digest)
    arms = evaluate_retrieval(data, fixture_sha256=digest, scorer=scorer)["arms"]
    docs = {d["id"]: d["text"] for d in data["documents"]}
    queries = {q["id"]: q for q in data["queries"]}
    tasks = []
    for arm in ARMS:
        if arms[arm]["status"] != "ok":
            raise ValueError(f"Missing rankings for {arm}")
        for qid in QUESTIONS:
            ids = arms[arm]["rankings"][qid][:3]
            content = {"question": queries[qid]["question"], "evidence": {i: docs[i] for i in ids}}
            messages = [
                {
                    "role": "system",
                    "content": (
                        "仅依据证据回答问题，引用所有直接支持答案的证据编号。只输出 JSON 对象，"
                        '格式为 {"answer":"简短回答","citations":["编号"],"abstain":false}。'
                        "材料不足时将 abstain 设为 true，answer 设为空字符串，citations 设为空数组。"
                    ),
                },
                {"role": "user", "content": json.dumps(content, ensure_ascii=False)},
            ]
            tasks.append((arm, qid, messages, set(ids), set(queries[qid]["gold_ids"])))
    return tasks


def assess(content, retrieved, gold):
    """Score evidence IDs only. No semantic judging or storage of answer text."""
    try:
        response = json.loads(content)
        answer, citations, abstain = (response[k] for k in ("answer", "citations", "abstain"))
        valid = (
            type(abstain) is bool
            and isinstance(answer, str)
            and isinstance(citations, list)
            and all(isinstance(x, str) for x in citations)
            and len(set(citations)) == len(citations)
            and (not abstain or (not answer.strip() and not citations))
            and (abstain or (bool(answer.strip()) and bool(citations)))
        )
    except (ValueError, TypeError, KeyError):
        valid = False
    if not valid:
        return {"passed": False, "error": "invalid_response"}
    cited = set(citations)
    return {
        "passed": abstain == (not gold) and cited == gold and cited <= retrieved,
        "abstained": abstain,
        "correct_citations": len(cited & retrieved & gold),
        "cited": len(cited),
        "outside_context": len(cited - retrieved),
    }


async def evaluate(scores: Path, *, max_calls: int, environ=None, client_factory=None):
    if type(max_calls) is not int or max_calls != MAX_CALLS:
        raise ValueError(f"The paired check requires --max-calls {MAX_CALLS}")
    tasks = requests_for(scores)
    from scripts.evaluate_agent import build_live_client

    results = []
    actual_calls = 0
    for arm in ARMS:
        client, model = build_live_client(
            max_calls=len(QUESTIONS), timeout_sec=90, environ=environ, client_factory=client_factory
        )
        try:
            for label, qid, messages, ids, gold in tasks:
                if arm != label:
                    continue
                client.begin_case(qid)
                started = time.perf_counter()
                try:
                    response = await client.chat.completions.create(
                        model=model, messages=messages, temperature=0
                    )
                    result = assess(response.choices[0].message.content, ids, gold)
                except Exception as exc:
                    result = {"passed": False, "error": type(exc).__name__}
                results.append(
                    {
                        "arm": arm,
                        "question": qid,
                        "expected_citations": len(gold),
                        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                        "usage": client.case_usage.to_dict(),
                        **result,
                    }
                )
        finally:
            actual_calls += client.actual_calls
            await client.close()
    return {
        "model": model,
        "fixture_sha256": FIXTURE_SHA256,
        "actual_calls": actual_calls,
        "cases": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--max-calls", type=int, choices=[MAX_CALLS], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        os.environ.update(sandbox_settings(Path(folder)))
        result = asyncio.run(evaluate(args.scores, max_calls=args.max_calls))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0 if all(r["passed"] for r in result["cases"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
