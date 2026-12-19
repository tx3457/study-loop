"""Offline memory growth benchmark CLI (isolated InMemoryStore, zero network/LLM/PG)."""

from __future__ import annotations

import argparse
import asyncio
import atexit
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluation_env import sandbox_settings  # noqa: E402

if __name__ == "__main__":
    _BOOT_SANDBOX = tempfile.TemporaryDirectory(prefix="mem_bench_boot_")
    atexit.register(_BOOT_SANDBOX.cleanup)
    os.environ.update(sandbox_settings(Path(_BOOT_SANDBOX.name)))

from langgraph.store.memory import InMemoryStore  # noqa: E402

from models.grader import GradingReport, QuestionGrade  # noqa: E402
from models.quiz import Question  # noqa: E402
import services.memory as memory  # noqa: E402
import services.memory_context as mc  # noqa: E402
import services.memory_persist as memory_persist  # noqa: E402
import services.memory_summaries as ms  # noqa: E402
from scripts.store_metrics import CountingStoreProxy as _CountingStoreProxy  # noqa: E402

DEFAULT_SIZES = (100,)

METHODOLOGY: dict[str, str] = {
    "isolation": "Fresh InMemoryStore + TemporaryDirectory via sandbox_settings; no PG/LLM/network/user data.",
    "synthetic_prefill": "Deterministic multi-doc session_sources via InMemoryStore.put (O(N), avoids per-item O(N^2)).",
    "real_commit_sample": "Small fixed sample of memory.commit_learning_memory() measured separately from prefill.",
    "cold_rebuild": "Global+doc summary rebuild from empty cache.",
    "hot_read": "Warm get_user_session_count(global/doc) + get_user_profile + build_returning_context via _CountingStoreProxy.",
    "snapshot": "memory_persist.save_snapshot + fresh-store load_snapshot + restart count/avg parity.",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline long-term memory scale benchmark")
    parser.add_argument("--sizes", nargs="+", type=int, default=list(DEFAULT_SIZES))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--doc-count", type=int, default=4)
    parser.add_argument("--sample-commits", type=int, default=None)
    return parser.parse_args(argv)


def seed_multi_doc_sources(
    inner: InMemoryStore, user_id: str, count: int, *, doc_count: int = 4
) -> dict[str, Any]:
    """Deterministically seed multi-document session_sources and return exact aggregate stats."""
    doc_ids = [f"doc_{i}" for i in range(1, max(1, doc_count) + 1)]
    ns_src = memory._bank_ns(user_id, "session_sources")
    base_ts = datetime(2025, 1, 1, 0, 0, 0)
    doc_counts, doc_scores = {d: 0 for d in doc_ids}, {d: 0.0 for d in doc_ids}
    total_score, sample_bytes, sample_n = 0.0, 0, 0

    for idx in range(1, count + 1):
        doc_id = doc_ids[(idx - 1) % len(doc_ids)]
        dt = base_ts + timedelta(seconds=idx)
        rate = round(((idx % 5) + 1) / 5.0, 2)
        qtype = ("choice", "true_false", "short_answer")[idx % 3]
        brief = {
            "session_id": f"s_{idx:06d}",
            "document_id": doc_id,
            "date": dt.strftime("%Y-%m-%d"),
            "timestamp": dt.strftime("%Y-%m-%dT%H:%M:%S"),
            "correct_rate": rate,
            "question_type": qtype,
            "knowledge_gaps": ["薄弱点A"] if rate < 0.6 else [],
        }
        inner.put(ns_src, brief["session_id"], brief)
        total_score += rate
        doc_counts[doc_id] += 1
        doc_scores[doc_id] += rate
        if count <= 10_000 or idx <= 1000 or idx > count - 1000:
            sample_bytes += len(json.dumps(brief, ensure_ascii=False).encode("utf-8"))
            sample_n += 1

    mastery = {d: round(doc_scores[d] / doc_counts[d], 3) for d in doc_ids if doc_counts[d]}
    if mastery:
        inner.put(memory._bank_ns(user_id, "mastery"), "current", mastery)
    return {
        "count": count,
        "doc_ids": doc_ids,
        "doc_counts": doc_counts,
        "doc_scores": doc_scores,
        "total_score": total_score,
        "expected_avg": round(total_score / count, 3) if count else None,
        "estimated_sources_json_bytes": round(sample_bytes / sample_n * count) if sample_n else 0,
    }


async def _measure_hot_reads(
    proxy: _CountingStoreProxy,
    inner: InMemoryStore,
    uid: str,
    target_doc: str,
    expected_total: int,
    expected_doc: int,
    expected_avg: float | None,
) -> dict[str, Any]:
    g_val = inner.get(memory._bank_ns(uid, ms.GLOBAL_SUMMARY_BANK), "current")
    d_val = inner.get(memory._bank_ns(uid, ms.DOC_SUMMARY_BANK), target_doc)
    g_bytes = len(json.dumps(g_val.value, ensure_ascii=False).encode("utf-8")) if g_val else 0
    d_bytes = len(json.dumps(d_val.value, ensure_ascii=False).encode("utf-8")) if d_val else 0
    proxy.reset_counters()
    t0 = time.perf_counter()
    cnt_global = await memory.get_user_session_count(uid)
    cnt_doc = await memory.get_user_session_count(uid, document_id=target_doc)
    prof = await memory.get_user_profile(uid)
    returning = await mc.build_returning_context(uid, target_doc)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    parity_ok = (
        cnt_global == expected_total
        and cnt_doc == expected_doc
        and prof is not None
        and prof["total_sessions"] == expected_total
        and prof["average_correct_rate"] == expected_avg
        and returning.get("is_returning") is True
        and returning.get("session_count") == expected_total
        and returning.get("document_session_count") == expected_doc
    )
    return {
        "elapsed_ms": elapsed_ms,
        "get_calls": proxy.get_calls,
        "search_calls": proxy.search_calls,
        "scanned_rows": proxy.scanned_rows,
        "full_history_scans": proxy.full_history_scans,
        "global_summary_bytes": g_bytes,
        "doc_summary_bytes": d_bytes,
        "parity_ok": parity_ok,
    }


async def _sample_real_commits(
    uid: str, target_doc: str, base_count: int, n_commits: int
) -> dict[str, Any]:
    latencies_ms: list[float] = []
    for i in range(1, n_commits + 1):
        ok = i % 2 == 1
        q = Question(
            question=f"Synthetic Q{i}",
            options=["A", "B"],
            answer="A",
            explanation="ok",
            source="bench",
            type="choice",
        )
        report = GradingReport(
            session_id=f"real_{base_count}_{i:02d}",
            total=1,
            correct=1 if ok else 0,
            score=1.0 if ok else 0.0,
            grades=[
                QuestionGrade(
                    index=0,
                    question=q.question,
                    user_answer="A" if ok else "B",
                    correct_answer="A",
                    is_correct=ok,
                    knowledge_gap=None if ok else "薄弱点B",
                )
            ],
        )
        t0 = time.perf_counter()
        await memory.commit_learning_memory(uid, report, target_doc, questions=[q])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    post_count = await memory.get_user_session_count(uid)
    return {
        "skipped": False,
        "attempted": n_commits,
        "committed": len(latencies_ms),
        "avg_ms": round(sum(latencies_ms) / len(latencies_ms), 3),
        "max_ms": round(max(latencies_ms), 3),
        "post_commit_count_match": post_count == base_count + n_commits,
    }


async def _measure_snapshot_and_restart(
    uid: str, target_doc: str, snap_path: str
) -> dict[str, Any]:
    async def _stats() -> dict[str, Any]:
        return {
            "total_sessions": await memory.get_user_session_count(uid),
            "doc_sessions": await memory.get_user_session_count(uid, document_id=target_doc),
            "avg_correct_rate": (await memory.get_user_profile(uid) or {}).get(
                "average_correct_rate"
            ),
        }

    before = await _stats()
    t0 = time.perf_counter()
    saved = memory_persist.save_snapshot(snap_path)
    save_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    file_bytes = Path(snap_path).stat().st_size if saved and Path(snap_path).exists() else 0
    memory.store = _CountingStoreProxy(InMemoryStore())
    t1 = time.perf_counter()
    loaded_items = memory_persist.load_snapshot(snap_path)
    reload_ms = round((time.perf_counter() - t1) * 1000.0, 3)
    if not isinstance(memory.store, InMemoryStore):
        raise RuntimeError("snapshot failed to restore a fresh in-memory store")
    reloaded = _CountingStoreProxy(memory.store)
    memory.store = reloaded
    after = await _stats()
    return {
        "skipped": False,
        "saved": saved,
        "save_ms": save_ms,
        "reload_ms": reload_ms,
        "file_bytes": file_bytes,
        "loaded_items": loaded_items,
        "post_restart_full_scans": reloaded.full_history_scans,
        "restart_parity": {
            "count_match": before["total_sessions"] == after["total_sessions"],
            "doc_count_match": before["doc_sessions"] == after["doc_sessions"],
            "avg_match": before["avg_correct_rate"] == after["avg_correct_rate"],
            "before": before,
            "after": after,
        },
    }


async def run_scale_benchmark(
    size: int,
    *,
    doc_count: int = 4,
    sample_commits: int | None = None,
) -> dict[str, Any]:
    if doc_count < 1 or (sample_commits is not None and sample_commits < 0):
        raise ValueError("invalid benchmark parameters")
    if size <= 0:
        raise ValueError("size must be positive")
    uid = f"bench_u_{size}"
    with tempfile.TemporaryDirectory(prefix=f"mem_bench_{size}_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        snap_path = str(tmp_root / "memory_snapshot.json")
        orig_store, orig_db = memory.store, memory.DATABASE_URL
        inner = InMemoryStore()
        proxy = _CountingStoreProxy(inner)
        with (
            patch.dict(os.environ, sandbox_settings(tmp_root), clear=False),
            patch.object(memory_persist, "snapshot_path", return_value=snap_path),
        ):
            memory.store, memory.DATABASE_URL = proxy, None
            try:
                t0 = time.perf_counter()
                prefill = seed_multi_doc_sources(inner, uid, size, doc_count=doc_count)
                prefill_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                target_doc = prefill["doc_ids"][0]
                proxy.reset_counters()
                tc = time.perf_counter()
                await ms.get_or_rebuild_global_summary(uid)
                await ms.get_or_rebuild_doc_summary(uid, target_doc)
                cold_rebuild = {
                    "skipped": False,
                    "elapsed_ms": round((time.perf_counter() - tc) * 1000.0, 3),
                    "get_calls": proxy.get_calls,
                    "search_calls": proxy.search_calls,
                    "scanned_rows": proxy.scanned_rows,
                    "full_history_scans": proxy.full_history_scans,
                }
                hot_read = await _measure_hot_reads(
                    proxy,
                    inner,
                    uid,
                    target_doc,
                    size,
                    prefill["doc_counts"][target_doc],
                    prefill["expected_avg"],
                )
                n_commits = (
                    sample_commits if sample_commits is not None else (3 if size <= 1000 else 1)
                )
                real_commit = (
                    await _sample_real_commits(uid, target_doc, size, n_commits)
                    if n_commits
                    else {
                        "skipped": True,
                        "reason": "sample_commits=0",
                        "attempted": 0,
                        "committed": 0,
                    }
                )
                snapshot = await _measure_snapshot_and_restart(uid, target_doc, snap_path)
                return {
                    "scale": size,
                    "synthetic_prefill": {
                        "count": size,
                        "doc_count": len(prefill["doc_ids"]),
                        "elapsed_ms": prefill_ms,
                        "estimated_sources_json_bytes": prefill["estimated_sources_json_bytes"],
                    },
                    "cold_rebuild": cold_rebuild,
                    "hot_read": hot_read,
                    "real_commit_sample": real_commit,
                    "snapshot": snapshot,
                }
            finally:
                memory.store, memory.DATABASE_URL = orig_store, orig_db


async def run_benchmark(
    sizes: list[int],
    *,
    doc_count: int = 4,
    sample_commits: int | None = None,
) -> dict[str, Any]:
    results = {
        str(size): await run_scale_benchmark(
            size, doc_count=doc_count, sample_commits=sample_commits
        )
        for size in sizes
    }
    return {"methodology": METHODOLOGY, "sizes": list(sizes), "results": results}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = asyncio.run(
        run_benchmark(args.sizes, doc_count=args.doc_count, sample_commits=args.sample_commits)
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    for row in report["results"].values():
        snapshot = row["snapshot"]
        parity = snapshot["restart_parity"]
        if not (
            snapshot["saved"]
            and row["hot_read"]["parity_ok"]
            and row["hot_read"]["full_history_scans"] == 0
            and row["real_commit_sample"].get("post_commit_count_match", True)
            and all(parity[k] for k in ("count_match", "doc_count_match", "avg_match"))
        ):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
