"""Evaluate synthetic learner-memory context and quiz inputs in an isolated process."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import contextlib
import json
import os
import sys
import tempfile
import time
from datetime import date, timedelta
from fractions import Fraction
from pathlib import Path
from typing import Any
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CASES_PATH = REPO_ROOT / "evaluation" / "learner_memory" / "cases.json"
MODES = ("none", "history", "basic", "full")
METRIC_NAMES = (
    "recall",
    "preference_adherence",
    "cross_doc_contamination",
    "weak_point_target_coverage",
    "stale_info_usage",
    "correction_success",
)
_DIFFICULTY_SCORE = {"easy": 0.2, "medium": 0.5, "hard": 0.8}
_CONTRACT_RULES = {
    "recall": 1.0,
    "preference_adherence": 1.0,
    "cross_doc_contamination": 0.0,
    "weak_point_target_coverage": 1.0,
    "stale_info_usage": 0.0,
    "correction_success": 1.0,
}
SCOPE_NOTICE = (
    "Deterministic offline evaluation of memory context visibility and quiz "
    "generation inputs. Live model adoption and student outcomes are outside its scope."
)


def _ensure_repo_on_path() -> None:
    root_str = str(REPO_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def estimate_tokens(text: str) -> int:
    from services.context_control import _estimate_text_tokens

    return _estimate_text_tokens(text)


def _ratio(num: int, den: int) -> dict[str, Any]:
    return {"numerator": num, "denominator": den, "rate": round(num / den, 4) if den > 0 else None}


def load_cases(cases_path: Path | str | None = None) -> list[dict[str, Any]]:
    path = Path(cases_path) if cases_path is not None else DEFAULT_CASES_PATH
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = payload.get("cases") if isinstance(payload, dict) else payload
    if not isinstance(cases, list):
        raise ValueError("cases file must contain a list of cases")
    return cases


@contextlib.contextmanager
def _isolated_store():
    from langgraph.store.memory import InMemoryStore
    import services.memory as memory

    with patch.object(memory, "store", InMemoryStore()), patch.object(memory, "DATABASE_URL", None):
        yield


async def _seed_case(case: dict[str, Any]) -> None:
    from models.grader import GradingReport, QuestionGrade
    import services.concept_identity as concept_identity
    import services.learner_preferences as lp
    import services.memory as memory
    import services.srs as srs

    user_id = str(case["user_id"])
    for sess in case.get("sessions") or []:
        gaps = list(sess.get("wrong_gaps") or [])
        score = Fraction(str(sess.get("score", 0)))
        if not gaps or not 0 <= score < 1 or score.denominator > 100:
            raise ValueError("expected a synthetic score in [0, 1) and one or more gaps")
        wrong_per_group = score.denominator - score.numerator
        groups = (len(gaps) + wrong_per_group - 1) // wrong_per_group
        wrong, total = groups * wrong_per_group, groups * score.denominator
        grades = [
            QuestionGrade(
                index=idx,
                question=f"Synthetic Q{idx}",
                user_answer="wrong" if idx < wrong else "right",
                correct_answer="right",
                is_correct=idx >= wrong,
                knowledge_gap=gaps[idx % len(gaps)] if idx < wrong else None,
            )
            for idx in range(total)
        ]
        report = GradingReport(
            session_id=str(sess["session_id"]),
            total=total,
            correct=total - wrong,
            score=float(score),
            grades=grades,
        )
        await memory.commit_learning_memory(user_id, report, str(sess["document_id"]))
        if "due_days_ago" in sess and gaps:
            due_ref = date.today() - timedelta(days=int(sess["due_days_ago"]))
            await srs.update_after_session(
                user_id, str(sess["document_id"]), [], gaps, today=due_ref
            )

    for alias in case.get("aliases") or []:
        await concept_identity.register_confirmed_alias(
            user_id,
            document_id=str(alias["document_id"]),
            canonical_name=str(alias["canonical_name"]),
            alias_text=str(alias["alias_text"]),
        )

    pref_rev = 0
    for pref in case.get("preferences") or []:
        res = await lp.update_declared_preferences(
            user_id,
            scope=str(pref["scope"]),
            document_id=pref.get("document_id"),
            expected_revision=pref_rev,
            set_preferences=pref.get("set"),
            unset_keys=pref.get("unset"),
            expires_at=pref.get("expires_at"),
        )
        pref_rev = int(res["revision"])

    ctrl_rev = 0
    for ctrl in case.get("controls") or []:
        res = await lp.update_memory_controls(
            user_id,
            expected_revision=ctrl_rev,
            pause_document_id=ctrl.get("pause_document_id"),
            resume_document_id=ctrl.get("resume_document_id"),
            ignore_weak_points=ctrl.get("ignore_weak_points"),
            restore_weak_points=ctrl.get("restore_weak_points"),
        )
        ctrl_rev = int(res["revision"])


async def _run_mode(mode: str, case: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    import services.memory as memory
    import services.memory_context as mc
    import services.session as session_svc

    user_id, doc_id = str(case["user_id"]), str(case["document_id"])
    req = case.get("request") or {}
    req_diff = str(req.get("difficulty", "medium"))
    req_type = str(req.get("question_type", "choice"))
    neutral_opts = {
        "difficulty": req_diff,
        "question_type": req_type,
        "difficulty_score": _DIFFICULTY_SCORE.get(req_diff, 0.5),
        "weak_points": [],
        "prompt_safe_hints": {},
    }

    if mode == "none":
        return "", neutral_opts
    if mode == "history":
        turns = case.get("dialogue_history") or []
        return "\n".join(f"{t['role']}: {t['content']}" for t in turns), neutral_opts
    if mode == "basic":
        mastery = await memory.get_mastery(user_id, doc_id)
        raw_weak = await memory.get_weak_points(user_id, doc_id)
        lines = []
        if isinstance(mastery, (int, float)):
            lines.append(f"- 掌握度：{doc_id}={mastery:.0%}")
        if raw_weak:
            lines.append("- 薄弱点：" + "、".join(raw_weak[:5]))
        text = ("【基础画像】\n" + "\n".join(lines)) if lines else ""
        score = (
            round(min(mastery + 0.15, 1.0), 2)
            if isinstance(mastery, (int, float))
            else neutral_opts["difficulty_score"]
        )
        return text, {**neutral_opts, "difficulty_score": score, "weak_points": list(raw_weak)}
    if mode == "full":
        card = await mc.build_profile_card(user_id, document_id=doc_id)
        returning = await mc.build_returning_context(user_id, doc_id)
        welcome = returning.get("welcome_msg") if returning.get("is_returning") else ""
        text = mc.build_memory_context_block("\n\n".join(p for p in (card, welcome) if p))
        opts = await session_svc.resolve_quiz_generation_options(
            user_id,
            doc_id,
            difficulty=req_diff,
            question_type=req_type,
            difficulty_explicit=bool(req.get("difficulty_explicit", False)),
            type_explicit=bool(req.get("type_explicit", False)),
        )
        return text, opts
    raise ValueError(f"unsupported mode: {mode}")


def _score_case(exp: dict[str, Any], ctx: str, opts: dict[str, Any]) -> dict[str, dict[str, Any]]:
    weak = list(opts.get("weak_points") or [])
    hints = dict(opts.get("prompt_safe_hints") or {})
    opt_tokens = [
        str(opts.get("difficulty") or ""),
        str(opts.get("question_type") or ""),
        *weak,
        *(str(v) for v in hints.values()),
    ]

    must_recall = list(exp.get("must_recall") or [])
    exp_prefs = dict(exp.get("expected_preferences") or {})
    forbidden = list(exp.get("forbidden_cross_doc") or [])
    exp_targets = list(exp.get("expected_weak_targets") or [])
    stale = list(exp.get("stale_tokens") or [])
    checks = list(exp.get("correction_checks") or [])

    pref_hits = sum(
        1
        for k, v in exp_prefs.items()
        if (opts.get(k) if k in ("difficulty", "question_type") else hints.get(k)) == v
    )
    corr_hits = sum(
        1
        for chk in checks
        if (
            "absent" not in chk
            or (str(chk["absent"]) not in ctx and str(chk["absent"]) not in weak)
        )
        and ("present" not in chk or (str(chk["present"]) in ctx and str(chk["present"]) in weak))
    )
    return {
        "recall": _ratio(sum(1 for t in must_recall if t in ctx), len(must_recall)),
        "preference_adherence": _ratio(pref_hits, len(exp_prefs)),
        "cross_doc_contamination": _ratio(
            sum(1 for t in forbidden if t in ctx or t in weak), len(forbidden)
        ),
        "weak_point_target_coverage": _ratio(
            sum(1 for t in exp_targets if t in weak), len(exp_targets)
        ),
        "stale_info_usage": _ratio(
            sum(1 for t in stale if t in ctx or any(t in item for item in opt_tokens)), len(stale)
        ),
        "correction_success": _ratio(corr_hits, len(checks)),
    }


def _check_full_contracts(full_metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    failures = [
        {
            "metric": k,
            "expected": exp,
            "actual": full_metrics[k]["rate"],
            "numerator": full_metrics[k]["numerator"],
            "denominator": full_metrics[k]["denominator"],
        }
        for k, exp in _CONTRACT_RULES.items()
        if not full_metrics[k]["denominator"]
        or full_metrics[k]["numerator"] != exp * full_metrics[k]["denominator"]
    ]
    return {"passed": not failures, "failures": failures}


async def _evaluate_async(cases: list[dict[str, Any]]) -> dict[str, Any]:
    t_total = time.perf_counter()
    seed_ms, score_ms = 0.0, 0.0
    modes_ms = {m: 0.0 for m in MODES}
    totals = {m: {k: [0, 0] for k in METRIC_NAMES} for m in MODES}
    token_totals = {m: 0 for m in MODES}
    case_reports: list[dict[str, Any]] = []

    for case in cases:
        with _isolated_store():
            t0 = time.perf_counter()
            await _seed_case(case)
            seed_ms += (time.perf_counter() - t0) * 1000.0
            exp = case.get("expectations") or {}
            per_mode: dict[str, Any] = {}
            for mode in MODES:
                tm = time.perf_counter()
                ctx, opts = await _run_mode(mode, case)
                modes_ms[mode] += (time.perf_counter() - tm) * 1000.0
                ts = time.perf_counter()
                metrics = _score_case(exp, ctx, opts)
                score_ms += (time.perf_counter() - ts) * 1000.0
                tokens = estimate_tokens(ctx)
                token_totals[mode] += tokens
                for name, vals in metrics.items():
                    totals[mode][name][0] += vals["numerator"]
                    totals[mode][name][1] += vals["denominator"]
                per_mode[mode] = {"context_tokens": tokens, "metrics": metrics}
            case_reports.append({"id": case["id"], "modes": per_mode})

    n = len(cases)
    mode_summaries = {
        m: {
            "total_context_tokens": token_totals[m],
            "avg_context_tokens": round(token_totals[m] / n, 2) if n else None,
            "metrics": {k: _ratio(totals[m][k][0], totals[m][k][1]) for k in METRIC_NAMES},
        }
        for m in MODES
    }
    return {
        "scope_notice": SCOPE_NOTICE,
        "case_count": n,
        "modes": mode_summaries,
        "contracts": _check_full_contracts(mode_summaries["full"]["metrics"]),
        "stage_timings_ms": {
            "seed_ms": round(seed_ms, 3),
            "modes_ms": {m: round(v, 3) for m, v in modes_ms.items()},
            "score_ms": round(score_ms, 3),
            "total_ms": round((time.perf_counter() - t_total) * 1000.0, 3),
        },
        "cases": case_reports,
    }


def run_evaluation(
    *, cases: list[dict[str, Any]] | None = None, cases_path: Path | str | None = None
) -> dict[str, Any]:
    t0 = time.perf_counter()
    loaded = list(cases) if cases is not None else load_cases(cases_path)
    load_ms = (time.perf_counter() - t0) * 1000.0
    _ensure_repo_on_path()
    from scripts.evaluation_env import sandbox_settings

    if len({case["id"] for case in loaded}) != len(loaded):
        raise ValueError("case IDs must be unique")
    with tempfile.TemporaryDirectory(prefix="studyloop-memory-") as folder:
        with patch.dict(os.environ, sandbox_settings(Path(folder))):
            report = asyncio.run(_evaluate_async(loaded))
    report["fixture_sha256"] = hashlib.sha256(
        json.dumps(loaded, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    report["stage_timings_ms"]["load_cases_ms"] = round(load_ms, 3)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic learner-memory evaluation.")
    parser.add_argument("--output", type=str, default=None, help="Write JSON report to PATH.")
    parser.add_argument("--cases", type=str, default=None, help="Optional path to cases JSON.")
    args = parser.parse_args(argv)

    report = run_evaluation(cases_path=args.cases)

    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(serialized + "\n", encoding="utf-8")
    else:
        print(serialized)
    return 0 if report["contracts"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
