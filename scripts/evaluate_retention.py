"""Offline delayed retest coverage and accuracy, one observation per learner and concept.

Input is a JSON array with learner, concept, day, form, correct, hinted.
Use stable pseudonyms and scope the concept to the material. The earliest eligible
day counts once. With no within-day ordering, all its eligible forms must pass.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from datetime import date, datetime
from itertools import groupby
from pathlib import Path
from typing import Any

__all__ = ["summarize"]

WINDOW_START = 7
WINDOW_END = 9


def _parse_day(value: str | date) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, str):
        day = date.fromisoformat(value)
        if value != day.isoformat():
            raise ValueError("Expected YYYY-MM-DD")
        return day
    raise TypeError(f"Expected ISO YYYY-MM-DD string or date, got {type(value).__name__}")


def _identifier(value: object) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError("Expected a nonempty, trimmed string identifier")
    return value


def _require_bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"Expected bool for '{field}', got {type(value).__name__}")
    return value


def _result(eligible: int, tested: int, passed: int) -> dict[str, int | float | None]:
    return {
        "eligible": eligible,
        "tested": tested,
        "passed": passed,
        "coverage": tested / eligible if eligible else None,
        "accuracy": passed / tested if tested else None,
    }


def summarize(
    rows: Iterable[Mapping[str, Any]],
    cutoff: str | date | None = None,
) -> dict[str, int | float | None]:
    """Summarize day 7-9 unhinted fresh-form retention over completed 9-day windows."""
    cutoff_day = _parse_day(cutoff) if cutoff is not None else None
    parsed = [
        (
            _identifier(r["learner"]), _identifier(r["concept"]), _parse_day(r["day"]),
            _identifier(r["form"]),
            _require_bool(r["correct"], "correct"),
            _require_bool(r["hinted"], "hinted"),
        )
        for r in rows
    ]
    if not parsed:
        return _result(0, 0, 0)
    if cutoff_day is None:
        cutoff_day = max(item[2] for item in parsed)
    else:
        parsed = [item for item in parsed if item[2] <= cutoff_day]

    by_pair: dict[tuple[str, str], list[tuple[date, str, bool, bool]]] = defaultdict(list)
    for learner, concept, day, form, correct, hinted in parsed:
        by_pair[(learner, concept)].append((day, form, correct, hinted))

    eligible = tested = passed = 0
    for attempts in by_pair.values():
        attempts.sort(key=lambda attempt: attempt[0])
        baseline = attempts[0][0]
        if (cutoff_day - baseline).days < WINDOW_END:
            continue
        eligible += 1
        seen: set[str] = set()
        for day, group in groupby(attempts, key=lambda attempt: attempt[0]):
            delta = (day - baseline).days
            if delta > WINDOW_END:
                break
            batch = list(group)
            # With day-only records, a hinted exposure may have preceded an answer.
            seen.update(form for _, form, _, hinted in batch if hinted)
            if delta >= WINDOW_START:
                answers = [correct for _, form, correct, _ in batch if form not in seen]
                if answers:
                    tested += 1
                    passed += int(all(answers))
                    break
            seen.update(form for _, form, _, _ in batch)

    return _result(eligible, tested, passed)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Local, de-identified JSON array")
    parser.add_argument("--cutoff", help="Observation horizon YYYY-MM-DD (default: latest input date)")
    args = parser.parse_args(argv)
    try:
        rows = json.loads(args.input.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError
        result = summarize(rows, args.cutoff)
    except (OSError, KeyError, TypeError, ValueError):
        parser.error("Cannot read attempt records. Check input, required fields and dates.")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
