"""Large synthetic history with early successes and a late correction."""
import asyncio
import json
from unittest.mock import AsyncMock, patch

import pytest

from services.learning_evidence import LearningEvidenceStore
from services.learning_knowledge import _default_evidence_loader, compute_goal_progress


def test_recent_window_keeps_latest_failure_and_goal_verification_keeps_older_concepts(tmp_path):
    store = LearningEvidenceStore(sqlite_path=str(tmp_path / "history.sqlite3"))
    store._ensure_schema()
    concepts = [{"concept_id": str(i), "label": f"概念{i}"} for i in range(100)]
    scope = {"goal_id": "g", "scope_version": 1, "concepts": concepts}

    def rows():
        for i in range(10_000):
            concept = {**concepts[i // 100], "document_version": "v1"}
            yield (
                f"ev{i}", "learner", f"s{i}", "doc", 0, f"form{i}", json.dumps(concept),
                "g", 1, f"2026-12-{1 + i % 2:02}", i + 1, i != 9999, "seen", "none_recorded",
                "verified", "unseen_before", "quiz", 1,
            )

    # One SQLite transaction lets this exercise the real indexed read path cheaply.
    with store._transaction(write=True) as connection:
        connection.executemany(
            """INSERT INTO studyloop_learning_evidence (
                evidence_id, subject, session_id, document_id, question_index, question_fingerprint,
                concept_target_json, goal_id, scope_version, business_date, accepted_at, correct,
                exposure_status, hint_status, attribution_status, novelty_status, source_kind, trace_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            rows(),
        )

    async def run():
        recent = await store.list_learning_evidence("learner", document_id="doc", limit=5)
        assert [row["evidence_id"] for row in recent] == [f"ev{i}" for i in range(9995, 10_000)]
        assert recent[-1]["correct"] is False
        with pytest.raises(ValueError):
            await store.list_learning_evidence("learner", document_id="doc", limit=None)
        with (
            patch("services.learning_evidence.learning_evidence_store", store),
            patch("services.practice.list_documents", AsyncMock(return_value={"doc": "v1"})),
        ):
            full = await _default_evidence_loader(
                "learner", document_id="doc", goal_id="g", scope_version=1,
            )
            assert len(full) == 10_000
            assert await _default_evidence_loader(
                "learner", document_id="doc", goal_id="g", scope_version=2,
            ) == []
        result = compute_goal_progress(scope, full)
        assert result["verified"] == 99
        assert result["items"][-1]["status"] == "needs_retest"
        assert compute_goal_progress(scope, list(reversed(full))) == result

    asyncio.run(run())
