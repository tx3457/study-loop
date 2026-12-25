from __future__ import annotations

import json
import unittest
from unittest.mock import AsyncMock, patch

from services.tutor_comparison import compare_attempts


def _row(
    evidence_id: str,
    *,
    concept_id: str = "concept-dp-private",
    label: str = "动态规划",
    session_id: str,
    accepted_at: float,
    date: str,
    correct: bool,
    fingerprint: str,
    hint: str = "none_recorded",
    novelty: str = "unseen_before",
    attribution: str = "verified",
    source_kind: str = "quiz",
) -> dict:
    return {
        "evidence_id": evidence_id,
        "document_id": "doc-private",
        "session_id": session_id,
        "question_index": 0,
        "business_date": date,
        "accepted_at": accepted_at,
        "correct": correct,
        "concept_id": concept_id,
        "concept_label": label,
        "attribution_status": attribution,
        "hint_status": hint,
        "novelty_status": novelty,
        "question_fingerprint": fingerprint,
        "source_kind": source_kind,
        "question": "private question must not leak",
        "answer": "private answer must not leak",
        "thread_id": "private thread must not leak",
    }


class TutorComparisonTest(unittest.IsolatedAsyncioTestCase):
    async def test_uses_two_latest_sessions_and_mixed_session_prefers_error(self):
        rows = [
            _row(
                "ev-old",
                session_id="session-old",
                accepted_at=1,
                date="2026-12-20",
                correct=True,
                fingerprint="fingerprint-old",
            ),
            _row(
                "ev-mid-wrong",
                session_id="session-mid",
                accepted_at=2,
                date="2026-12-22",
                correct=False,
                fingerprint="fingerprint-mid-wrong",
                hint="shown",
                novelty="previously_seen",
            ),
            _row(
                "ev-mid-correct",
                session_id="session-mid",
                accepted_at=30,
                date="2026-12-22",
                correct=True,
                fingerprint="fingerprint-mid-correct",
            ),
            _row(
                "ev-new",
                session_id="session-new",
                accepted_at=4,
                date="2026-12-24",
                correct=False,
                fingerprint="fingerprint-new",
            ),
            _row(
                "ev-disputed",
                session_id="session-disputed",
                accepted_at=5,
                date="2026-12-25",
                correct=True,
                fingerprint="fingerprint-disputed",
                attribution="disputed",
            ),
        ]
        with (
            patch(
                "services.tutor_comparison.get_memory_controls_fail_closed",
                AsyncMock(return_value=({}, False)),
            ),
            patch(
                "services.tutor_comparison.learning_knowledge_service.overview",
                AsyncMock(return_value={"recent_evidence": rows}),
            ),
        ):
            raw = await compare_attempts("private-user", "doc-private", "动态规划")

        result = json.loads(raw)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["filter"], "exact_label")
        self.assertEqual(
            result["attempts"],
            [
                {
                    "date": "2026-12-22",
                    "result": "incorrect",
                    "hint": "used",
                    "novelty": "seen_before",
                },
                {
                    "date": "2026-12-24",
                    "result": "incorrect",
                    "hint": "none",
                    "novelty": "new",
                },
            ],
        )
        self.assertEqual(result["comparison"]["day_relation"], "cross_day")
        self.assertEqual(result["comparison"]["question_relation"], "different_questions")
        self.assertEqual(result["comparison"]["pattern"], "both_incorrect")
        self.assertTrue(result["comparison"]["repeated_error"])
        self.assertIn("追问", result["teaching_action"])
        for secret in (
            "private-user",
            "doc-private",
            "session-",
            "fingerprint-",
            "ev-",
            "private question",
            "private answer",
            "private thread",
            "concept-dp-private",
        ):
            self.assertNotIn(secret, raw)
        self.assertLessEqual(len(raw.encode("utf-8")), 1500)

    async def test_empty_filter_selects_latest_comparable_original_concept(self):
        rows = [
            _row(
                "dp-1",
                session_id="dp-s1",
                accepted_at=1,
                date="2026-12-20",
                correct=False,
                fingerprint="dp-f1",
            ),
            _row(
                "dp-2",
                session_id="dp-s2",
                accepted_at=2,
                date="2026-12-21",
                correct=True,
                fingerprint="dp-f2",
            ),
            _row(
                "rec-1",
                concept_id="concept-rec",
                label="递归",
                session_id="rec-s1",
                accepted_at=8,
                date="2026-12-24",
                correct=True,
                fingerprint="rec-f1",
            ),
            _row(
                "rec-2",
                concept_id="concept-rec",
                label="递归",
                session_id="rec-s2",
                accepted_at=9,
                date="2026-12-25",
                correct=True,
                fingerprint="rec-f2",
            ),
            # A matching label with a different original concept id must not be
            # merged into the pair above.
            _row(
                "rec-other",
                concept_id="concept-rec-other",
                label="递归",
                session_id="rec-s3",
                accepted_at=10,
                date="2026-12-25",
                correct=False,
                fingerprint="rec-f3",
            ),
        ]
        with (
            patch(
                "services.tutor_comparison.get_memory_controls_fail_closed",
                AsyncMock(return_value=({}, False)),
            ),
            patch(
                "services.tutor_comparison.learning_knowledge_service.overview",
                AsyncMock(return_value={"recent_evidence": rows}),
            ),
        ):
            result = json.loads(await compare_attempts("user", "doc"))

        self.assertEqual(result["concept"], "递归")
        self.assertEqual(result["filter"], "recent_comparable")
        self.assertEqual(result["comparison"]["pattern"], "both_correct")

    async def test_same_day_repeated_question_is_explicitly_limited(self):
        rows = [
            _row(
                "ev-1",
                session_id="s1",
                accepted_at=1,
                date="2026-12-25",
                correct=False,
                fingerprint="same",
                hint="unknown",
                novelty="unknown",
            ),
            _row(
                "ev-2",
                session_id="s2",
                accepted_at=2,
                date="2026-12-25",
                correct=True,
                fingerprint="same",
            ),
        ]
        with (
            patch(
                "services.tutor_comparison.get_memory_controls_fail_closed",
                AsyncMock(return_value=({}, False)),
            ),
            patch(
                "services.tutor_comparison.learning_knowledge_service.overview",
                AsyncMock(return_value={"recent_evidence": rows}),
            ),
        ):
            result = json.loads(await compare_attempts("user", "doc", "动态规划"))

        comparison = result["comparison"]
        self.assertEqual(comparison["day_relation"], "same_day")
        self.assertEqual(comparison["question_relation"], "repeated_question")
        self.assertEqual(
            comparison["limitations"],
            ["not_cross_day", "repeated_question", "hint_record_unknown"],
        )
        self.assertIn("不能证明掌握", result["teaching_action"])

    async def test_different_concept_ids_and_invalid_evidence_are_not_comparable(self):
        rows = [
            _row(
                "ev-1",
                concept_id="original-a",
                session_id="s1",
                accepted_at=1,
                date="2026-12-20",
                correct=False,
                fingerprint="f1",
            ),
            _row(
                "ev-2",
                concept_id="original-b",
                session_id="s2",
                accepted_at=2,
                date="2026-12-21",
                correct=True,
                fingerprint="f2",
            ),
            _row(
                "ev-historical",
                concept_id="original-a",
                session_id="s3",
                accepted_at=3,
                date="2026-12-22",
                correct=True,
                fingerprint="f3",
                attribution="historical",
                source_kind="historical",
            ),
        ]
        with (
            patch(
                "services.tutor_comparison.get_memory_controls_fail_closed",
                AsyncMock(return_value=({}, False)),
            ),
            patch(
                "services.tutor_comparison.learning_knowledge_service.overview",
                AsyncMock(return_value={"recent_evidence": rows}),
            ),
        ):
            result = json.loads(await compare_attempts("user", "doc", "动态规划"))

        self.assertEqual(result["status"], "empty")
        self.assertEqual(result["reason"], "insufficient_comparable_evidence")
        self.assertEqual(result["attempts"], [])

    async def test_privacy_controls_fail_closed_before_evidence_read(self):
        cases = [
            (({}, True), "unavailable", ""),
            (
                ({"paused_documents": {"doc": {"paused": True}}}, False),
                "paused",
                "",
            ),
            (
                (
                    {
                        "ignored_weak_points": {
                            '["doc","动态规划"]': {
                                "document_id": "doc",
                                "point": "动态规划",
                            }
                        }
                    },
                    False,
                ),
                "empty",
                "动态规划",
            ),
        ]
        for controls_result, expected, concept in cases:
            with self.subTest(expected=expected):
                with (
                    patch(
                        "services.tutor_comparison.get_memory_controls_fail_closed",
                        AsyncMock(return_value=controls_result),
                    ),
                    patch(
                        "services.tutor_comparison.learning_knowledge_service.overview",
                        AsyncMock(),
                    ) as overview,
                ):
                    result = json.loads(await compare_attempts("user", "doc", concept))
                self.assertEqual(result["status"], expected)
                overview.assert_not_awaited()

    async def test_invalid_scope_and_store_failure_are_explicit(self):
        self.assertEqual(
            json.loads(await compare_attempts("", "doc"))["status"],
            "unavailable",
        )
        with patch(
            "services.tutor_comparison.get_memory_controls_fail_closed",
            AsyncMock(side_effect=RuntimeError("private database detail")),
        ):
            raw = await compare_attempts("user", "doc")
        self.assertEqual(json.loads(raw)["status"], "unavailable")
        self.assertNotIn("private database detail", raw)

    async def test_scope_ids_are_passed_without_whitespace_rewriting(self):
        controls = AsyncMock(return_value=({}, False))
        overview = AsyncMock(return_value={"recent_evidence": []})
        with (
            patch(
                "services.tutor_comparison.get_memory_controls_fail_closed",
                controls,
            ),
            patch(
                "services.tutor_comparison.learning_knowledge_service.overview",
                overview,
            ),
        ):
            await compare_attempts("user  id", "doc  id")

        controls.assert_awaited_once_with("user  id")
        overview.assert_awaited_once_with("user  id", document_id="doc  id", limit=100)


if __name__ == "__main__":
    unittest.main()
