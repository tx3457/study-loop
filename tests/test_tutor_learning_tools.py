from __future__ import annotations

import json
import unittest
from unittest.mock import AsyncMock, patch

from services.tutor_learning_tools import (
    _verified_current_evidence,
    get_learning_evidence,
    get_review_focus,
)


class TutorLearningToolsTest(unittest.IsolatedAsyncioTestCase):
    async def test_learning_evidence_is_current_verified_redacted_and_filtered(self):
        overview = {
            "goals": [
                {
                    "bound_scope": {
                        "document_id": "doc-1",
                        "goal_id": "secret-id",
                        "scope_version": 2,
                    }
                }
            ],
            "recent_evidence": [
                {
                    "evidence_id": "must-not-leak",
                    "concept_label": "递归",
                    "business_date": "2026-12-24",
                    "correct": False,
                    "attribution_status": "historical",
                    "source_kind": "quiz",
                },
                {
                    "question_fingerprint": "must-not-leak",
                    "concept_label": "动态规划",
                    "business_date": "2026-12-25",
                    "correct": True,
                    "hint_status": "shown",
                    "novelty_status": "unseen_before",
                    "attribution_status": "verified",
                    "source_kind": "quiz",
                },
            ],
            "prerequisites": [
                {
                    "status": "confirmed",
                    "prerequisite": {"label": "递归"},
                    "dependent": {"label": "动态规划"},
                    "source_evidence_ids": ["current-id"],
                },
                {
                    "status": "confirmed",
                    "prerequisite": {"label": "旧版基础"},
                    "dependent": {"label": "动态规划"},
                    "source_evidence_ids": ["disputed-id"],
                },
                {
                    "status": "candidate",
                    "prerequisite": {"label": "猜测"},
                    "dependent": {"label": "动态规划"},
                },
            ],
        }
        scoped = {
            "goal_progress": {
                "items": [
                    {
                        "label": "动态规划",
                        "status": "in_progress",
                        "qualifying_evidence_ids": ["secret"],
                    }
                ]
            }
        }
        overview_loader = AsyncMock(side_effect=[overview, scoped])
        verified_loader = AsyncMock(
            return_value=[
                {
                    "evidence_id": "current-id",
                    "document_id": "doc-1",
                    "session_id": "session-1",
                    "question_index": 0,
                    "concept_target": {"label": "动态规划"},
                    "business_date": "2026-12-25",
                    "accepted_at": 2.0,
                    "correct": True,
                    "hint_status": "shown",
                    "novelty_status": "unseen_before",
                    "attribution_status": "verified",
                    "source_kind": "quiz",
                }
            ]
        )
        with (
            patch(
                "services.tutor_learning_tools.get_memory_controls_fail_closed",
                AsyncMock(return_value=({}, False)),
            ),
            patch(
                "services.tutor_learning_tools.learning_knowledge_service.overview", overview_loader
            ),
            patch("services.tutor_learning_tools._verified_current_evidence", verified_loader),
        ):
            raw = await get_learning_evidence("user-1", "doc-1", "动态规划")

        result = json.loads(raw)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(
            result["evidence"],
            [
                {
                    "concept": "动态规划",
                    "date": "2026-12-25",
                    "result": "correct",
                    "hint": "used",
                    "novelty": "new",
                    "material_version": "current",
                }
            ],
        )
        self.assertEqual(
            result["goal_progress"], [{"concept": "动态规划", "status": "in_progress"}]
        )
        self.assertEqual(len(result["confirmed_prerequisites"]), 1)
        self.assertNotIn("secret", raw)
        self.assertNotIn("fingerprint", raw)
        self.assertLessEqual(len(raw.encode("utf-8")), 2500)
        self.assertEqual(overview_loader.await_args_list[0].args, ("user-1",))
        self.assertEqual(
            overview_loader.await_args_list[0].kwargs, {"document_id": "doc-1", "limit": 20}
        )
        verified_loader.assert_awaited_once_with("user-1", "doc-1")

    async def test_learning_evidence_fails_closed_for_controls_and_paused_document(self):
        for controls_result, expected, reason in [
            (({}, True), "unavailable", "controls_unavailable"),
            (
                ({"paused_documents": {"doc-1": {"paused": True}}}, False),
                "paused",
                "personalization_paused",
            ),
        ]:
            with (
                patch(
                    "services.tutor_learning_tools.get_memory_controls_fail_closed",
                    AsyncMock(return_value=controls_result),
                ),
                patch(
                    "services.tutor_learning_tools.learning_knowledge_service.overview", AsyncMock()
                ) as overview,
            ):
                result = json.loads(await get_learning_evidence("user-1", "doc-1"))
            self.assertEqual(result["status"], expected)
            self.assertEqual(result["reason"], reason)
            overview.assert_not_awaited()

    async def test_review_focus_redacts_questions_and_reports_variant_eligibility(self):
        due = [
            {
                "target_id": "due-secret",
                "point": "递归",
                "document_id": "doc-1",
                "due": "2026-12-20",
                "overdue_days": 5,
                "streak": 1,
                "source_error_id": "e1",
            },
            {
                "target_id": "unverified-secret",
                "point": "递归",
                "document_id": "doc-1",
                "due": "2026-12-19",
                "overdue_days": 6,
                "streak": 0,
                "source_error_id": "unverified-error",
            },
            {
                "target_id": "legacy-secret",
                "point": "遗留",
                "document_id": None,
                "due": "2026-12-19",
                "overdue_days": 6,
                "streak": 0,
            },
        ]
        errors = [
            {
                "error_id": "e1",
                "document_id": "doc-1",
                "session_id": "session-1",
                "question_index": 0,
                "knowledge_gap": "递归",
                "question": "private question",
                "correct_answer": "private answer",
                "timestamp": "2026-12-24T10:00:00Z",
            },
            {
                "error_id": "e2",
                "document_id": "doc-1",
                "session_id": "session-2",
                "question_index": 0,
                "knowledge_gap": "其他",
                "question": "other private question",
                "timestamp": "2026-12-23T10:00:00Z",
            },
            {
                "error_id": "e3",
                "document_id": "doc-2",
                "session_id": "session-3",
                "question_index": 0,
                "knowledge_gap": "递归",
                "question": "cross document",
                "timestamp": "2026-12-25T10:00:00Z",
            },
            {
                "error_id": "e4",
                "document_id": "doc-1",
                "session_id": "unmatched-session",
                "question_index": 0,
                "knowledge_gap": "递归",
                "question": "same label but unverified session",
                "timestamp": "2026-12-25T10:00:00Z",
            },
            {
                "error_id": "e5",
                "document_id": "doc-1",
                "session_id": "contradictory-session",
                "question_index": 0,
                "knowledge_gap": "递归",
                "question": "error row conflicts with the verified grade",
                "timestamp": "2026-12-25T11:00:00Z",
            },
        ]

        async def mark_available(_user_id, rows):
            rows[0]["variant_available"] = True

        due_loader = AsyncMock(return_value=due)
        error_loader = AsyncMock(return_value=errors)
        verified_loader = AsyncMock(
            return_value=[
                {
                    "document_id": "doc-1",
                    "session_id": "session-1",
                    "question_index": 0,
                    "concept_target": {"label": "递归"},
                    "correct": False,
                    "attribution_status": "verified",
                    "source_kind": "quiz",
                },
                {
                    "document_id": "doc-1",
                    "session_id": "contradictory-session",
                    "question_index": 0,
                    "concept_target": {"label": "递归"},
                    "correct": True,
                    "attribution_status": "verified",
                    "source_kind": "quiz",
                }
            ]
        )
        with (
            patch(
                "services.tutor_learning_tools.get_memory_controls_fail_closed",
                AsyncMock(return_value=({}, False)),
            ),
            patch("services.tutor_learning_tools.get_due_review_items", due_loader),
            patch("services.tutor_learning_tools.mark_variant_availability", mark_available),
            patch("services.tutor_learning_tools.memory.list_errors", error_loader),
            patch("services.tutor_learning_tools._verified_current_evidence", verified_loader),
        ):
            raw = await get_review_focus("user-1", "doc-1", "递归")

        result = json.loads(raw)
        self.assertEqual(result["due_reviews"][0]["variant_retest_eligible"], True)
        self.assertEqual(result["due_reviews"][0]["basis"], "current_verified_evidence")
        self.assertEqual(result["unverified_due_suppressed"], 1)
        self.assertEqual(
            result["unresolved_errors"],
            {
                "count": 1,
                "latest": "2026-12-24",
                "by_concept": [
                    {
                        "concept": "递归",
                        "count": 1,
                        "source": "stored_error_label",
                        "basis": "same_question_current_verified_evidence",
                    }
                ],
            },
        )
        due_loader.assert_awaited_once_with("user-1", document_id="doc-1", limit=20)
        error_loader.assert_awaited_once_with("user-1", document_id="doc-1", limit=200)
        for forbidden in (
            "private question",
            "private answer",
            "error-secret",
            "due-secret",
            "source_error_id",
        ):
            self.assertNotIn(forbidden, raw)
        self.assertLessEqual(len(raw.encode("utf-8")), 2500)

    async def test_review_focus_suppresses_ignored_and_low_confidence_stem_fallback(self):
        question = "这是一段很长的题干，用于验证截断回退不会被私人导师当作可靠知识点继续输出给模型，并且长度必须超过四十字符"
        errors = [
            {
                "document_id": "doc-1",
                "session_id": "session-fallback",
                "question_index": 0,
                "knowledge_gap": question[:40],
                "question": question,
            },
            {
                "document_id": "doc-1",
                "session_id": "session-ignored",
                "question_index": 0,
                "knowledge_gap": "已忽略",
                "question": "safe",
            },
        ]
        verified = [
            {
                "document_id": "doc-1",
                "session_id": "session-fallback",
                "question_index": 0,
                "concept_target": {"label": question[:40]},
                "correct": False,
            },
            {
                "document_id": "doc-1",
                "session_id": "session-ignored",
                "question_index": 0,
                "concept_target": {"label": "已忽略"},
                "correct": False,
            },
        ]
        controls = {
            "ignored_weak_points": {
                '["doc-1","已忽略"]': {"document_id": "doc-1", "point": "已忽略"}
            }
        }
        with (
            patch(
                "services.tutor_learning_tools.get_memory_controls_fail_closed",
                AsyncMock(return_value=(controls, False)),
            ),
            patch("services.tutor_learning_tools.get_due_review_items", AsyncMock(return_value=[])),
            patch("services.tutor_learning_tools.mark_variant_availability", AsyncMock()),
            patch(
                "services.tutor_learning_tools.memory.list_errors", AsyncMock(return_value=errors)
            ),
            patch(
                "services.tutor_learning_tools._verified_current_evidence",
                AsyncMock(return_value=verified),
            ),
        ):
            result = json.loads(await get_review_focus("user-1", "doc-1"))
        self.assertEqual(result["status"], "empty")
        self.assertEqual(result["unresolved_errors"]["count"], 0)

    async def test_invalid_scope_and_storage_failure_are_explicit(self):
        self.assertEqual(json.loads(await get_review_focus("", "doc-1"))["status"], "disabled")
        controls = AsyncMock(side_effect=RuntimeError("db"))
        with patch("services.tutor_learning_tools.get_memory_controls_fail_closed", controls):
            result = json.loads(await get_review_focus(" user  1 ", " doc  1 "))
        self.assertEqual(result["status"], "unavailable")
        controls.assert_awaited_once_with("user  1")

    async def test_verified_evidence_applies_disputes_and_current_material_filter(self):
        rows = [
            {
                "evidence_id": "disputed",
                "document_id": "doc-1",
                "attribution_status": "verified",
                "source_kind": "quiz",
                "concept_target": {"label": "递归"},
                "session_id": "session-disputed",
                "question_index": 0,
            },
            {
                "evidence_id": "historical",
                "document_id": "doc-1",
                "attribution_status": "historical",
                "source_kind": "quiz",
                "concept_target": {"label": "旧版"},
                "session_id": "session-historical",
                "question_index": 0,
            },
            {
                "evidence_id": "current",
                "document_id": "doc-1",
                "attribution_status": "verified",
                "source_kind": "quiz",
                "concept_target": {"label": "动态规划"},
                "session_id": "session-current",
                "question_index": 0,
            },
        ]
        state = {
            "evidence_attribution_overrides": {
                "disputed": {"document_id": "doc-1", "disputed": True}
            }
        }
        with (
            patch(
                "services.tutor_learning_tools.memory.read_bank_state",
                AsyncMock(return_value=state),
            ),
            patch(
                "services.tutor_learning_tools._default_evidence_loader",
                AsyncMock(return_value=rows),
            ),
        ):
            result = await _verified_current_evidence("user-1", "doc-1")
        self.assertEqual([row["evidence_id"] for row in result], ["current"])

    async def test_review_focus_pauses_and_fails_closed_before_schedule_reads(self):
        due_loader = AsyncMock()
        error_loader = AsyncMock()
        with (
            patch(
                "services.tutor_learning_tools.get_memory_controls_fail_closed",
                AsyncMock(
                    return_value=(
                        {"paused_documents": {"doc-1": {"paused": True}}},
                        False,
                    )
                ),
            ),
            patch("services.tutor_learning_tools.get_due_review_items", due_loader),
            patch("services.tutor_learning_tools.memory.list_errors", error_loader),
        ):
            paused = json.loads(await get_review_focus("user-1", "doc-1"))
        self.assertEqual(paused["status"], "paused")
        due_loader.assert_not_awaited()
        error_loader.assert_not_awaited()

        with (
            patch(
                "services.tutor_learning_tools.get_memory_controls_fail_closed",
                AsyncMock(return_value=({}, False)),
            ),
            patch(
                "services.tutor_learning_tools._verified_current_evidence",
                AsyncMock(side_effect=RuntimeError("evidence unavailable")),
            ),
            patch("services.tutor_learning_tools.get_due_review_items", due_loader),
            patch("services.tutor_learning_tools.memory.list_errors", error_loader),
        ):
            unavailable = json.loads(await get_review_focus("user-1", "doc-1"))
        self.assertEqual(unavailable["status"], "unavailable")
        due_loader.assert_not_awaited()
        error_loader.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
