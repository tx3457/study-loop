import unittest
from datetime import date
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException

from routers import user as user_router
from services import concept_identity, learner_preferences, memory
from services.concept_progress import build_concept_progress
from services.srs import apply_session_review_observations, encode_schedule_key


def _observation(
    *,
    key: str,
    point: str,
    document_id: str,
    session_id: str,
    day: str,
    passed: bool,
    evidence_kind: str = "original",
) -> dict:
    return {
        "schedule_key": key,
        "kind": "concept",
        "point": point,
        "document_id": document_id,
        "source_error_id": None,
        "session_id": session_id,
        "rule_version": 1,
        "observed_at": f"{day}T09:00:00+00:00",
        "review_date": day,
        "min_question_index": 0,
        "passed": passed,
        "quality": 4 if passed else 2,
        "evidence_kind": evidence_kind,
    }


class TestConceptProgress(unittest.IsolatedAsyncioTestCase):
    def test_progress_uses_conservative_evidence_levels_and_latest_failure_rolls_back(self):
        document_id = "evidence-levels.pdf"

        def item(point: str) -> dict:
            return {
                "point": point,
                "document_id": document_id,
                "due": "2026-12-08",
                "last": "2026-12-03",
                "n": 1,
            }

        def observations(key: str, point: str, rows: list[tuple[str, str, bool, str]]) -> dict:
            return {
                session_id: _observation(
                    key=key,
                    point=point,
                    document_id=document_id,
                    session_id=session_id,
                    day=day,
                    passed=passed,
                    evidence_kind=evidence_kind,
                )
                for session_id, day, passed, evidence_kind in rows
            }

        points = {
            name: encode_schedule_key(document_id, name)
            for name in (
                "未验证概念",
                "待巩固概念",
                "初步理解概念",
                "跨日通过概念",
                "跨日变式概念",
                "失败回退概念",
            )
        }
        state = {
            "items": {key: item(point) for point, key in points.items()},
            "_observations": {
                points["待巩固概念"]: observations(
                    points["待巩固概念"],
                    "待巩固概念",
                    [("needs-1", "2026-12-01", False, "original")],
                ),
                # A same-day variant is still only initial evidence; it is not
                # cross-day transfer merely because it used a new wording.
                points["初步理解概念"]: observations(
                    points["初步理解概念"],
                    "初步理解概念",
                    [("initial-1", "2026-12-01", True, "variant")],
                ),
                points["跨日通过概念"]: observations(
                    points["跨日通过概念"],
                    "跨日通过概念",
                    [
                        ("cross-1", "2026-12-01", False, "original"),
                        ("cross-2", "2026-12-02", True, "original"),
                    ],
                ),
                points["跨日变式概念"]: observations(
                    points["跨日变式概念"],
                    "跨日变式概念",
                    [
                        ("transfer-1", "2026-12-01", True, "original"),
                        ("transfer-2", "2026-12-02", True, "variant"),
                    ],
                ),
                points["失败回退概念"]: observations(
                    points["失败回退概念"],
                    "失败回退概念",
                    [
                        ("rollback-1", "2026-12-01", True, "original"),
                        ("rollback-2", "2026-12-02", True, "variant"),
                        ("rollback-3", "2026-12-03", False, "variant"),
                    ],
                ),
            },
        }

        rows = build_concept_progress(state, {}, today=date(2026, 12, 7))
        by_point = {row["point"]: row for row in rows}
        assert {
            point: row["learning_status"] for point, row in by_point.items()
        } == {
            "未验证概念": "unverified",
            "待巩固概念": "needs_reinforcement",
            "初步理解概念": "initial_understanding",
            "跨日通过概念": "cross_day_passed",
            "跨日变式概念": "cross_day_variant_passed",
            "失败回退概念": "needs_reinforcement",
        }
        assert by_point["失败回退概念"]["latest_observation_passed"] is False
        assert by_point["初步理解概念"]["cross_day_variant_pass_count"] == 0

    async def test_progress_merges_aliases_dedupes_sessions_and_labels_strong_evidence(self):
        user_id, document_id = "progress-alias-user", "algorithms.pdf"
        await concept_identity.register_confirmed_alias(
            user_id,
            document_id=document_id,
            canonical_name="动态规划",
            alias_text="DP",
        )
        dp_key = encode_schedule_key(document_id, "DP")
        canonical_key = encode_schedule_key(document_id, "动态规划")

        await apply_session_review_observations(
            user_id,
            "same-day-wrong",
            [
                _observation(
                    key=dp_key,
                    point="DP",
                    document_id=document_id,
                    session_id="same-day-wrong",
                    day="2026-12-01",
                    passed=False,
                )
            ],
        )
        await apply_session_review_observations(
            user_id,
            "same-day-original",
            [
                _observation(
                    key=canonical_key,
                    point="动态规划",
                    document_id=document_id,
                    session_id="same-day-original",
                    day="2026-12-01",
                    passed=True,
                )
            ],
        )
        # Two alias-bound questions in one session count as one evidence event.
        await apply_session_review_observations(
            user_id,
            "cross-day-variant",
            [
                _observation(
                    key=dp_key,
                    point="DP",
                    document_id=document_id,
                    session_id="cross-day-variant",
                    day="2026-12-03",
                    passed=True,
                    evidence_kind="variant",
                ),
                _observation(
                    key=canonical_key,
                    point="动态规划",
                    document_id=document_id,
                    session_id="cross-day-variant",
                    day="2026-12-03",
                    passed=True,
                    evidence_kind="variant",
                ),
            ],
        )

        state = await memory.read_bank_state(user_id, "review_schedule")
        controls, unavailable = await learner_preferences.get_memory_controls_fail_closed(user_id)
        assert unavailable is False
        rows = build_concept_progress(state, controls, today=date(2026, 12, 7))
        assert rows[0]["last_seven_days"] == {"attempts": 3, "passed": 2, "variants": 1}
        following_week = build_concept_progress(state, controls, today=date(2026, 12, 9))
        assert following_week[0]["last_seven_days"] == {"attempts": 1, "passed": 1, "variants": 1}

        assert len(rows) == 1
        row = rows[0]
        assert row["point"] == "动态规划"
        assert row["evidence_session_count"] == 3
        assert row["evidence_day_count"] == 2
        assert row["variant_pass_count"] == 1
        assert row["cross_day_pass_count"] == 1
        assert row["cross_day_variant_pass_count"] == 1
        assert row["learning_status"] == "cross_day_variant_passed"
        assert row["latest_observation_passed"] is True
        assert row["evidence_status"] == "cross_day_variant_verified"
        assert row["recent_evidence"][0] == {
            "session_id": "cross-day-variant",
            "passed": True,
            "observed_at": "2026-12-03T09:00:00+00:00",
            "review_date": "2026-12-03",
            "evidence_kind": "variant",
            "timing": "cross_day",
        }

    async def test_progress_exposes_ignore_and_pause_without_erasing_evidence(self):
        user_id, document_id = "progress-controls-user", "calculus.pdf"
        key = encode_schedule_key(document_id, "链式法则")
        await apply_session_review_observations(
            user_id,
            "first-attempt",
            [
                _observation(
                    key=key,
                    point="链式法则",
                    document_id=document_id,
                    session_id="first-attempt",
                    day="2026-12-01",
                    passed=False,
                )
            ],
        )
        await learner_preferences.update_memory_controls(
            user_id,
            expected_revision=0,
            ignore_weak_points=[{"document_id": document_id, "point": "链式法则"}],
            idempotency_key="progress-ignore",
        )
        state = await memory.read_bank_state(user_id, "review_schedule")
        controls, unavailable = await learner_preferences.get_memory_controls_fail_closed(user_id)
        assert unavailable is False
        ignored = build_concept_progress(state, controls)[0]
        assert ignored["status"] == "ignored"
        assert ignored["evidence_session_count"] == 1
        assert ignored["action_ref"] == {
            "document_id": document_id,
            "point": "链式法则",
        }

        await learner_preferences.update_memory_controls(
            user_id,
            expected_revision=1,
            pause_document_id=document_id,
            idempotency_key="progress-pause",
        )
        controls, unavailable = await learner_preferences.get_memory_controls_fail_closed(user_id)
        assert unavailable is False
        paused = build_concept_progress(state, controls)[0]
        assert paused["status"] == "paused"
        assert paused["evidence_session_count"] == 1

    async def test_due_response_contains_bounded_progress_and_fails_closed_on_controls_fault(self):
        user_id, document_id = "progress-route-user", "networks.pdf"
        key = encode_schedule_key(document_id, "拥塞控制")
        await apply_session_review_observations(
            user_id,
            "route-session",
            [
                _observation(
                    key=key,
                    point="拥塞控制",
                    document_id=document_id,
                    session_id="route-session",
                    day="2026-12-01",
                    passed=False,
                )
            ],
        )

        response = await user_router.due_reviews(user_id, limit=20, subject=user_id)
        assert response["concept_progress"]["total"] == 1
        assert response["concept_progress"]["items"][0]["point"] == "拥塞控制"
        assert response["concept_progress"]["control_revision"] == 0

        with patch.object(
            user_router,
            "get_memory_controls_fail_closed",
            AsyncMock(return_value=({}, True)),
        ):
            with self.assertRaises(HTTPException) as exc_info:
                await user_router.due_reviews(user_id, limit=20, subject=user_id)
        assert exc_info.exception.status_code == 503
