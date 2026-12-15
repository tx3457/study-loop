import unittest
from unittest.mock import AsyncMock, patch

from services.preference_learning import infer_preferences

from models.grader import GradingReport, QuestionGrade


def _report(score: float, *, session_id: str = "semantic-session") -> GradingReport:
    return GradingReport(
        session_id=session_id,
        total=1,
        correct=int(score >= 0.5),
        score=score,
        grades=[
            QuestionGrade(
                index=0,
                question="q",
                user_answer="a",
                correct_answer="a",
                is_correct=score >= 0.5,
            )
        ],
    )


def test_performance_signals_do_not_claim_explicit_preferences():
    patch_value = infer_preferences(
        _report(0.9),
        [
            {"score": 0.85, "knowledge_gaps": []},
            {"score": 0.9, "knowledge_gaps": []},
        ],
        {},
        question_type="choice",
    )

    assert patch_value["recommended_difficulty"] == "hard"
    assert "preferred_difficulty" not in patch_value
    assert "preferred_type" not in patch_value


def test_recent_clear_evidence_can_remove_explanation_recommendation():
    patch_value = infer_preferences(
        _report(0.8),
        [
            {"score": 0.7, "knowledge_gaps": ["链式法则"]},
            {"score": 0.8, "knowledge_gaps": []},
        ],
        {"needs_explanation": True},
    )

    assert patch_value["needs_explanation"] is False


def test_one_session_does_not_reset_explanation_recommendation():
    patch_value = infer_preferences(
        _report(0.8),
        [{"score": 0.8, "knowledge_gaps": []}],
        {"needs_explanation": True},
    )

    assert "needs_explanation" not in patch_value


def test_only_recent_history_drives_explanation_recommendation():
    patch_value = infer_preferences(
        _report(0.8),
        [
            {"score": 0.4, "knowledge_gaps": ["旧盲点"]},
            {"score": 0.4, "knowledge_gaps": ["旧盲点"]},
            {"score": 0.8, "knowledge_gaps": []},
            {"score": 0.8, "knowledge_gaps": []},
            {"score": 0.8, "knowledge_gaps": []},
        ],
        {"needs_explanation": True},
    )

    assert patch_value["needs_explanation"] is False


class TestAdaptReaderSignals(unittest.IsolatedAsyncioTestCase):
    async def test_explicit_setting_precedes_inferred_recommendation(self):
        from agents import adapt_agent

        preferences = {
            "preferred_difficulty": "easy",
            "learning_signals": {
                "doc-a": {"kind": "inferred", "recommended_difficulty": "hard"}
            },
        }
        with (
            patch.object(adapt_agent, "get_mastery", AsyncMock(return_value=None)),
            patch.object(adapt_agent, "get_weak_points", AsyncMock(return_value=[])),
            patch.object(adapt_agent, "get_preferences", AsyncMock(return_value=preferences)),
            patch.object(adapt_agent, "append_decision", AsyncMock()) as append_decision,
        ):
            result = await adapt_agent._read_profile(
                {"user_id": "u", "document_id": "doc-a", "difficulty": "medium"}
            )

        self.assertEqual(result["difficulty_score"], 0.2)
        self.assertEqual(append_decision.await_args.args[1]["source"], "preferences")

    async def test_document_inference_precedes_request_fallback(self):
        from agents import adapt_agent

        preferences = {
            "learning_signals": {
                "doc-a": {"kind": "inferred", "recommended_difficulty": "hard"},
                "doc-b": {"kind": "inferred", "recommended_difficulty": "easy"},
            }
        }
        with (
            patch.object(adapt_agent, "get_mastery", AsyncMock(return_value=None)),
            patch.object(adapt_agent, "get_weak_points", AsyncMock(return_value=[])),
            patch.object(adapt_agent, "get_preferences", AsyncMock(return_value=preferences)),
            patch.object(adapt_agent, "append_decision", AsyncMock()) as append_decision,
        ):
            result = await adapt_agent._read_profile(
                {"user_id": "u", "document_id": "doc-a", "difficulty": "medium"}
            )

        self.assertEqual(result["difficulty_score"], 0.8)
        self.assertEqual(append_decision.await_args.args[1]["source"], "learning_signals")
