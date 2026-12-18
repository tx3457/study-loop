import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from models.grader import GradingReport, QuestionGrade


def _report(session_id: str, score: float) -> GradingReport:
    return GradingReport(
        session_id=session_id,
        total=1,
        correct=int(score == 1.0),
        score=score,
        grades=[
            QuestionGrade(
                index=0,
                question="question",
                user_answer="answer",
                correct_answer="answer",
                is_correct=score == 1.0,
                knowledge_gap=None if score == 1.0 else "gap",
            )
        ],
    )


class TestMemoryScope(unittest.IsolatedAsyncioTestCase):
    async def test_tutor_diagnostic_injects_only_current_document_memory(self):
        from services import memory
        from agents.diagnostic_worker import diagnostic_worker

        user_id = f"scope-diagnostic-{uuid.uuid4()}"
        await memory.append_weak_points(user_id, ["chain rule"], "math")
        await memory.append_weak_points(user_id, ["heart valve"], "medicine")
        result = await diagnostic_worker({"user_id": user_id, "document_id": "math"})
        self.assertIn("chain rule", result["memory_block"])
        self.assertNotIn("heart valve", result["memory_block"])

    async def test_assistant_injects_only_current_document_memory(self):
        from services import memory
        from agents import assistant_agent

        user_id = f"scope-assistant-{uuid.uuid4()}"
        await memory.append_weak_points(user_id, ["chain rule"], "math")
        await memory.append_weak_points(user_id, ["heart valve"], "medicine")
        with patch.object(assistant_agent, "run_tool_round", AsyncMock(
            return_value=SimpleNamespace(has_tool_calls=False, content="done"),
        )):
            result = await assistant_agent.assistant_agent({
                "user_id": user_id, "document_id": "math", "goal": "help",
            })
        blocks = "\n".join(m["content"] for m in result["messages"])
        self.assertIn("chain rule", blocks)
        self.assertNotIn("heart valve", blocks)

    async def test_quiz_targeting_uses_only_current_document_weak_points(self):
        from services import memory
        from services.session import adaptive_generation_params

        user_id = f"scope-quiz-{uuid.uuid4()}"
        await memory.update_mastery(user_id, "math", 0.5)
        await memory.append_weak_points(user_id, ["链式法则"], "math")
        await memory.append_weak_points(user_id, ["心室收缩"], "medicine")

        difficulty, weak_points = await adaptive_generation_params(user_id, "math", "easy")

        self.assertEqual(difficulty, 0.65)
        self.assertEqual(weak_points, ["链式法则"])

    async def test_returning_context_uses_document_history_for_last_score_and_trend(self):
        from services import memory
        from services.memory_context import build_returning_context

        user_id = f"scope-return-{uuid.uuid4()}"
        await memory.write_episodic_memory(user_id, _report("math-old", 0.2), "math")
        await memory.write_episodic_memory(user_id, _report("math-new", 0.8), "math")
        await memory.write_episodic_memory(user_id, _report("medicine-new", 0.1), "medicine")
        await memory.update_mastery(user_id, "math", 0.8)

        context = await build_returning_context(user_id, "math")

        self.assertEqual(context["session_count"], 3)
        self.assertEqual(context["document_session_count"], 2)
        self.assertEqual(context["last_document_id"], "math")
        self.assertEqual(context["last_score"], 0.8)
        self.assertEqual(context["mastery_trend"], "up")

    async def test_scoped_profile_card_labels_inferred_recommendations(self):
        from services import memory
        from services.memory_context import build_profile_card

        user_id = f"scope-card-{uuid.uuid4()}"
        await memory.update_preferences(
            user_id,
            {
                "preferred_difficulty": "hard",
                "learning_signals": {
                    "math": {
                        "kind": "inferred",
                        "recommended_difficulty": "medium",
                        "strongest_type": "choice",
                        "needs_explanation": True,
                        "source_session_ids": ["math-1", "math-2"],
                    },
                    "medicine": {
                        "kind": "inferred",
                        "recommended_difficulty": "easy",
                        "strongest_type": "short_answer",
                        "needs_explanation": False,
                        "source_session_ids": ["medicine-1"],
                    },
                },
            },
        )
        await memory.update_mastery(user_id, "math", 0.6)
        await memory.update_mastery(user_id, "medicine", 0.3)
        await memory.append_weak_points(user_id, ["链式法则"], "math")
        await memory.append_weak_points(user_id, ["心室收缩"], "medicine")

        card = await build_profile_card(user_id, "math")

        self.assertIn("历史难度记录（来源未标注）：hard", card)
        self.assertIn("系统推断的建议难度：medium", card)
        self.assertIn("系统推断的优势题型：choice", card)
        self.assertIn("系统推断：近期反复出错", card)
        self.assertIn("math=60%", card)
        self.assertIn("链式法则", card)
        self.assertNotIn("medicine", card)
        self.assertNotIn("心室收缩", card)
